from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Mapping

import torch


@dataclass
class ResidentResult:
    gate_rows: torch.Tensor
    gate_seed_start: int
    gate_seed_end: int
    row_norms: torch.Tensor
    full_j: torch.Tensor | None
    seed_start: int
    seed_end: int
    completed_rows: int
    total_sweeps: int
    sweeps_run: int
    seconds: float
    peak_gib: float
    first_rows: torch.Tensor | None


Pullback = Callable[[int, torch.Tensor], torch.Tensor]
Emit = Callable[..., None]
BlockHook = Callable[[int], None]


@torch.no_grad()
def make_resident_cotangent(
    seed_start: int,
    rows: int,
    seq_len: int,
    d_model: int,
    valid_start: int,
    *,
    device: torch.device | str,
) -> torch.Tensor:
    """Allocate the FP32 resident adjoint and seed all valid positions."""
    out = torch.zeros(
        rows, seq_len, d_model, device=device, dtype=torch.float32
    )
    row_ids = torch.arange(rows, device=device)
    valid = torch.arange(valid_start, seq_len - 1, device=device)
    out[
        row_ids[:, None],
        valid[None, :],
        seed_start + row_ids[:, None],
    ] = 1.0
    return out


@torch.no_grad()
def run_resident_sweep(
    *,
    d_model: int,
    seq_len: int,
    boundaries: int,
    resident_seeds: int,
    pullback_chunk: int,
    gate_rows_count: int,
    seed_start: int = 0,
    seed_end: int | None = None,
    valid_start: int,
    max_sweeps: int,
    pullback: Pullback,
    emit: Emit,
    full_j: torch.Tensor | None,
    full_j_seed_start: int = 0,
    begin_block: BlockHook | None = None,
    end_block: BlockHook | None = None,
    double_buffer: bool = False,
    live_allocation_groups: Mapping[str, int] | None = None,
    device: torch.device | str = "cuda",
) -> ResidentResult:
    """Walk the chain with every per-block pullback bounded on the R axis."""
    if seed_end is None:
        seed_end = d_model
    if not 0 <= seed_start < seed_end <= d_model:
        raise ValueError(
            f"invalid seed range {seed_start}:{seed_end} for width {d_model}"
        )
    gate_seed_start = min(max(seed_start, 0), gate_rows_count)
    gate_seed_end = min(max(seed_end, 0), gate_rows_count)
    gate_seed_end = max(gate_seed_start, gate_seed_end)
    total_sweeps = math.ceil((seed_end - seed_start) / resident_seeds)
    sweeps_run = (
        total_sweeps
        if max_sweeps == 0
        else min(total_sweeps, max_sweeps)
    )
    gate_rows = torch.zeros(
        boundaries,
        gate_seed_end - gate_seed_start,
        d_model,
        device=device,
        dtype=torch.float32,
    )
    norm_sq = torch.zeros(
        boundaries, device=device, dtype=torch.float64
    )
    first_rows = None
    started = time.perf_counter()
    completed_rows = 0
    peak_bytes = 0

    for sweep in range(sweeps_run):
        sweep_seed_start = seed_start + sweep * resident_seeds
        rows = min(resident_seeds, seed_end - sweep_seed_start)
        sweep_started = time.perf_counter()
        current = make_resident_cotangent(
            sweep_seed_start,
            rows,
            seq_len,
            d_model,
            valid_start,
            device=device,
        )
        following = torch.empty_like(current) if double_buffer else None
        if sweep == 0:
            first_rows = torch.empty(
                boundaries,
                min(8, rows),
                d_model,
                device=device,
                dtype=torch.float32,
            )
            named_bytes = dict(live_allocation_groups or {})
            named_bytes.update(
                {
                    "resident.current": current.nbytes,
                    "resident.following": (
                        following.nbytes if following is not None else 0
                    ),
                    "output.gate_rows": gate_rows.nbytes,
                    "output.row_norms": norm_sq.nbytes,
                    "output.first_rows": first_rows.nbytes,
                    "output.full_j": (
                        full_j.nbytes
                        if full_j is not None and full_j.device.type == "cuda"
                        else 0
                    ),
                }
            )
            largest = sorted(
                named_bytes.items(), key=lambda item: item[1], reverse=True
            )[:5]
            emit(
                "memory",
                phase="phaseB_resident_sweep",
                event="first_block_live_allocations",
                block=boundaries,
                sweep=sweep,
                resident_double_buffer=double_buffer,
                pullback_chunk=pullback_chunk,
                named_allocations_gib={
                    name: size / 2**30 for name, size in named_bytes.items()
                },
                largest_live_allocations=[
                    {"name": name, "bytes": size, "gib": size / 2**30}
                    for name, size in largest
                ],
            )

        for block in range(boundaries, 0, -1):
            boundary = block - 1
            if begin_block is not None:
                begin_block(block)
            try:
                for start in range(0, rows, pullback_chunk):
                    stop = min(start + pullback_chunk, rows)
                    # FP32 is the resident/storage contract. The exact model shell
                    # still receives BF16 cotangents at every block boundary.
                    incoming = current[start:stop].to(torch.bfloat16)
                    outgoing = pullback(block, incoming)
                    outgoing[:, :valid_start].zero_()
                    outgoing[:, seq_len - 1 :].zero_()

                    averaged = outgoing[
                        :, valid_start : seq_len - 1
                    ].float().mean(dim=1)
                    global_start = sweep_seed_start + start
                    global_stop = sweep_seed_start + stop
                    wanted_start = max(global_start, gate_seed_start)
                    wanted_stop = min(global_stop, gate_seed_end)
                    if wanted_start < wanted_stop:
                        local_start = wanted_start - global_start
                        local_stop = wanted_stop - global_start
                        gate_rows[
                            boundary,
                            wanted_start - gate_seed_start :
                            wanted_stop - gate_seed_start,
                        ].copy_(averaged[local_start:local_stop])
                    norm_sq[boundary].add_(
                        averaged.double().square().sum()
                    )
                    if full_j is not None:
                        full_j[
                            boundary,
                            global_start - full_j_seed_start :
                            global_stop - full_j_seed_start,
                        ].copy_(averaged, non_blocking=True)
                    if first_rows is not None and sweep == 0 and start < 8:
                        retained = min(stop, 8) - start
                        if retained > 0:
                            first_rows[
                                boundary, start : start + retained
                            ].copy_(averaged[:retained])
                    target = following if following is not None else current
                    target[start:stop].copy_(outgoing.float())
                    del incoming, outgoing, averaged, target
            finally:
                if end_block is not None:
                    end_block(block)
            if following is not None:
                current, following = following, current

        if torch.cuda.is_available() and str(device).startswith("cuda"):
            torch.cuda.synchronize()
            peak_bytes = max(
                peak_bytes, torch.cuda.max_memory_allocated()
            )
        completed_rows += rows
        emit(
            "timing",
            phase="phaseB_resident_sweep",
            sweep=sweep,
            dim_start=sweep_seed_start,
            rows=rows,
            chunks=math.ceil(rows / pullback_chunk),
            seconds=time.perf_counter() - sweep_started,
            peak_gib=(
                torch.cuda.max_memory_allocated() / 2**30
                if torch.cuda.is_available()
                and str(device).startswith("cuda")
                else 0.0
            ),
        )
        del current
        if following is not None:
            del following

    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize()
    return ResidentResult(
        gate_rows=gate_rows.cpu(),
        gate_seed_start=gate_seed_start,
        gate_seed_end=gate_seed_end,
        row_norms=norm_sq.sqrt().float().cpu(),
        full_j=full_j,
        seed_start=seed_start,
        seed_end=seed_end,
        completed_rows=completed_rows,
        total_sweeps=total_sweeps,
        sweeps_run=sweeps_run,
        seconds=time.perf_counter() - started,
        peak_gib=peak_bytes / 2**30,
        first_rows=first_rows,
    )


def concat_sharded_rows(
    parts: list[tuple[int, int, torch.Tensor]],
) -> tuple[int, int, torch.Tensor]:
    """Concatenate disjoint seed-row slices, including empty edge slices."""
    if not parts:
        raise ValueError("no row shards")
    ordered = sorted(parts, key=lambda part: (part[0], part[1]))
    tensors = []
    nonempty_ranges = []
    boundaries = ordered[0][2].shape[0]
    width = ordered[0][2].shape[2]
    dtype = ordered[0][2].dtype
    for start, end, rows in ordered:
        if end < start or rows.shape != (boundaries, end - start, width):
            raise ValueError(
                f"row shard {start}:{end} has shape {tuple(rows.shape)}"
            )
        if rows.dtype != dtype:
            raise ValueError("row shard dtypes differ")
        if start < end:
            nonempty_ranges.append((start, end))
            tensors.append(rows)
    if not nonempty_ranges:
        empty = ordered[0][2][:, :0].clone()
        return ordered[0][0], ordered[0][0], empty
    for previous, current in zip(nonempty_ranges, nonempty_ranges[1:]):
        if previous[1] != current[0]:
            raise ValueError(
                f"row shards are not contiguous: {previous}, {current}"
            )
    return (
        nonempty_ranges[0][0],
        nonempty_ranges[-1][1],
        torch.cat(tensors, dim=1),
    )
