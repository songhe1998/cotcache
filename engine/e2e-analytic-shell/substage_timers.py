from __future__ import annotations

import gzip
import os
import shutil
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Iterable, Iterator, TypeVar

import torch


SUBSTAGE_TIMERS_ENABLED = (
    os.environ.get("SUBSTAGE_TIMERS", "0") == "1"
    and torch.cuda.is_available()
)
TORCH_PROFILE_ENABLED = os.environ.get("TORCH_PROFILE", "0") == "1"
TORCH_PROFILE_CHAIN = os.environ.get("TORCH_PROFILE_CHAIN") or None

_T = TypeVar("_T")

_recording_depth = 0
_active_profiler: torch.profiler.profile | None = None
_profile_collection_depth = 0
_event_pairs: dict[
    str, list[tuple[torch.cuda.Event, torch.cuda.Event]]
] = defaultdict(list)


def substage_timer(name: str):
    """Record a named CUDA interval only during an opted-in measured apply."""
    timer_enabled = SUBSTAGE_TIMERS_ENABLED and _recording_depth > 0
    profile_enabled = (
        _active_profiler is not None
        and (TORCH_PROFILE_CHAIN is None or TORCH_PROFILE_CHAIN == name)
    )
    if not timer_enabled and not profile_enabled:
        return nullcontext()

    @contextmanager
    def active_timer():
        global _profile_collection_depth
        start = end = None
        if timer_enabled:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
        dynamically_enabled = (
            profile_enabled and TORCH_PROFILE_CHAIN is not None
        )
        if dynamically_enabled:
            if _profile_collection_depth == 0:
                assert _active_profiler is not None
                _active_profiler.toggle_collection_dynamic(
                    True,
                    [
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ],
                )
            _profile_collection_depth += 1
        try:
            with (
                torch.profiler.record_function(name)
                if profile_enabled
                else nullcontext()
            ):
                yield
        finally:
            if timer_enabled:
                assert start is not None and end is not None
                end.record()
                _event_pairs[name].append((start, end))
            if dynamically_enabled:
                _profile_collection_depth -= 1
                if _profile_collection_depth == 0:
                    assert _active_profiler is not None
                    _active_profiler.toggle_collection_dynamic(
                        False,
                        [
                            torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA,
                        ],
                    )

    return active_timer()


def measured_substages():
    """Enable sub-stage collection around one production apply call."""
    if not SUBSTAGE_TIMERS_ENABLED:
        return nullcontext()

    @contextmanager
    def active_measurement():
        global _recording_depth
        _recording_depth += 1
        try:
            yield
        finally:
            _recording_depth -= 1

    return active_measurement()


def collect_substage_timings() -> dict[str, float]:
    """Wait on recorded events and reduce intervals without a device sync."""
    if not SUBSTAGE_TIMERS_ENABLED:
        return {}
    # Waiting on terminal events happens only at summary collection.  It does
    # not enqueue a synchronization into any CUDA stream and avoids the
    # device-wide barrier that would perturb unrelated/prefetch streams.
    for pairs in _event_pairs.values():
        for _, end in pairs:
            end.synchronize()
    totals = {
        name: sum(start.elapsed_time(end) for start, end in pairs) / 1000.0
        for name, pairs in sorted(_event_pairs.items())
    }
    _event_pairs.clear()
    return totals


def profiled_slab_blocks(
    blocks: Iterable[_T], slab_index: int
) -> Iterator[_T]:
    """Iterate slab 0's full block loop under the opt-in torch profiler."""
    if not TORCH_PROFILE_ENABLED or slab_index != 0:
        yield from blocks
        return

    global _active_profiler
    activities = [
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ]
    profiler = torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
    )
    with profiler:
        _active_profiler = profiler
        if TORCH_PROFILE_CHAIN is not None:
            profiler.toggle_collection_dynamic(False, activities)
        try:
            yield from blocks
        finally:
            _active_profiler = None

    print(
        profiler.key_averages(group_by_input_shape=True).table(
            sort_by="self_cuda_time_total", row_limit=60
        ),
        flush=True,
    )
    job_id = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    trace_path = Path(f"torch_trace_{job_id}.json.gz")
    raw_path = trace_path.with_suffix("")
    try:
        profiler.export_chrome_trace(str(raw_path))
        with raw_path.open("rb") as source, gzip.open(trace_path, "wb") as dest:
            shutil.copyfileobj(source, dest)
    finally:
        raw_path.unlink(missing_ok=True)
    print(f"torch profiler trace: {trace_path}", flush=True)
