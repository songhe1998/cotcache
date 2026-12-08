#!/usr/bin/env python3
"""Run the 27B fullfast ladder once and extract corpus timing JSONL."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from corpus_timing import (
    load_frozen_prompts,
    timing_summary,
    validate_n_prompts,
    write_jsonl_line,
)


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.parent
LADDER = WORKSPACE / "experiments/baseline-ladder/ladder.py"


def main() -> None:
    n_prompts = validate_n_prompts(int(os.environ.get("N_PROMPTS", "24")))
    prompts_file = os.environ.get("PROMPTS_FILE")
    if not prompts_file:
        raise ValueError("PROMPTS_FILE is required")
    prompts, _ = load_frozen_prompts(Path(prompts_file))
    if len(prompts) < n_prompts + 1:
        raise ValueError(
            f"{prompts_file} has {len(prompts)} materialized prompts; need "
            f"{n_prompts + 1} for one warmup plus N_PROMPTS={n_prompts}"
        )
    job_id = os.environ.get("SLURM_JOB_ID", "local")
    output = Path(
        os.environ.get(
            "CORPUS_OUTPUT",
            HERE / f"corpus_timing_tuned-replay_{job_id}.jsonl",
        )
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    command = [
        sys.executable,
        str(LADDER),
        "--model",
        "Qwen/Qwen3.6-27B",
        "--config",
        "fullfast",
    ]
    env = dict(os.environ, N_PROMPTS=str(n_prompts))
    timings: list[float] = []
    with output.open("w", encoding="utf-8") as timing_file:
        process = subprocess.Popen(
            command,
            env=env,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("kind") != "prompt":
                continue
            seconds = float(record["seconds"])
            corpus_index = int(record["prompt_index"])
            timing = {
                "kind": "prompt_timing",
                "engine": "tuned-replay",
                "index": len(timings),
                "corpus_index": corpus_index,
                "prompt_sha256": hashlib.sha256(
                    prompts[corpus_index].encode("utf-8")
                ).hexdigest()[:16],
                "seconds": seconds,
                "gate_passed": None,
            }
            timings.append(seconds)
            write_jsonl_line(timing_file, timing)
        status = process.wait()
        if status != 0:
            raise SystemExit(status)
        if len(timings) != n_prompts:
            raise RuntimeError(
                f"ladder emitted {len(timings)} prompt timings, expected "
                f"{n_prompts}"
            )
        summary = timing_summary("tuned-replay", timings)
        write_jsonl_line(timing_file, summary)
        print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
