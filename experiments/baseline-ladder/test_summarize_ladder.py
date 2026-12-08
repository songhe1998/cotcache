#!/usr/bin/env python3
"""Synthetic-log unit test for summarize_ladder.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
SUMMARIZER = HERE / "summarize_ladder.py"


class SummarizeLadderTest(unittest.TestCase):
    def test_synthetic_log(self) -> None:
        records = []
        model = "Qwen/synthetic-4B"
        for config, seconds, hbm in (
            ("official-default", (10.0, 12.0, 11.0), 20.0),
            ("fullfast", (5.0, 6.0, 4.0), 24.0),
        ):
            records.append(
                {
                    "kind": "flops_model",
                    "model": model,
                    "config": config,
                    "per_prompt_flops": 1.1e15,
                }
            )
            records.extend(
                {
                    "kind": "prompt",
                    "model": model,
                    "config": config,
                    "prompt_index": index,
                    "seconds": value,
                    "peak_allocated_gib": hbm + index / 10,
                }
                for index, value in enumerate(seconds, start=1)
            )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            log_path = root / "synthetic.log"
            output_path = root / "summary.json"
            with log_path.open("w", encoding="utf-8") as handle:
                handle.write("Slurm preamble that is intentionally not JSON\n")
                for record in records:
                    handle.write(json.dumps(record) + "\n")
            completed = subprocess.run(
                [
                    sys.executable,
                    str(SUMMARIZER),
                    str(log_path),
                    "--output",
                    str(output_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            print(completed.stdout.rstrip(), flush=True)
            result = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(len(result["rows"]), 2)
        official, fullfast = result["rows"]
        self.assertEqual(official["median_seconds"], 11.0)
        self.assertEqual(fullfast["median_seconds"], 5.0)
        self.assertAlmostEqual(fullfast["speedup_vs_official_default"], 2.2)
        self.assertAlmostEqual(fullfast["achieved_tflops"], 220.0)
        self.assertAlmostEqual(fullfast["roofline_fraction"], 220.0 / 556.0)
        self.assertIn("| Qwen/synthetic-4B | fullfast | 5.00 | 2.20× |", completed.stdout)


if __name__ == "__main__":
    unittest.main()
