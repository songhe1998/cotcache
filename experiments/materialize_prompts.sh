#!/bin/bash
# Freeze the official fitting corpus into a JSON file so compute jobs never
# need the `datasets` library (whose deps are unresolvable against the NGC
# system site-packages). Uses the OFFICIAL loader semantics verbatim.
set -uo pipefail
source /path/to/workspace/venvs/jlens-h200-fla/bin/activate
export HF_HOME=/path/to/workspace/jacobian-lens-workspace/cache/hf-cache
unset TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE HF_HUB_OFFLINE
python -m pip install --quiet --no-deps "datasets==3.2.0" xxhash multiprocess 2>&1 | tail -1
python - <<'EOF'
import json
import sys

sys.path.insert(0, "/path/to/workspace/jacobian-lens-workspace/source/anthropic-jacobian-lens")
from jlens.examples import load_wikitext_prompts

prompts = load_wikitext_prompts(810, min_chars=600)
out = "/path/to/workspace/jacobian-lens-workspace/experiments/prompts_wikitext103_810.json"
with open(out, "w") as handle:
    json.dump(
        {
            "loader": "jlens.examples.load_wikitext_prompts(810, min_chars=600)",
            "corpus": "Salesforce/wikitext:wikitext-103-raw-v1:train",
            "count": len(prompts),
            "prompts": prompts,
        },
        handle,
    )
print("materialized", len(prompts), "prompts ->", out)
print("first 60 chars:", prompts[0][:60])
EOF
echo "=== prompt materialization done ==="
