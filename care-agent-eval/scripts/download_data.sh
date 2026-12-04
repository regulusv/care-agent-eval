#!/usr/bin/env bash
# Download the Computer Agent Arena metadata (no screenshots) into data/raw/.
set -euo pipefail
DIR="$(cd "$(dirname "$0")/.." && pwd)/data/raw"
mkdir -p "$DIR"
BASE="https://huggingface.co/datasets/xlangai/computer-agent-arena/resolve/main"
for f in sessions.csv agent_arena_data.jsonl README.md; do
  curl -sSL --retry 3 --max-time 600 -o "$DIR/$f" "$BASE/$f"
done
# Expected sha256 prefixes at download time (2026-11-21):
#   sessions.csv            2a8f48b865ce72d1
#   agent_arena_data.jsonl  3696bc254bd64b27
python3 - "$DIR" << 'EOF'
import hashlib, os, sys
d = sys.argv[1]
for f in ("sessions.csv", "agent_arena_data.jsonl"):
    h = hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest()[:16]
    print(f, h)
EOF
