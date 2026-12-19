#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/anaconda3/envs/ace0/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
mkdir -p scratch
out=$(mktemp -d scratch/replay.XXXXXX)
echo "Writing outputs to $out"
if [ -f recovery/route.json ]; then configs=recovery; else configs=configs; fi
case "${1:-smoke}" in
  smoke) name=smoke; count=4; start=2; initial=1 ;;
  full) name=route; count=106; start=100; initial=50 ;;
  *) echo "Use smoke or full"; exit 2 ;;
esac
python -m tools.fixture --count "$count" --out "$out/c3vd"
python -u -m endoserv run --config "$configs/$name.json" --gallery "$out/c3vd/train" \
    --real "$out/c3vd/test" --initial "$initial" --out "$out/output.jsonl" --save "$out/session.pt" | tee "$out/train.log"
python -m tools.frozen --config "$configs/$name.json" --real "$out/c3vd/test" --model "$out/session.pt" \
    --start "$start" --out "$out/replay.jsonl"
python - "$out" "$start" "$count" <<'PY'
import json,sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])
a,b=([json.loads(l) for l in (root/name).read_text().splitlines()] for name in ("output.jsonl","replay.jsonl"))
assert len(a)==len(b)==int(sys.argv[3])-int(sys.argv[2])
for x,y in zip(a,b):
    assert x["id"]==y["id"] and x["inliers"]==y["inliers"] and x["pairs"]==4800
    assert x["pose"] is not None
    np.testing.assert_allclose(x["pose"],y["pose"],rtol=0,atol=1e-6)
print("Checkpoint replay verified on",len(a),"frames")
PY
