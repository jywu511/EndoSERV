#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/anaconda3/envs/ace0/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
mkdir -p scratch
logdir=$(mktemp -d scratch/validation.XXXXXX)
echo "Writing validation logs to $logdir"
python -m tools.fixture
python -m unittest discover -s tests -v 2>&1 | tee "$logdir/unit.txt"
python -m tools.check_r2 | tee "$logdir/r2.txt"
python -m tools.check_offline | tee "$logdir/offline.txt"
python -m tools.v100_smoke | tee "$logdir/online.txt"
python -m tools.check_porcine | tee "$logdir/porcine.txt"
for option in h64_t10 legacy; do
    flags=()
    if [ "$option" = legacy ]; then flags+=(--legacy); fi
    python -m tools.check_archive "${flags[@]}" > "$logdir/$option.txt"
    tail -1 "$logdir/$option.txt"
done
if [ -f recovery/SHA256SUMS ]; then sha256sum --quiet -c recovery/SHA256SUMS; fi
echo "Verification completed"
