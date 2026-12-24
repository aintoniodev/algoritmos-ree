#!/bin/sh
# Early on Sunday: download the inputs of the v4 issue and keep asking while a source does not answer.
# `omie_v4.live issue` reuses what is on disk. Same function, same files; only the time of the request changes.
#   tools/omie_v4_inputs.sh [last start, HHMM; default 0920]
set -u
cd "$(dirname "$0")/.." || exit 1
./tools/omie_link.sh || exit 1
end="${1:-0920}"
while :; do
    if out=$(uv run --frozen python -m omie_v4.inputs 2>&1); then
        echo "$(date '+%H:%M') inputs OK"
        echo "$out" | tail -n 1 | cut -c1-400
        exit 0
    fi
    echo "$(date '+%H:%M') $(echo "$out" | tail -n 1 | cut -c1-200)"
    now=$(TZ=Europe/Madrid date +%H%M)
    [ "$now" -lt "$end" ] || { echo "inputs MISSING at $now; the 09:30 task keeps trying until 11:30"; exit 1; }
    sleep 300
done
