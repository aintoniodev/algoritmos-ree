#!/usr/bin/env bash
# Midnight day-ahead issue at 23:50 Europe/Madrid (PREREG-medianoche.md): preparation at 23:20, issue at 23:50.
# The preparation also runs at 13:20 and 21:20, as a spare: the 23:20 one replaces it, and if the weather service refuses
# us at 23:20 the issue still has the last good one (it reads the demand of the day itself, at 23:50).
#   ./install-midnight.sh --branch     only create the live/midnight branch and its worktree (before the PR: CI checks it)
#   ./install-midnight.sh              the same if needed, and install the timers
#   ./install-midnight.sh --remove     uninstall the timers (the worktree and the branch stay)
#   ./install-midnight.sh --render D   only write the units into directory D (no worktree, nothing installed)
# GRIDFC_CHECKOUT=/path runs the jobs from that checkout (the one install-cron.sh points at): they read the 09:50
# forecast from its live/ and keep their own files in its data/midnight.  Fill that directory first:
#   uv run python -m gridfc_midnight.run migrate
# Both jobs run at the lowest CPU and disk priority and with 2 threads, so that r3 and rich, which also start at 23:50,
# go first.  The issue has its own lock; the preparation has another, and a late one never blocks the issue.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/tools/ops/units.sh"
ONLY_BRANCH=
[[ "${1:-}" != --branch ]] || { ONLY_BRANCH=1; shift; }
if [[ $ONLY_BRANCH ]]; then
  DIR="$(cd "${GRIDFC_CHECKOUT:-$(dirname "$0")}" && pwd)"
  MODE=branch
else
  gridfc_setup "$@"
fi
OUT="${GRIDFC_MIDNIGHT_OUT:-$HOME/.local/share/gridfc/midnight-live}"
R3_OUT="${GRIDFC_INTRADAY_R3_OUT:-$HOME/.local/share/gridfc/intraday-r3-live}"
[[ $MODE == remove ]] && { gridfc_remove gridfc-midnight gridfc-midnight-prepare; exit 0; }
[[ $MODE == render ]] || gridfc_worktree "$OUT" live/midnight $'# gridfc medianoche: emisiones en vivo\n\nUna previsión por día previsto, AAAA-MM-DD.csv (el número publicado es mid_mw), con su meteorología en weather/ y los pesos de cada mes en weights/. Reglas en PREREG-medianoche (rama main de algoritmos-ree).'
[[ $MODE != branch ]] || { echo "ready: $OUT (live/midnight)"; exit 0; }
LOW=("Environment=GRIDFC_MIDNIGHT_OUT=$OUT" "Environment=GRIDFC_INTRADAY_R3_OUT=$R3_OUT"
  "Environment=OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2" "Nice=19" "IOSchedulingClass=idle")
gridfc_service gridfc-midnight-prepare "gridfc midnight forecast: preparation" 25min "$DIR/live/midnight.log" \
  "/usr/bin/flock -n /tmp/gridfc-midnight-prepare.lock $UV run python -m tools.ops.job gridfc_midnight.live --prepare" "${LOW[@]}"
gridfc_timer gridfc-midnight-prepare "gridfc midnight forecast: preparation at 23:20 Europe/Madrid, spares at 13:20 and 21:20" \
  "*-*-* 13:20:00 Europe/Madrid" "OnCalendar=*-*-* 21:20:00 Europe/Madrid" "OnCalendar=*-*-* 23:20:00 Europe/Madrid"
gridfc_service gridfc-midnight "gridfc midnight forecast (23:50)" 25min "$DIR/live/midnight.log" \
  "/usr/bin/flock -n /tmp/gridfc-midnight.lock $UV run python -m tools.ops.job gridfc_midnight.live" "${LOW[@]}"
gridfc_timer gridfc-midnight "gridfc midnight forecast every day at 23:50 Europe/Madrid" \
  "*-*-* 23:50:00 Europe/Madrid" AccuracySec=1s
gridfc_finish gridfc-midnight-prepare.timer gridfc-midnight.timer
