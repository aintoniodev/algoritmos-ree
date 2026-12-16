#!/usr/bin/env bash
# Hourly round-3 intraday issue at HH:50 Europe/Madrid (PREREG-4), alongside gridfc-intraday-rich.
#   ./install-intraday-r3.sh              create the live/intraday-r3 worktree if needed and install the timer
#   ./install-intraday-r3.sh --remove     uninstall the timer (the worktree and the branch stay)
#   ./install-intraday-r3.sh --render D   only write the units into directory D (no worktree, nothing installed)
# GRIDFC_CHECKOUT=/path runs the job from that checkout (the one install-cron.sh points at): it reads the day-ahead
# series from its live/ and its model store from data/intraday_r3/ (`python -m gridfc_intraday.r3_run backtest`
# fills it).  gridfc-intraday-r3-prepare fits each new month's models at 00:25 of its first day (the hourly issue
# fits them itself if they are still missing).
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/tools/ops/units.sh"
gridfc_setup "$@"
OUT="${GRIDFC_INTRADAY_R3_OUT:-$HOME/.local/share/gridfc/intraday-r3-live}"
RICH_OUT="${GRIDFC_INTRADAY_RICH_OUT:-$HOME/.local/share/gridfc/intraday-rich-live}"
[[ $MODE == remove ]] && { gridfc_remove gridfc-intraday-r3 gridfc-intraday-r3-prepare; exit 0; }
[[ $MODE == render ]] || gridfc_worktree "$OUT" live/intraday-r3 $'# gridfc intradía r3: emisiones en vivo\n\nUna emisión por fichero, AAAA-MM-DD/HHMM.csv. Reglas en PREREG-4 (rama main de algoritmos-ree).'
gridfc_service gridfc-intraday-r3 "gridfc round-3 intraday issue (HH:50)" 9min "$DIR/live/intraday-r3.log" \
  "/usr/bin/flock -n /tmp/gridfc-intraday-r3.lock $UV run python -m gridfc_intraday.live_r3" \
  "Environment=GRIDFC_INTRADAY_R3_OUT=$OUT" "Environment=GRIDFC_INTRADAY_RICH_OUT=$RICH_OUT"
gridfc_timer gridfc-intraday-r3 "gridfc round-3 intraday issue every hour at HH:50 Europe/Madrid" \
  "*-*-* *:50:00 Europe/Madrid" AccuracySec=1s
gridfc_service gridfc-intraday-r3-prepare "gridfc round-3 intraday: fit the month's models" 40min \
  "$DIR/live/intraday-r3.log" \
  "/usr/bin/flock -n /tmp/gridfc-intraday-r3-prepare.lock $UV run python -m gridfc_intraday.r3_run prepare"
gridfc_timer gridfc-intraday-r3-prepare "gridfc round-3 intraday: monthly refit at 00:25 of day 1" \
  "*-*-01 00:25:00 Europe/Madrid"
gridfc_finish gridfc-intraday-r3.timer gridfc-intraday-r3-prepare.timer
