#!/usr/bin/env bash
# Hourly rich intraday issue at HH:50 Europe/Madrid (PREREG-intraday-rich.md), alongside gridfc-intraday.
#   ./install-intraday-rich.sh              create the live/intraday-rich worktree if needed and install the timer
#   ./install-intraday-rich.sh --remove     uninstall the timer (the worktree and the branch stay)
#   ./install-intraday-rich.sh --render D   only write the units into directory D (no worktree, nothing installed)
# GRIDFC_CHECKOUT=/path runs the job from that checkout (the one install-cron.sh points at).
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/tools/ops/units.sh"
gridfc_setup "$@"
OUT="${GRIDFC_INTRADAY_RICH_OUT:-$HOME/.local/share/gridfc/intraday-rich-live}"
CORE_OUT="${GRIDFC_INTRADAY_OUT:-$HOME/.local/share/gridfc/intraday-live}"
[[ $MODE == remove ]] && { gridfc_remove gridfc-intraday-rich; exit 0; }
[[ $MODE == render ]] || gridfc_worktree "$OUT" live/intraday-rich $'# gridfc intradía rich: emisiones en vivo\n\nUna emisión por fichero, AAAA-MM-DD/HHMM.csv. Reglas en PREREG-intraday-rich.md (rama main de algoritmos-ree).'
gridfc_service gridfc-intraday-rich "gridfc rich intraday issue (HH:50)" 9min "$DIR/live/intraday-rich.log" \
  "/usr/bin/flock -n /tmp/gridfc-intraday-rich.lock $UV run python -m gridfc_intraday.live --model rich" \
  "Environment=GRIDFC_INTRADAY_RICH_OUT=$OUT" "Environment=GRIDFC_INTRADAY_OUT=$CORE_OUT"
gridfc_timer gridfc-intraday-rich "gridfc rich intraday issue every hour at HH:50 Europe/Madrid" \
  "*-*-* *:50:00 Europe/Madrid" AccuracySec=1s
gridfc_finish gridfc-intraday-rich.timer
