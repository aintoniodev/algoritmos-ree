#!/usr/bin/env bash
# Hourly intraday issue at HH:50 Europe/Madrid (PREREG-intraday.md).  The core model is retired by PREREG-4: it no
# longer issues, so installing refuses; --remove and --render still work.
#   ./install-intraday.sh              (refused) create the live/intraday worktree and install the systemd user timer
#   ./install-intraday.sh --remove     uninstall the timer (the worktree and the branch stay)
#   ./install-intraday.sh --render D   only write the units into directory D (no worktree, nothing installed)
# GRIDFC_CHECKOUT=/path runs the job from that checkout; it reads the day-ahead forecasts from its live/, so it must
# be the checkout install-cron.sh points at.  A failed run starts gridfc-alert@.service (see install-cron.sh).
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/tools/ops/units.sh"
gridfc_setup "$@"
OUT="${GRIDFC_INTRADAY_OUT:-$HOME/.local/share/gridfc/intraday-live}"
[[ $MODE == remove ]] && { gridfc_remove gridfc-intraday; exit 0; }
[[ $MODE == install ]] && { echo "the core intraday model is retired by PREREG-4; nothing to install (--remove uninstalls it)" >&2; exit 1; }
[[ $MODE == render ]] || gridfc_worktree "$OUT" live/intraday $'# gridfc intradía: emisiones en vivo\n\nUna emisión por fichero, AAAA-MM-DD/HHMM.csv. Reglas en PREREG-intraday.md (rama main de algoritmos-ree).'
gridfc_service gridfc-intraday "gridfc intraday issue (HH:50)" 9min "$DIR/live/intraday.log" \
  "/usr/bin/flock -n /tmp/gridfc-intraday.lock $UV run python -m gridfc_intraday.live" \
  "Environment=GRIDFC_INTRADAY_OUT=$OUT"
gridfc_timer gridfc-intraday "gridfc intraday issue every hour at HH:50 Europe/Madrid" "*-*-* *:50:00 Europe/Madrid" \
  AccuracySec=1s
gridfc_finish gridfc-intraday.timer
