#!/usr/bin/env bash
# The computer as a reserve while GitHub issues the forecasts (repository variable CLOUD_LIVE=1, tools/cloud.py).
#   ./install-reserve.sh             stop the timers that publish and install the reserve of the 09:50 forecast
#   ./install-reserve.sh --remove    the way back: remove the reserve, update the worktrees, start the timers again
#   ./install-reserve.sh --render D  only write the units into directory D
# Two publishers at once collide: stop the computer before setting CLOUD_LIVE, and unset it before --remove.
# The timers that stop keep their units.  gridfc-esios-snap goes on: it only writes on this computer.
# 09:25 tools.ops.reserve --prepare, 09:55 tools.ops.reserve (issues only if the forecast is not on origin/main).
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/tools/ops/units.sh"
gridfc_setup "$@"
PUBLISH=(gridfc-live gridfc-live-prepare gridfc-intraday-rich gridfc-intraday-r3 gridfc-intraday-r3-prepare
  gridfc-midnight gridfc-midnight-prepare gridfc-report gridfc-report-preflight gridfc-web)
if [[ $MODE == remove ]]; then
  for d in "$DIR" midnight-live intraday-r3-live intraday-rich-live web-live; do
    [[ $d == /* ]] || d="$HOME/.local/share/gridfc/$d"
    git -C "$d" pull -q --ff-only origin "$(git -C "$d" branch --show-current)"
  done
  gridfc_remove gridfc-reserve gridfc-reserve-prepare
  systemctl --user enable --now "${PUBLISH[@]/%/.timer}"
  exit 0
fi
for spec in "reserve 09:55:00" "reserve-prepare 09:25:00 --prepare"; do
  read -r kind at extra <<< "$spec"
  gridfc_service "gridfc-$kind" "gridfc reserve of the 09:50 forecast ($kind)" 20min "$DIR/live/cron.log" \
    "/usr/bin/flock -n /tmp/gridfc-live.lock $UV run python -m tools.ops.reserve${extra:+ $extra}"
  gridfc_timer "gridfc-$kind" "gridfc $kind at $at Europe/Madrid" "*-*-* $at Europe/Madrid" AccuracySec=1s
done
[[ $MODE == render ]] || systemctl --user disable --now "${PUBLISH[@]/%/.timer}"
gridfc_finish gridfc-reserve.timer gridfc-reserve-prepare.timer
