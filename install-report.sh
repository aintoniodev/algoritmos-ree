#!/usr/bin/env bash
# The daily report and the data of the public page, on this computer alone (tools/daily_report.py, tools/web_data.py).
#   ./install-report.sh              create the live/web branch and its worktree if needed, and install the timers
#   ./install-report.sh --remove     uninstall the timers (the worktree, the branch and the reports stay)
#   ./install-report.sh --render D   only write the units into directory D
# Report at 10:15 and 20:15, check of the computer at 09:05 and 23:05, public data every hour at :57.  None of them runs
# while a forecast is being issued, and all have the lowest priority.  They read the forecasts and never write there.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/tools/ops/units.sh"
gridfc_setup "$@"
[[ $MODE == remove ]] && { gridfc_remove gridfc-report gridfc-report-preflight gridfc-web; exit 0; }
OUT="${GRIDFC_REPORT_OUT:-$HOME/.local/share/gridfc/report}"
WEB="${GRIDFC_WEB_OUT:-$HOME/.local/share/gridfc/web-live}"
if [[ $MODE == install ]]; then
  mkdir -p "$OUT"
  gridfc_worktree "$WEB" live/web $'# gridfc: datos de la web\n\ndatos.json se actualiza cada hora desde el ordenador que emite las previsiones. Lo lee aintonio.dev/demanda.'
fi
LOW=("Environment=GRIDFC_REPORT_OUT=$OUT" "Environment=GRIDFC_WEB_OUT=$WEB"
  "Environment=OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2" "Nice=19" "IOSchedulingClass=idle")
gridfc_service gridfc-report "gridfc daily report" 20min "$OUT/report.log" \
  "/usr/bin/flock -n /tmp/gridfc-report.lock $UV run --frozen python -m tools.daily_report" "${LOW[@]}"
gridfc_timer gridfc-report "gridfc daily report at 10:15 and 20:15 Europe/Madrid" \
  "*-*-* 10:15:00 Europe/Madrid" "OnCalendar=*-*-* 20:15:00 Europe/Madrid"
gridfc_service gridfc-report-preflight "gridfc check of the computer before an issue" 5min "$OUT/report.log" \
  "/usr/bin/flock -n /tmp/gridfc-report-preflight.lock $UV run --frozen python -m tools.daily_report --preflight" "${LOW[@]}"
gridfc_timer gridfc-report-preflight "gridfc check of the computer at 09:05 and 23:05 Europe/Madrid" \
  "*-*-* 09:05:00 Europe/Madrid" "OnCalendar=*-*-* 23:05:00 Europe/Madrid"
gridfc_service gridfc-web "gridfc data of the public page" 10min "$OUT/web.log" \
  "/usr/bin/flock -n /tmp/gridfc-web.lock $UV run --frozen python -m tools.web_data" "${LOW[@]}"
gridfc_timer gridfc-web "gridfc data of the public page every hour at :57 Europe/Madrid" "*-*-* *:57:00 Europe/Madrid"
gridfc_finish gridfc-report.timer gridfc-report-preflight.timer gridfc-web.timer
