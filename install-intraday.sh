#!/usr/bin/env bash
# Hourly intraday issue at HH:50 Europe/Madrid (PREREG-intraday.md).
#   ./install-intraday.sh            create the live/intraday worktree if needed and install the systemd user timer
#   ./install-intraday.sh --remove   uninstall the timer (the worktree and the branch stay)
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UV="$(command -v uv)"
OUT="${GRIDFC_INTRADAY_OUT:-$HOME/.local/share/gridfc/intraday-live}"
U="$HOME/.config/systemd/user"
if [[ "${1:-}" == "--remove" ]]; then
  systemctl --user disable --now gridfc-intraday.timer 2>/dev/null || true
  rm -f "$U"/gridfc-intraday.{service,timer}; systemctl --user daemon-reload
  echo "removed the gridfc-intraday timer"; exit 0
fi
if [[ ! -d "$OUT/.git" && ! -f "$OUT/.git" ]]; then
  mkdir -p "$(dirname "$OUT")"
  if git -C "$DIR" ls-remote --exit-code --heads origin live/intraday >/dev/null 2>&1; then
    git -C "$DIR" fetch -q origin live/intraday
    git -C "$DIR" worktree add -q "$OUT" -B live/intraday origin/live/intraday
  else
    git -C "$DIR" worktree add -q --orphan -b live/intraday "$OUT"
    printf '# gridfc intradía: emisiones en vivo\n\nUna emisión por fichero, AAAA-MM-DD/HHMM.csv. Reglas en grid-forecast/PREREG-intraday.md (rama feat/grid-forecast).\n' > "$OUT/README.md"
    git -C "$OUT" add README.md && git -C "$OUT" commit -q -m "intraday: start"
    git -C "$OUT" push -q -u origin live/intraday
  fi
fi
mkdir -p "$U"
cat > "$U/gridfc-intraday.service" <<UNIT
[Unit]
Description=gridfc intraday issue (HH:50)
[Service]
Type=oneshot
TimeoutStartSec=9min
WorkingDirectory=$DIR
Environment=PATH=$PATH
Environment=GRIDFC_INTRADAY_OUT=$OUT
ExecStart=/usr/bin/flock -n /tmp/gridfc-intraday.lock $UV run python -m gridfc_intraday.live
StandardOutput=append:$DIR/live/intraday.log
StandardError=append:$DIR/live/intraday.log
UNIT
cat > "$U/gridfc-intraday.timer" <<UNIT
[Unit]
Description=gridfc intraday issue every hour at HH:50 Europe/Madrid
[Timer]
OnCalendar=*-*-* *:50:00 Europe/Madrid
AccuracySec=1s
Persistent=false
[Install]
WantedBy=timers.target
UNIT
systemctl --user daemon-reload
systemctl --user enable --now gridfc-intraday.timer
systemctl --user list-timers 'gridfc-intraday*' --no-pager
