#!/usr/bin/env bash
# Hourly rich intraday issue at HH:50 Europe/Madrid (PREREG-intraday-rich.md), alongside gridfc-intraday.
#   ./install-intraday-rich.sh            create the live/intraday-rich worktree if needed and install the timer
#   ./install-intraday-rich.sh --remove   uninstall the timer (the worktree and the branch stay)
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UV="$(command -v uv)"
OUT="${GRIDFC_INTRADAY_RICH_OUT:-$HOME/.local/share/gridfc/intraday-rich-live}"
CORE_OUT="${GRIDFC_INTRADAY_OUT:-$HOME/.local/share/gridfc/intraday-live}"
U="$HOME/.config/systemd/user"
if [[ "${1:-}" == "--remove" ]]; then
  systemctl --user disable --now gridfc-intraday-rich.timer 2>/dev/null || true
  rm -f "$U"/gridfc-intraday-rich.{service,timer}; systemctl --user daemon-reload
  echo "removed the gridfc-intraday-rich timer"; exit 0
fi
if [[ ! -d "$OUT/.git" && ! -f "$OUT/.git" ]]; then
  mkdir -p "$(dirname "$OUT")"
  if git -C "$DIR" ls-remote --exit-code --heads origin live/intraday-rich >/dev/null 2>&1; then
    git -C "$DIR" fetch -q origin live/intraday-rich
    git -C "$DIR" worktree add -q "$OUT" -B live/intraday-rich origin/live/intraday-rich
  else
    git -C "$DIR" worktree add -q --orphan -b live/intraday-rich "$OUT"
    printf '# gridfc intradía rich: emisiones en vivo\n\nUna emisión por fichero, AAAA-MM-DD/HHMM.csv. Reglas en grid-forecast/PREREG-intraday-rich.md (rama feat/grid-forecast).\n' > "$OUT/README.md"
    git -C "$OUT" add README.md && git -C "$OUT" commit -q -m "intraday-rich: start"
    git -C "$OUT" push -q -u origin live/intraday-rich
  fi
fi
mkdir -p "$U"
cat > "$U/gridfc-intraday-rich.service" <<UNIT
[Unit]
Description=gridfc rich intraday issue (HH:50)
[Service]
Type=oneshot
TimeoutStartSec=9min
WorkingDirectory=$DIR
Environment=PATH=$PATH
Environment=GRIDFC_INTRADAY_RICH_OUT=$OUT
Environment=GRIDFC_INTRADAY_OUT=$CORE_OUT
ExecStart=/usr/bin/flock -n /tmp/gridfc-intraday-rich.lock $UV run python -m gridfc_intraday.live --model rich
StandardOutput=append:$DIR/live/intraday-rich.log
StandardError=append:$DIR/live/intraday-rich.log
UNIT
cat > "$U/gridfc-intraday-rich.timer" <<UNIT
[Unit]
Description=gridfc rich intraday issue every hour at HH:50 Europe/Madrid
[Timer]
OnCalendar=*-*-* *:50:00 Europe/Madrid
AccuracySec=1s
Persistent=false
[Install]
WantedBy=timers.target
UNIT
systemctl --user daemon-reload
systemctl --user enable --now gridfc-intraday-rich.timer
systemctl --user list-timers 'gridfc-intraday*' --no-pager
