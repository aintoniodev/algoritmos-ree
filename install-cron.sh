#!/usr/bin/env bash
# Installs the daily prospective forecast: 09:50 Europe/Madrid, every day.
#   ./install-cron.sh            install (crontab if the machine has one, otherwise a systemd user timer)
#   ./install-cron.sh --remove   uninstall
# 09:25  gridfc.live --prepare   warms the caches (no file is written)
# 09:50  gridfc.live             writes live/YYYY-MM-DD.csv, commits and pushes it before 10:00
# every 15 min  gridfc.esios snap  stores REE's own forecasts (ESIOS 460/1775/1776) in data/esios/snaps/ to learn
#                                  when REE publishes and revises them (needs the ESIOS token, see gridfc/esios.py)
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UV="$(command -v uv)"
LOG="$DIR/live/cron.log"
RUN="cd '$DIR' && mkdir -p live && PATH='$PATH' flock -n /tmp/gridfc-live.lock '$UV' run python -m gridfc.live"
SNAP="cd '$DIR' && PATH='$PATH' '$UV' run python -m gridfc.esios snap"
TAG="# gridfc-live"

if command -v crontab >/dev/null 2>&1; then
  current="$(crontab -l 2>/dev/null | grep -v "$TAG" | grep -v '^CRON_TZ=Europe/Madrid$' || true)"
  if [[ "${1:-}" == "--remove" ]]; then
    printf '%s\n' "$current" | crontab -
    echo "removed the gridfc-live cron entries"; exit 0
  fi
  { printf '%s\n' "$current"
    echo "CRON_TZ=Europe/Madrid"
    echo "25 9 * * * $RUN --prepare >> '$LOG' 2>&1 $TAG"
    echo "50 9 * * * $RUN >> '$LOG' 2>&1 $TAG"
    echo "7,22,37,52 * * * * $SNAP >> '$DIR/live/esios-snap.log' 2>&1 $TAG"
  } | crontab -
  echo "installed in crontab:"; crontab -l | grep "$TAG"
else
  # No cron daemon on this machine (Arch/Omarchy ships systemd timers instead): same schedule as a user timer.
  U="$HOME/.config/systemd/user"
  if [[ "${1:-}" == "--remove" ]]; then
    systemctl --user disable --now gridfc-live.timer gridfc-live-prepare.timer gridfc-esios-snap.timer 2>/dev/null || true
    rm -f "$U"/gridfc-live{,-prepare}.{service,timer} "$U"/gridfc-esios-snap.{service,timer}; systemctl --user daemon-reload
    echo "removed the gridfc-live timers"; exit 0
  fi
  mkdir -p "$U" "$DIR/live"
  for kind in live live-prepare; do
    [[ $kind == live ]] && { at="09:50:00"; extra=""; } || { at="09:25:00"; extra=" --prepare"; }
    cat > "$U/gridfc-$kind.service" <<UNIT
[Unit]
Description=gridfc day-ahead demand forecast ($kind)
[Service]
Type=oneshot
TimeoutStartSec=20min
WorkingDirectory=$DIR
Environment=PATH=$PATH
ExecStart=/usr/bin/flock -n /tmp/gridfc-live.lock $UV run python -m gridfc.live$extra
StandardOutput=append:$LOG
StandardError=append:$LOG
UNIT
    cat > "$U/gridfc-$kind.timer" <<UNIT
[Unit]
Description=gridfc $kind at $at Europe/Madrid
[Timer]
OnCalendar=*-*-* $at Europe/Madrid
AccuracySec=1s
Persistent=false
[Install]
WantedBy=timers.target
UNIT
  done
  cat > "$U/gridfc-esios-snap.service" <<UNIT
[Unit]
Description=gridfc snapshot of REE's own demand forecasts on ESIOS
[Service]
Type=oneshot
TimeoutStartSec=10min
WorkingDirectory=$DIR
Environment=PATH=$PATH
ExecStart=$UV run python -m gridfc.esios snap
StandardOutput=append:$DIR/live/esios-snap.log
StandardError=append:$DIR/live/esios-snap.log
UNIT
  cat > "$U/gridfc-esios-snap.timer" <<UNIT
[Unit]
Description=gridfc ESIOS snapshot every 15 minutes
[Timer]
OnCalendar=*-*-* *:07,22,37,52:00 Europe/Madrid
Persistent=false
[Install]
WantedBy=timers.target
UNIT
  systemctl --user daemon-reload
  systemctl --user enable --now gridfc-live.timer gridfc-live-prepare.timer gridfc-esios-snap.timer
  loginctl enable-linger "$USER" 2>/dev/null || echo "note: run 'loginctl enable-linger $USER' so the timer fires without an open session"
  systemctl --user list-timers 'gridfc-*' --no-pager
fi
