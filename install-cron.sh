#!/usr/bin/env bash
# Installs the daily prospective forecast: 09:50 Europe/Madrid, every day.
#   ./install-cron.sh              install (crontab if the machine has one, otherwise a systemd user timer)
#   ./install-cron.sh --remove     uninstall
#   ./install-cron.sh --render D   only write the systemd units and the crontab lines into directory D
# GRIDFC_CHECKOUT=/path runs the jobs from that checkout (default: this script's directory); see
# `uv run python -m tools.ops.migrate_checkout` for moving them off a development checkout.
# 09:25  gridfc.live --prepare   warms the caches (no file is written)
# 09:50  gridfc.live             writes live/YYYY-MM-DD.csv, commits and pushes it before 10:00
# every 15 min  tools.ops.esios_snap  stores REE's own forecasts (ESIOS 460/1775/1776) in data/esios/snaps/ to learn
#                                  when REE publishes and revises them (needs the ESIOS token, see gridfc/esios.py)
# 09:45  the same job also keeps the vintage of 460 and other series without history (data/esios/vintage_0945/)
# Both gridfc.live runs go through tools.ops.live_run (pre-flight checks, push and stuck-file recovery).  A failed
# unit starts gridfc-alert@.service (tools/ops/alert.py: live/alerts.log, desktop notification, and
# ~/.config/gridfc/on-failure UNIT if executable); the cron lines call the same script after `||`.
# Cron cannot give the jobs a timeout (TimeoutStartSec) or start the alert when cron itself fails to run a line.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/tools/ops/units.sh"
gridfc_setup "$@"
LOG="$DIR/live/cron.log"
JOB="'$UV' run python -m tools.ops.live_run"
ALERT="'$PY3' -I '$DIR/tools/ops/alert.py'"
TAG="# gridfc-live"
cron_lines() {
  local run="cd '$DIR' && mkdir -p live && PATH='$UNIT_PATH' flock -n /tmp/gridfc-live.lock $JOB"
  echo "CRON_TZ=Europe/Madrid"
  echo "25 9 * * * $run --prepare >> '$LOG' 2>&1 || $ALERT gridfc-live-prepare '$LOG' $TAG"
  echo "50 9 * * * $run >> '$LOG' 2>&1 || $ALERT gridfc-live '$LOG' $TAG"
  echo "7,22,37,52 * * * * cd '$DIR' && PATH='$UNIT_PATH' '$UV' run python -m tools.ops.esios_snap >> '$DIR/live/esios-snap.log' 2>&1 || $ALERT gridfc-esios-snap '$DIR/live/esios-snap.log' $TAG"
  echo "45 9 * * * cd '$DIR' && PATH='$UNIT_PATH' '$UV' run python -m tools.ops.esios_snap >> '$DIR/live/esios-snap.log' 2>&1 || $ALERT gridfc-esios-snap '$DIR/live/esios-snap.log' $TAG"
}

if [[ $MODE != render ]] && command -v crontab >/dev/null 2>&1; then
  current="$(crontab -l 2>/dev/null | grep -v "$TAG" | grep -v '^CRON_TZ=Europe/Madrid$' || true)"
  if [[ $MODE == remove ]]; then
    printf '%s\n' "$current" | crontab -
    echo "removed the gridfc-live cron entries"; exit 0
  fi
  { printf '%s\n' "$current"; cron_lines; } | crontab -
  echo "installed in crontab:"; crontab -l | grep "$TAG"
  exit 0
fi
# No cron daemon on this machine (Arch/Omarchy ships systemd timers instead): same schedule as user timers.
[[ $MODE == remove ]] && { gridfc_remove gridfc-live gridfc-live-prepare gridfc-esios-snap; exit 0; }
for spec in "live 09:50:00" "live-prepare 09:25:00 --prepare"; do
  read -r kind at extra <<< "$spec"
  gridfc_service "gridfc-$kind" "gridfc day-ahead demand forecast ($kind)" 20min "$LOG" \
    "/usr/bin/flock -n /tmp/gridfc-live.lock $UV run python -m tools.ops.live_run${extra:+ $extra}"
  gridfc_timer "gridfc-$kind" "gridfc $kind at $at Europe/Madrid" "*-*-* $at Europe/Madrid" AccuracySec=1s
done
gridfc_service gridfc-esios-snap "gridfc snapshot of REE's own demand forecasts on ESIOS" 10min \
  "$DIR/live/esios-snap.log" "$UV run python -m tools.ops.esios_snap"
gridfc_timer gridfc-esios-snap "gridfc ESIOS snapshot every 15 minutes" "*-*-* *:07,22,37,52:00 Europe/Madrid" \
  "OnCalendar=*-*-* 09:45:00 Europe/Madrid" AccuracySec=1s
[[ $MODE != render ]] || cron_lines > "$U/gridfc-live.crontab"
gridfc_finish gridfc-live.timer gridfc-live-prepare.timer gridfc-esios-snap.timer
