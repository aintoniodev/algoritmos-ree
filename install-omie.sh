#!/bin/sh
# Install (or remove with --remove) the OMIE live issue and score jobs in the user's crontab.
# Uses CRON_TZ=Europe/Madrid (the Mac's own zone; macOS cron ignores CRON_TZ):
#   Sunday 09:00  --prepare (warms input caches)
#   Sunday 09:30  issue --push (before the 12:00 auction)
#   Saturday 14:00 score --push (after the week's last price day is known)
# Each job takes a lock (flock when available, mkdir lock otherwise on macOS) and appends to
# live/omie/cron.log.  Pushes use the gh token of OMIE_GH_USER, by default the owner of the
# origin remote, so the active gh account does not matter; no token is stored in the crontab.
set -eu

ROOT="$(cd "$(dirname "$0")" && pwd)"
SELF="$ROOT/install-omie.sh"
LOG_DIR="$ROOT/live/omie"
LOG="$LOG_DIR/cron.log"
LOCK="$LOG_DIR/cron.lock"
LOCKDIR="$LOG_DIR/cron.lock.d"
BEGIN_MARK="# >>> omie-live >>>"
END_MARK="# <<< omie-live <<<"

if [ "${1:-}" = "--run" ]; then
    [ $# -ge 3 ] || { echo "usage: $0 --run LABEL COMMAND [ARGS...]" >&2; exit 2; }
    LABEL="$2"
    shift 2
    mkdir -p "$LOG_DIR"
    if command -v flock >/dev/null 2>&1; then
        exec 9>"$LOCK"
        if ! flock -n 9; then
            echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] [$LABEL] lock busy; skipping"
            exit 0
        fi
        trap 'flock -u 9 2>/dev/null || true' EXIT
    else
        if ! mkdir "$LOCKDIR" 2>/dev/null; then
            echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] [$LABEL] lock busy; skipping"
            exit 0
        fi
        trap 'rmdir "$LOCKDIR" 2>/dev/null || true' EXIT INT TERM
    fi
    GH_USER="${OMIE_GH_USER:-$(git -C "$ROOT" remote get-url origin | sed -E 's#.*github\.com[:/]([^/]+)/.*#\1#')}"
    if TOKEN=$(gh auth token -u "$GH_USER" 2>/dev/null); then
        export GH_TOKEN="$TOKEN"
    else
        echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] [$LABEL] warning: no gh token for $GH_USER; push uses the default credentials"
    fi
    echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] [$LABEL] start: $*"
    set +e
    "$@"
    STATUS=$?
    set -e
    echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] [$LABEL] end: status $STATUS"
    exit "$STATUS"
fi

current_clean() {
    crontab -l 2>/dev/null | awk -v b="$BEGIN_MARK" -v e="$END_MARK" '
        $0 == b {skip=1; next}
        $0 == e {skip=0; next}
        !skip {print}
    ' || true
}

if [ "${1:-}" = "--remove" ]; then
    current_clean | crontab -
    echo "removed omie-live crontab block (logs and live outputs left in place)"
    exit 0
fi

if [ "${1:-}" != "" ]; then
    echo "usage: $0 [--remove]" >&2
    exit 2
fi

mkdir -p "$LOG_DIR"
BLOCK=$(cat <<EOF
$BEGIN_MARK
CRON_TZ=Europe/Madrid
PATH=/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$HOME/.cargo/bin:/usr/bin:/bin
0 9 * * 0 cd "$ROOT" && "$SELF" --run prepare uv run --frozen python -m omie.live issue --prepare >> "$LOG" 2>&1
30 9 * * 0 cd "$ROOT" && "$SELF" --run issue uv run --frozen python -m omie.live issue --push >> "$LOG" 2>&1
0 14 * * 6 cd "$ROOT" && "$SELF" --run score uv run --frozen python -m omie.live score --push >> "$LOG" 2>&1
$END_MARK
EOF
)
{
    current_clean
    printf '%s\n' "$BLOCK"
} | crontab -
echo "installed omie-live crontab block (Europe/Madrid, Sunday 09:00/09:30, Saturday 14:00)"
echo "log: $LOG"
