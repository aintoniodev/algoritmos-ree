#!/usr/bin/env bash
# Unit writer shared by install-cron.sh, install-intraday.sh and install-intraday-rich.sh (sourced, not run).
# gridfc_setup "$@" parses the common arguments and sets:
#   MODE       install | remove | render
#   U          where the units go: ~/.config/systemd/user, or the --render directory
#   DIR        the checkout the jobs run from: $GRIDFC_CHECKOUT, default the installer's own directory
#   UNIT_PATH  the PATH the units get: the stable tool directories that exist (the mise shims, ~/.local/bin), then
#              the system directories that hold git, flock and python3; never the caller's whole $PATH.  A shim keeps
#              working when mise upgrades uv or gh, a resolved versioned directory would not.  Only a tool found in
#              none of them (uv, and gh for git's credential helper) adds its resolved directory, as a last resort.
#   UV         uv, looked up in UNIT_PATH (so the shim, not the version it resolves to today)
#   PY3        the system python3 the alert runs with, whatever the tool directories add later

_gridfc_in() {  # TOOL DIR...: the first DIR/TOOL that is executable
  local tool=$1 d
  shift
  for d in "$@"; do [[ -x $d/$tool ]] && { echo "$d/$tool"; return 0; }; done
  return 1
}

gridfc_setup() {
  MODE=install
  U="$HOME/.config/systemd/user"
  case "${1:-}" in
    "") ;;
    --remove) MODE=remove ;;
    --render) [[ -n "${2:-}" ]] || { echo "usage: $0 --render DIR" >&2; exit 2; }
              MODE=render; U="$2" ;;
    -h|--help) awk 'NR > 1 && !/^#/ { exit } NR > 1 { sub(/^# ?/, ""); print }' "$0"; exit 0 ;;
    *) echo "unknown argument $1 (see $0 --help)" >&2; exit 2 ;;
  esac
  DIR="$(cd "${GRIDFC_CHECKOUT:-$(dirname "$0")}" && pwd)"
  local d tool found dirs=()
  for d in "$HOME/.local/share/mise/shims" "$HOME/.local/bin"; do [[ -d $d ]] && dirs+=("$d"); done
  dirs+=(/usr/local/bin /usr/bin /bin)
  for tool in uv gh; do
    _gridfc_in "$tool" "${dirs[@]}" >/dev/null && continue
    found="$(command -v "$tool" || true)"
    [[ -z $found ]] || dirs=("${found%/*}" "${dirs[@]}")
  done
  UNIT_PATH="$(IFS=:; echo "${dirs[*]}")"
  UV="$(_gridfc_in uv "${dirs[@]}" || true)"
  [[ -n $UV ]] || { echo "uv is not installed (looked in PATH, the mise shims and ~/.local/bin)" >&2; exit 1; }
  PY3="$(_gridfc_in python3 /usr/local/bin /usr/bin /bin || true)"
  [[ -n $PY3 ]] || { echo "no system python3 in /usr/local/bin, /usr/bin or /bin" >&2; exit 1; }
  [[ $MODE == remove ]] || mkdir -p "$U"
  [[ $MODE != install ]] || mkdir -p "$DIR/live"
}

gridfc_service() {  # NAME DESCRIPTION TIMEOUT LOG EXECSTART [EXTRA_SERVICE_LINE...]
  local name=$1 desc=$2 timeout=$3 log=$4 exec=$5
  shift 5
  printf '%s\n' "[Unit]" "Description=$desc" "OnFailure=gridfc-alert@%n.service" "[Service]" "Type=oneshot" \
    "TimeoutStartSec=$timeout" "WorkingDirectory=$DIR" "Environment=PATH=$UNIT_PATH" "$@" "ExecStart=$exec" \
    "StandardOutput=append:$log" "StandardError=append:$log" > "$U/$name.service"
}

gridfc_timer() {  # NAME DESCRIPTION ONCALENDAR [EXTRA_TIMER_LINE...]
  printf '%s\n' "[Unit]" "Description=$2" "[Timer]" "OnCalendar=$3" "${@:4}" "Persistent=false" \
    "[Install]" "WantedBy=timers.target" > "$U/$1.timer"
}

gridfc_finish() {  # TIMER...: write the alert unit, then enable the timers (install) or stop there (render)
  printf '%s\n' "[Unit]" "Description=gridfc alert: %i failed" "[Service]" "Type=oneshot" "TimeoutStartSec=2min" \
    "WorkingDirectory=$DIR" "Environment=PATH=$UNIT_PATH" "ExecStart=$PY3 -I $DIR/tools/ops/alert.py %i" \
    > "$U/gridfc-alert@.service"
  if [[ $MODE == render ]]; then echo "rendered into $U:"; ls "$U"; return; fi
  systemctl --user daemon-reload
  systemctl --user enable --now "$@"
  loginctl enable-linger "$USER" 2>/dev/null || echo "note: run 'loginctl enable-linger $USER' so the timers fire without an open session"
  systemctl --user list-timers 'gridfc-*' --no-pager
}

gridfc_remove() {  # NAME...: disable and delete NAME.timer and NAME.service (gridfc-alert@ stays: it is shared)
  local n
  for n in "$@"; do
    systemctl --user disable --now "$n.timer" 2>/dev/null || true
    rm -f "$U/$n.service" "$U/$n.timer"
  done
  systemctl --user daemon-reload
  echo "removed: $*"
}

gridfc_worktree() {  # OUT BRANCH README: the orphan-branch worktree an intraday job commits its issues to
  local out=$1 branch=$2 readme=$3
  [[ -d "$out/.git" || -f "$out/.git" ]] && return
  mkdir -p "$(dirname "$out")"
  if git -C "$DIR" ls-remote --exit-code --heads origin "$branch" >/dev/null 2>&1; then
    git -C "$DIR" fetch -q origin "$branch"
    git -C "$DIR" worktree add -q "$out" -B "$branch" "origin/$branch"
  else
    git -C "$DIR" worktree add -q --orphan -b "$branch" "$out"
    printf '%s\n' "$readme" > "$out/README.md"
    git -C "$out" add README.md && git -C "$out" commit -q -m "${branch#live/}: start"
    git -C "$out" push -q -u origin "$branch"
  fi
}
