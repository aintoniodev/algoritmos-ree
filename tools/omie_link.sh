#!/bin/sh
# Make sure this checkout sees the OMIE data folder: restores it from the private backup if missing, then links it.
# Safe to run before every OMIE job; it never replaces a real folder that has files in it.
set -eu
DIR="${OMIE_DATA_DIR:-$HOME/algoritmos-ree-datos}"
REPO="${OMIE_DATA_REPO:-aintoniodev/algoritmos-ree-datos}"
cd "$(dirname "$0")/.."
if [ ! -d "$DIR/data/omie" ]; then
    [ ! -e "$DIR" ] || { echo "$DIR exists without data/omie; not touching it" >&2; exit 1; }
    GH_TOKEN=$(gh auth token -u "${REPO%%/*}")
    export GH_TOKEN
    git -c credential.helper= -c credential.helper='!f() { echo username=x-access-token; echo "password=$GH_TOKEN"; }; f' \
        clone -q "https://github.com/$REPO.git" "$DIR"
fi
link() { # link NAME TARGET
    if [ -L "$1" ]; then
        [ "$(readlink "$1")" = "$2" ] || { echo "$1 points elsewhere: $(readlink "$1")" >&2; exit 1; }
        return
    fi
    if [ -d "$1" ]; then
        rmdir "$1" 2>/dev/null || { echo "$1 is a real folder with files; move them to $2 first" >&2; exit 1; }
    fi
    ln -s "$2" "$1"
}
link data "$DIR/data"
link live/omie "$DIR/live_omie"
exclude="$(git rev-parse --git-common-dir)/info/exclude"
for p in /data /live/omie; do grep -qxF "$p" "$exclude" 2>/dev/null || echo "$p" >>"$exclude"; done
echo "data OK: $(readlink data)"
