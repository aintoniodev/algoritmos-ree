#!/bin/sh
# Back up the OMIE data folder (not in git: `data` and `live/omie` are links to it) to a private GitHub repository.
#   tools/omie_backup.sh ["message"]
# Restore: clone the repository to ~/algoritmos-ree-datos, then link its data/ and live_omie/ as data and live/omie.
set -eu
DIR="${OMIE_DATA_DIR:-$HOME/algoritmos-ree-datos}"
REPO="${OMIE_DATA_REPO:-aintoniodev/algoritmos-ree-datos}"
GH_TOKEN=$(gh auth token -u "${REPO%%/*}")
export GH_TOKEN
[ "$(gh repo view "$REPO" --json visibility -q .visibility)" = PRIVATE ] || { echo "$REPO is not private; nothing sent" >&2; exit 1; }
cd "$DIR"
git add -A
big=$(git diff --cached --name-only --diff-filter=AM -z | xargs -0 -I{} find {} -size +95M 2>/dev/null || true)
[ -z "$big" ] || { echo "too big for GitHub: $big" >&2; git reset -q; exit 1; }
git diff --cached --quiet || git commit -qm "${1:-datos $(date '+%Y-%m-%d %H:%M')}"
git -c credential.helper= -c credential.helper='!f() { echo username=x-access-token; echo "password=$GH_TOKEN"; }; f' \
    push -q "https://github.com/$REPO.git" HEAD:main
remote=$(gh api "repos/$REPO/commits/main" -q .sha)
[ "$remote" = "$(git rev-parse HEAD)" ] || { echo "GitHub does not have the last commit" >&2; exit 1; }
echo "backup OK $(git rev-parse --short HEAD): $(git ls-files | wc -l | tr -d ' ') files in $REPO"
