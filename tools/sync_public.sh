#!/usr/bin/env bash
# Copy the committed state of portfolio/camera-eol into the standalone repository and push it.
#   tools/sync_public.sh "message"        (run from anywhere inside kevin-hq; needs PUB set or the default)
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel)
PUB=${PUB:?set PUB to the standalone clone of github.com/Sciscito/camera-eol}
MSG=${1:-"Update"}
cd "$PUB"
git rm -rq --cached . >/dev/null 2>&1 || true
find . -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
git -C "$ROOT" archive HEAD:portfolio/camera-eol | tar -x -C "$PUB"
git add -A
if git diff --cached --quiet; then echo "nothing to sync"; exit 0; fi
git commit -q -m "$MSG"
git push -q origin main
git log --oneline -1
