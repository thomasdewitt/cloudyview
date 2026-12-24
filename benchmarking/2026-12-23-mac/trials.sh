#!/bin/bash
# What each cheaper Glimpse costs on the Mac: one app a variant (the trees that
# 2026-12-22-lighter-flight/arms.py and fakes.py write), timed back to back in
# a headless Chrome by 2026-12-21-overnight/cost.mjs. The first is run again last.
#   benchmarking/2026-12-23-mac/trials.sh DEMO OUT.jsonl VARIANT...
# LOOKS="name|low|lodDegrees=2.4 ..." times cost.mjs's looks in each instead,
# and ONCE=1 leaves the second run of the first out.
cd "$(dirname "$0")/../.." || exit 1
demo=$1 out=$2; shift 2
profile=$(mktemp -d /tmp/soar-trials.XXXX)
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new \
  --remote-debugging-port=9374 --user-data-dir="$profile" --no-first-run about:blank >/dev/null 2>&1 &
chrome=$!
trap 'kill $chrome; wait $chrome 2>/dev/null; rm -rf "$profile"' EXIT
for i in $(seq 40); do curl -s localhost:9374/json/version >/dev/null && break; sleep 0.25; done
[ -n "$ONCE" ] || set -- "$@" "$1"
for v in "$@"; do
  echo "== $v"
  node benchmarking/2026-12-21-overnight/cost.mjs --cdp 9374 --demo "$demo" --renderer glimpse \
    --web "temp/lighter-flight/arms/$v" --demos web/soar/demos --window 2560x1426 --rounds 3 \
    $(if [ -n "$LOOKS" ]; then for l in $LOOKS; do printf -- '--look %s ' "$l"; done; else echo "--look $v|low|"; fi) \
    --out "$out" | grep -v '^#'
done
