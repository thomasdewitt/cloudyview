#!/bin/bash
# The cheaper Low against Low as it is: a flight's last frame of each, scored
# against the held High picture (2026-12-21-overnight/flight.mjs and flight.py).
#   benchmarking/2026-12-23-mac/looks.sh DEMO [flight.mjs options]
# WEB=TREE flies another app tree, LOOKS="name|low|key=val ..." other settings,
# NAME= the folder of the pictures, REFS= the frames of the held picture.
cd "$(dirname "$0")/../.." || exit 1
demo=$1; shift
X="stepVoxels=2;closeAt=0.03;airDtau=1;airDz=3000"
profile=$(mktemp -d /tmp/soar-looks.XXXX)
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new \
  --remote-debugging-port=9375 --user-data-dir="$profile" --no-first-run about:blank >/dev/null 2>&1 &
chrome=$!
trap 'kill $chrome; wait $chrome 2>/dev/null; rm -rf "$profile"' EXIT
for i in $(seq 40); do curl -s localhost:9375/json/version >/dev/null && break; sleep 0.25; done
DEFAULT="now|low| cheap|low|lodDegrees=4;$X crisp|low|lodDegrees=4;$X;renderScale=0.35;historyScale=0.7
  crisp24|low|lodDegrees=2.4;$X;renderScale=0.35;historyScale=0.7
  lean4|low|lodDegrees=4;renderScale=0.35;historyScale=0.7
  lean4soft|low|lodDegrees=4;renderScale=0.35;historyScale=0.6"
node benchmarking/2026-12-21-overnight/flight.mjs --cdp 9375 --demo "$demo" --renderer glimpse \
  --web "${WEB:-temp/lighter-flight/arms/knobs}" --demos web/soar/demos --size 1280x712 \
  --refs "${REFS:-32}" --moving 24 --out "temp/mac-2026-12-23/looks/${NAME:-$demo}" \
  $(for l in ${LOOKS:-$DEFAULT}; do printf -- '--look %s ' "$l"; done) "$@"
