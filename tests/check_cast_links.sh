#!/bin/sh
# Wires in a workflow saved before video_audio_N must land where they did.
set -e
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sed -e 's#^import .*app.js.*$#const app = { registerExtension() {} };#' \
    -e 's#^import .*api.js.*$#const api = {};#' js/h3_cast_board.js > "$tmp/board.mjs"
cp tests/cast_links.mjs "$tmp/"
node "$tmp/cast_links.mjs"
