#!/bin/sh
# Every suite. The end-to-end one is the important one: py_compile cannot see
# an undefined name inside a function body, so only calling the nodes for real
# catches a NameError before ComfyUI does.
set -e
# Browser modules first: a SyntaxError here removes a node's whole UI,
# and no Python test can see it.
sh tests/check_js.sh
sh tests/check_cast_links.sh

# A failing suite prints FAIL with its failing checks, and the run exits 1.
# This used to be `python "$t" && echo pass`: under set -e a failure inside
# an && list neither stops the script nor changes its exit code, so a failed
# suite printed nothing, ran into the next line, and the run still "passed".
failed=""
for t in tests/test_core.py tests/test_prompt.py tests/test_end_to_end.py tests/test_io.py tests/test_story.py tests/test_shots.py tests/test_cancel_skip.py tests/test_slice.py tests/test_refine.py tests/test_beatmap.py tests/test_vocals.py tests/test_bridge.py tests/test_cast.py; do
  printf '%-28s ' "$t"
  out=$(python "$t" 2>&1) && status=0 || status=$?
  if [ "$status" -eq 0 ]; then
    echo "pass"
  else
    echo "FAIL"
    printf '%s\n' "$out" | grep -E "FAIL|Traceback|Error" | head -20
    failed="$failed $t"
  fi
done

if [ -n "$failed" ]; then
  echo ""
  echo "FAILED:$failed"
  exit 1
fi
