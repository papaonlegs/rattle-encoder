#!/bin/bash
# On a box: builds and proves everything, shows what failed, and copies the
# test program to out/. Then runs it with each line of RUN, split at `;`.
bazel build -k -j "${JOBS:-4}" ${TARGETS:-//...} > build.log 2>&1; rc=$?
grep -n -E -A"${AFTER:-14}" "^error|^ERROR|^warning: unused" build.log | cut -c1-"${COLS:-260}" | head -"${SHOW:-160}"
tail -2 build.log | cut -c1-200
mkdir -p out
rm -f out/cases out/convert
[ $rc -eq 0 ] && cp -fL bazel-bin/tests/cases/cases out/cases 2>/dev/null; [ $rc -eq 0 ] && cp -fL bazel-bin/tools/convert/convert out/convert 2>/dev/null
cp -f build.log out/build.log
echo "build exit $rc"
if [ -x out/cases ] && [ -n "${RUN+x}" ]; then
  grep -m1 "model name" /proc/cpuinfo; nproc
  echo "$RUN" | tr ';' '\n' | while read -r line; do echo "== cases $line"; out/cases $line; echo "exit $?"; done
fi
exit $rc
