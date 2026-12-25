#!/usr/bin/env python3
"""Plants one error at a time, builds and tests, and says what caught it. The author's own helper; nobody needs it
to use or to build the library.

    python3 -I tools/plants.py [PART OF A NAME]     (from the repository's folder, with a clean working tree)

Each error is a full build with its proofs, some minutes on a small machine. It needs Bazel and a Rattle checkout,
as README.md says under "Building". To build on another machine, set ELSEWHERE to a command that copies this folder
there and runs the command line that follows it: ELSEWHERE="my-remote-run --" python3 -I tools/plants.py
"""
import os
import shlex
import subprocess
import sys

PLANTS = [
    ("an inner loop loads 8 floats where 7 are left", "src/inner.rt",
     "    'wide: while n - j >= 8 {", "    'wide: while n - j >= 7 {"),
    ("a loop that doesn't step", "src/kernels.rt",
     "        let y = load(xs, i) * by;\n        store_some(xs, i, y, n.saturating_sub(i));\n        i += 8;", "        let y = load(xs, i) * by;\n        store_some(xs, i, y, n.saturating_sub(i));\n        i += 0;"),
    ("scores skips every second row", "src/scores.rt",
     "        out.push(score);\n        row += 1;", "        out.push(score);\n        row += 2;"),
    ("8-bit weights use the first row's step for all rows", "src/kernels.rt",
     "mul_add(step * load(steps, o), load(bias, o))", "mul_add(step * f32x8::splat(at(steps, 0)), load(bias, o))"),
    ("the first row is never the vector", "src/model.rt",
     "            Pooling::First => rows.min(1),", "            Pooling::First => rows,"),
    ("the sum of a file isn't compared", "src/file.rt",
     "        if self.sum.value() != self.written {", "        if self.sum.value() != self.written && self.written == 1 {"),
    ("the length of a file isn't compared", "src/file.rt",
     "    if bytes.len() as u64 != loader.length() {", "    if (bytes.len() as u64) < loader.length() {"),
    ("the sum doesn't see the order of its blocks", "src/file.rt",
     "    (state ^ word).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29)", "    state.wrapping_add(word.wrapping_mul(0x9E37_79B9_7F4A_7C15))"),
    ("a float that is no number is let in", "src/model.rt",
     "        if !within(floats.as_slice(), f32::MAX) {", "        if !within(floats.as_slice(), f32::MAX) && plan.floats == 1 {"),
    ("a published matrix isn't turned on its side", "src/safetensors.rt",
     "self.floats.push(at(weights, o.wrapping_mul(n_in).wrapping_add(i)));", "self.floats.push(at(weights, i.wrapping_mul(n_out).wrapping_add(o)));"),
    ("the token type isn't added to the places", "src/safetensors.rt",
     " + load(kinds.as_slice(), column);", " + load(kinds.as_slice(), column) * f32x8::splat(0.0f32);"),
    ("a row wider than the limit is scored", "src/scores.rt",
     "    let fits = question.len() == width && width <= MAX_WIDTH;\n    let mut row: usize = 0;\n    while row < rows {\n        let from = row.saturating_mul(width);\n        let score", "    let fits = question.len() == width;\n    let mut row: usize = 0;\n    while row < rows {\n        let from = row.saturating_mul(width);\n        let score"),
    ("the 32-bit kernel is a plain loop over single floats (the compiler makes the same vector code of it: nothing is slower)", "src/kernels.rt",
     "        inner::add_four(y, w0, w1, w2, w3, [c0, c1, c2, c3], n);",
     "        for j in 0..n {\n            let sum = at(w0, j).mul_add(c0, at(y, j));\n            let sum = at(w1, j).mul_add(c1, sum);\n            let sum = at(w2, j).mul_add(c2, sum);\n            put(y, j, at(w3, j).mul_add(c3, sum));\n        }"),
    ("the 32-bit kernel has a sum that every number waits for, so it can't be vector code", "src/kernels.rt",
     "        inner::add_four(y, w0, w1, w2, w3, [c0, c1, c2, c3], n);",
     "        let mut carry = 0.0f32;\n        for j in 0..n {\n            let sum = at(w0, j).mul_add(c0, at(y, j));\n            let sum = at(w1, j).mul_add(c1, sum);\n            let sum = at(w2, j).mul_add(c2, sum);\n            let sum = at(w3, j).mul_add(c3, sum);\n            carry = sum.mul_add(0.0f32, carry);\n            put(y, j, sum.mul_add(1.0f32, carry));\n        }"),
    ("later: the byte kernel takes rows of up to 200,000", "src/inner.rt",
     "× (n ≤ 65536) }", "× (n ≤ 200000) }"),
    ("later: a 16-bit float's exponent is one too low", "src/safetensors.rt",
     "exponent.wrapping_add(112) << 23", "exponent.wrapping_add(111) << 23"),
    ("later: an infinite 16-bit float is let in", "src/safetensors.rt",
     "    if exponent == 0x1F {\n        return None;\n    }", "    if exponent == 0x20 {\n        return None;\n    }"),
    ("a head of a safetensors file may be followed by anything", "src/safetensors.rt",
     "            if tensor.from > tensor.to || tensor.to > data.len() {", "            if tensor.from > tensor.to {"),
    ("review: a number outside the vocabulary reads what lies after the words", "src/model.rt",
     "                if id >= self.shape.vocabulary {", "                if id >= usize::MAX {"),
    ("review: a pass doesn't look at what its matrices give", "src/model.rt",
     "        within(out, MOST)\n    }", "        true\n    }"),
    ("review: tensors that share bytes are let in", "src/safetensors.rt",
     "            if from < end {", "            if from < end && end == 1 {"),
]


def main():
    elsewhere = shlex.split(os.environ.get("ELSEWHERE", ""))
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    for name, path, old, new in PLANTS:
        if only not in name:
            continue
        with open(path, encoding="utf-8") as file:
            before = file.read()
        if before.count(old) != 1:
            print("NOT PLANTED (found %d times): %s" % (before.count(old), name))
            continue
        with open(path, "w", encoding="utf-8") as file:
            file.write(before.replace(old, new))
        try:
            done = subprocess.run(
                (elsewhere or ["bash", "-c"]) + ["RUN='' SHOW=0 ./build.sh > out.txt 2>&1; grep -a -E '^error|^    goal ' build.log | awk '!seen[$0]++' | cut -c1-150 | head -3; grep -a -E '^FAIL|passed, |build exit' out.txt | cut -c1-150 | head -5"],
                capture_output=True, text=True)
        finally:
            with open(path, "w", encoding="utf-8") as file:
                file.write(before)
        wanted = ("error", "    goal ", "FAIL", "build exit")
        lines = [line for line in done.stdout.splitlines() if line.startswith(wanted) or "passed, " in line]
        proof = any(line.startswith("build exit 1") for line in lines)
        test = any(line.startswith("FAIL") for line in lines)
        print("%s: %s" % ("PROOF" if proof else "TEST" if test else "NOT CAUGHT", name))
        for line in lines:
            print("      " + line)
        sys.stdout.flush()


main()
