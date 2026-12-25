#!/usr/bin/env python3
"""Checks rattle_encoder against PyTorch on the published models. The author's own helper, for a throwaway machine.

    python -I tools/real_check.py FOLDER_WITH_cases_AND_convert WORK_FOLDER

For each model: the published safetensors file is converted by our `convert` (no Python touches the weights that
the Rattle program reads), the reference tokenizer gives the piece numbers, and the vectors of `cases embed` are
compared with PyTorch's. Only made-up sentences; the weights are fetched and never kept.
"""
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
from huggingface_hub import model_info, snapshot_download
from transformers import AutoModel, AutoTokenizer

# The model that Moult uses, at the revision that was measured, and a second one as a check of the general code.
MODELS = [("TaylorAI/bge-micro-v2", "mean", "3edf6d7de0faa426b09780416fe61009f26ae589"),
          ("sentence-transformers/all-MiniLM-L6-v2", "mean", None)]
ALLOWED = ("apache-2.0", "mit")

GROUPS = [
    ["How do I reset the build cache?", "Clearing the cached build outputs", "The cache of the compiler has to be emptied before a clean build."],
    ["The nightly backup failed twice.", "Last night's copy to the bucket did not finish.", "backup job error at 02:00"],
    ["Who approved the release of version 0.3.1?", "Sign-off for shipping 0.3.1", "The owner said yes to publishing the new version on Thursday."],
    ["The quick brown fox jumps over the lazy dog.", "A fast fox leaps over a sleepy hound.", "Foxes are quick; dogs are lazy."],
    ["Never run the bootstrap script on a shared box.", "bootstrap.sh is forbidden on shared machines", "Do not start the long setup on a box that others use."],
    ["Zoë's café re-opened on 3 May 2021; prices rose 12.5% (again)!", "The coffee shop is open again and costs more.", "prices +12.5 % since May"],
    ["Search by meaning finds notes that use other words.", "semantic retrieval beside keyword search", "A note worded differently from the question should still be found."],
    ["Memory use stays under 30 MB with 8-bit weights.", "The quantised model needs about a quarter of the RAM.", "peak RSS 26 MB, int8"],
    ["東京 is 9 hours ahead of 伦敦", "Tokyo time is nine hours later than London time.", "time zones: JST = GMT+9"],
    ["unbelievably straightforward misconfigurations", "a simple mistake in the settings", "ID4f9a_x86-64-v3 path/to/file.rt"],
    ["The proof covers termination, not the values of the sums.", "It is proved that every loop ends.", "Totality says nothing about numerical accuracy."],
    ["naïve façade — coöperate… “quoted” text", "Tiếng Việt và ελληνικά", "the price is 5€ or $5"],
]
PASSAGE = " ".join([
    "The nightly job copies the notes folder to the backup bucket and checks each file against its checksum.",
    "If a copy fails, the job writes the name of the file and the reason to its log, waits a minute and tries once more.",
    "A second failure stops the run, because a half-finished backup is worse than a late one.",
    "Restoring is the reverse: the newest complete copy is fetched, every checksum is compared, and only then does it replace the folder.",
    "Old copies are deleted after thirty-five days, except the first of each month, which is kept for a year.",
    "Nobody has to remember any of this, which is the point of writing it down where the next session will find it.",
    "The same rule holds for the index: it can always be rebuilt from the notes, so it is never backed up.",
])
TEXTS = [text for group in GROUPS for text in group] + [
    PASSAGE, PASSAGE.split(". ")[0] + ". " + PASSAGE.split(". ")[1] + ".", " ".join([PASSAGE] * 3), "", "   ", "ok", "a b c d e f g h i j k l m n o p q r s t u v w x y z",
]
MOST = 128  # a note is cut at 128 pieces, a question at 64


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run(command):
    start = time.perf_counter()
    out = subprocess.run(command, capture_output=True, text=True, timeout=900)
    if out.returncode != 0:
        print("FAILED:", " ".join(command), out.returncode, out.stdout[-400:], out.stderr[-400:])
        sys.exit(1)
    return out.stdout.strip(), time.perf_counter() - start


def unit(rows):
    rows = np.asarray(rows, dtype=np.float64)
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-30)


def main():
    tools, work = os.path.abspath(sys.argv[1]), sys.argv[2]
    cases, convert = os.path.join(tools, "cases"), os.path.join(tools, "convert")
    torch.set_num_threads(1)
    bad = 0
    for repo, pooling, revision in MODELS:
        info = model_info(repo, revision=revision)
        licence = getattr(info.card_data, "license", None) if info.card_data else None
        print("== %s revision %s licence %s" % (repo, info.sha, licence))
        if licence not in ALLOWED:
            print("   not a licence on the list, left out")
            bad += 1
            continue
        folder = snapshot_download(
            repo, revision=info.sha, local_dir=os.path.join(work, repo.split("/")[1]),
            allow_patterns=["config.json", "model.safetensors", "vocab.txt", "tokenizer.json", "tokenizer_config.json",
                            "special_tokens_map.json", "1_Pooling/config.json", "modules.json"])
        for name in ("model.safetensors", "vocab.txt", "tokenizer.json", "config.json"):
            path = os.path.join(folder, name)
            if os.path.exists(path):
                print("   %s: %d bytes, sha256 %s" % (name, os.path.getsize(path), sha256(path)))
            else:
                print("   %s: not in the repository" % name)
        try:
            with open(os.path.join(folder, "1_Pooling", "config.json")) as file:
                pools = json.load(file)
            with open(os.path.join(folder, "modules.json")) as file:
                modules = [m["type"].split(".")[-1] for m in json.load(file)]
            print("   pooling says: mean %s, first row %s; modules %s" % (pools.get("pooling_mode_mean_tokens"), pools.get("pooling_mode_cls_token"), modules))
        except Exception as why:
            print("   pooling: no file says (%r)" % (why,))
        with open(os.path.join(folder, "model.safetensors"), "rb") as file:
            head = json.loads(file.read(int.from_bytes(file.read(8), "little")))
        kinds = sorted(set(entry["dtype"] for name, entry in head.items() if name != "__metadata__"))
        print("   the file holds %d tensors of %s" % (len(head) - (1 if "__metadata__" in head else 0), ", ".join(kinds)))
        tokenizer = AutoTokenizer.from_pretrained(folder)
        model = AutoModel.from_pretrained(folder, use_safetensors=True)
        print("   PyTorch loads it as %s; the reference runs it in 32-bit floats" % next(model.parameters()).dtype)
        model = model.float().eval()
        config = model.config
        print("   hidden %d, heads %d, inner %d, layers %d, vocabulary %d, positions %d, %s" % (
            config.hidden_size, config.num_attention_heads, config.intermediate_size, config.num_hidden_layers,
            config.vocab_size, config.max_position_embeddings, config.hidden_act))

        ids, want, seconds = [], [], []
        with torch.no_grad():
            for text in TEXTS:
                given = tokenizer(text, return_tensors="pt", truncation=True, max_length=MOST)
                ids.append(given["input_ids"][0].tolist())
                best = None
                for _ in range(3):
                    start = time.perf_counter()
                    hidden = model(**given).last_hidden_state[0]
                    spent = time.perf_counter() - start
                    best = spent if best is None or spent < best else best
                seconds.append(best)
                want.append((hidden.mean(dim=0) if pooling == "mean" else hidden[0]).numpy())
        want = unit(want)
        numbers = os.path.join(work, "ids.txt")
        with open(numbers, "w", encoding="ascii") as out:
            for row in ids:
                out.write(" ".join(str(n) for n in row) + "\n")
        lengths = [len(row) for row in ids]
        print("   %d made-up texts of %d to %d pieces" % (len(TEXTS), min(lengths), max(lengths)))
        related = want @ want.T

        for bits in ("32", "8"):
            ours = os.path.join(work, "%s.%s" % (repo.split("/")[1], bits))
            said, took = run([convert, os.path.join(folder, "model.safetensors"), ours, str(config.num_attention_heads), pooling, bits])
            print("-- %s-bit: converted in %.2f s: %s" % (bits, took, said))
            print("   " + run([cases, "load", ours])[0].replace("\n", "\n   "))
            vectors = os.path.join(work, "vectors.txt")
            said, _ = run([cases, "embed", ours, numbers, vectors])
            times = dict()
            for pair in said.splitlines()[0].split("pieces:microseconds")[1].split():
                count, micro = pair.split(":")
                times.setdefault(int(count), []).append(int(micro))
            got, packed = [], []
            with open(vectors, encoding="ascii") as lines:
                for line in lines:
                    floats, small = line.split("|")
                    got.append([float(x) for x in floats.split()])
                    packed.append([int(x) for x in small.split()])
            got_unit, packed_unit = unit(got), unit(packed)
            cosines = np.sum(got_unit * want, axis=1)
            stored = np.sum(packed_unit * want, axis=1)
            worst = float(np.abs(np.asarray(got) - want).max())
            limit = 0.999999 if bits == "32" else 0.99
            low = int(np.argmin(cosines))
            print("   against PyTorch: lowest cosine %.6f (text %d, %d pieces), mean %.6f, largest difference of a number %.2g" % (
                cosines[low], low, lengths[low], float(cosines.mean()), worst))
            print("   its vectors packed to 8 bits, against PyTorch: lowest cosine %.6f, mean %.6f" % (float(stored.min()), float(stored.mean())))
            failed = int((cosines < limit).sum())
            bad += failed
            print("   %s every text at %s or better: %d of %d are" % ("ok  " if failed == 0 else "FAIL", limit, len(TEXTS) - failed, len(TEXTS)))
            ours_related = packed_unit @ packed_unit.T
            away = float(np.abs(ours_related - related).max())
            np.fill_diagonal(ours_related, -2)
            mine = related.copy()
            np.fill_diagonal(mine, -2)
            agree = int((ours_related.argmax(axis=1) == mine.argmax(axis=1)).sum())
            order = 0
            for row in range(len(TEXTS)):
                order += int(list(np.argsort(-ours_related[row])[:5]) == list(np.argsort(-mine[row])[:5]))
            print("   text against text, from the packed vectors: a cosine is at most %.4f off; the nearest text is the same for %d of %d, the nearest five in the same order for %d" % (
                away, agree, len(TEXTS), order))
            for count in sorted(set([min(lengths, key=lambda n: abs(n - 10)), min(lengths, key=lambda n: abs(n - 60)), max(lengths)])):
                torch_us = min(seconds[n] for n in range(len(TEXTS)) if lengths[n] == count) * 1e6
                print("   %d pieces: %d us; PyTorch on one thread %d us" % (count, min(times[count]), torch_us))
            print("   " + "\n   ".join(said.splitlines()[1:]))
    # What another machine needs to run the chosen model again: our two files and the vocabulary. Never committed.
    keep = os.path.join(tools, "pulled")
    os.makedirs(keep, exist_ok=True)
    first = MODELS[0][0].split("/")[1]
    for name in (first + ".8", first + ".32"):
        if os.path.exists(os.path.join(work, name)):
            subprocess.run(["cp", os.path.join(work, name), os.path.join(keep, name)], check=True)
            print("kept %s: %d bytes, sha256 %s" % (name, os.path.getsize(os.path.join(keep, name)), sha256(os.path.join(keep, name))))
    with open(os.path.join(work, first, "tokenizer.json"), encoding="utf-8") as file:
        entries = sorted(json.load(file)["model"]["vocab"].items(), key=lambda entry: entry[1])
    with open(os.path.join(keep, first + ".vocab.txt"), "w", encoding="utf-8", newline="\n") as out:
        for entry, _ in entries:
            out.write(entry + "\n")
    print("kept %s.vocab.txt: %d lines, sha256 %s" % (first, len(entries), sha256(os.path.join(keep, first + ".vocab.txt"))))
    print("%d failed" % bad)
    sys.exit(1 if bad else 0)


main()
