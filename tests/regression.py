#!/usr/bin/env python3
"""Compare both modes with Cohere's fixed Transformers *model* outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def distance(a, b):
    row = list(range(len(b)+1))
    for i, ca in enumerate(a):
        prev, row = row, [i+1]
        for j, cb in enumerate(b):
            row.append(min(row[-1]+1, prev[j+1]+1, prev[j]+(ca != cb)))
    return row[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--timestamps", action="store_true")
    parser.add_argument("--languages", nargs="+")
    parser.add_argument("--max-cer", type=float, default=0.001,
                        help="maximum raw character disagreement fraction")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    base = args.model / "tests"
    samples = json.loads((base / "samples.json").read_text())["samples"]
    cases = []
    for sample in samples:
        lang = sample["language"]
        if args.languages and lang not in args.languages:
            continue
        path = base / sample["audio"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != sample["audio_sha256"]:
            sys.exit(f"Changed audio: {path}")
        for mode in ("verbatim", "clean"):
            cases.append((lang, mode, str(path), sample["outputs"][mode]))
    if not cases:
        sys.exit("No matching fixtures")
    requests = "".join(f"{lang}\t{mode}\t{path}\n" for lang, mode, path, _ in cases)
    fmt = "--timestamps" if args.timestamps else "--json"
    run = subprocess.run([args.binary.resolve(), "-d", args.model, "--batch", "--silent", fmt],
                         input=requests, text=True, stdout=subprocess.PIPE, check=True)
    records = [json.loads(s) for s in run.stdout.splitlines()]
    if len(records) != len(cases):
        sys.exit("Wrong number of replies")
    exact = errors = chars = 0
    seconds = elapsed = 0
    valid = True
    total_words = exact_words = near_words = 0
    for (lang, mode, path, reference), rec in zip(cases, records):
        ref = reference["transcript"]
        if args.timestamps:
            expected, actual = reference["words"], rec["words"]
            total_words += len(expected)
            last = 0
            for name, begin, end in actual:
                valid &= bool(name) and last <= begin < end <= rec["audio_s"] + .001
                last = end
            if len(expected) != len(actual):
                valid = False
                print(f"{lang} {mode} different word counts: {len(expected)} vs {len(actual)}")
            for want, got in zip(expected, actual):
                exact_words += want == got
                near_words += (want[0] == got[0] and abs(want[1]-got[1]) <= .0101
                               and abs(want[2]-got[2]) <= .0101)
            rec["expected_words"] = expected
        hyp = rec["text"]
        edits = distance(ref, hyp)
        rec.update(language=lang, mode=mode, reference=ref, edits=edits)
        valid &= (rec["file"] == path and bool(hyp.strip()) and rec["tokens"] > 0
                  and rec["wall_ms"] > 0 and edits <= max(5, len(ref)*0.15))
        if edits:
            print(f"{lang} {mode} {path}: {edits} edit(s)\n  ref {ref}\n  got {hyp}")
        chars += len(ref)
        errors += edits
        exact += edits == 0
        seconds += rec["audio_s"]
        elapsed += rec["wall_ms"] / 1000
    if args.out:
        args.out.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in records))
    print(f"{args.binary} {args.model}: {exact}/{len(cases)} exact, {errors}/{chars} "
          f"edits ({errors/chars:.4%}), {seconds:.2f} s in {elapsed:.3f} s "
          f"({seconds/elapsed:.2f}x real time)")
    if args.timestamps:
        print(f"Words: {exact_words}/{total_words} exact, {near_words} within 10 ms")
        valid &= near_words >= .99 * total_words
    if not valid or errors/chars > args.max_cer:
        sys.exit("Transcript regression")


if __name__ == "__main__":
    main()
