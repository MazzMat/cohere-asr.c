#!/usr/bin/env python3
"""Compare resident models on the same five Italian FLEURS clips on Strix Halo."""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess

from regression import distance


def words(s):
    return re.findall(r"[\w']+", s.lower().replace("’", "'"))


def report(name, cases, lines, runs):
    data = [json.loads(s) for s in lines.splitlines()]
    if len(data) != runs * len(cases):
        raise ValueError(f"{name}: wrong number of results")
    audio = wall = edits = count = 0
    for i, (path, ref) in enumerate(cases):
        # The Qwen harness excludes its warmup. Discard ours here.
        rows = data[i*runs:(i+1)*runs][-3:]
        if any(Path(row["file"]) != path for row in rows):
            raise ValueError(f"{name}: unexpected file order")
        if len({row["text"] for row in rows}) != 1:
            raise ValueError(f"{name}: transcript varied across repeats on {path}")
        ms = statistics.median(row["wall_ms"] for row in rows)
        err = distance(words(ref), words(rows[0]["text"]))
        print(f"  {path.stem:28s} {ms:9.3f} ms  {err:2d} edits")
        wall += ms
        audio += rows[0]["audio_s"]
        edits += err
        count += len(words(ref))
    print(f"{name}: {edits}/{count} word edits ({100*edits/count:.2f}%), "
          f"{audio:.2f} s in {wall:.3f} ms ({audio*1000/wall:.2f}x real time)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strix", type=Path, help="strix-asr checkout with asr-bench and Qwen models")
    parser.add_argument("--binary", type=Path, default=Path("cohere_asr_rocm"))
    parser.add_argument("--models", type=Path, default=Path("."))
    args = parser.parse_args()
    base = args.strix / "tests" / "data" / "fleurs"
    files = [base / f"it_it_{i:04d}.wav" for i in range(3)]
    cases = [(p, p.with_suffix(".txt").read_text().strip()) for p in files]
    model = args.models / "cohere-transcribe-2.0"
    fixtures = model / "tests"
    samples = json.loads((fixtures / "samples.json").read_text())["samples"]
    cases.extend((fixtures / s["audio"], s["reference"]) for s in samples if s["language"] == "it")
    if len(cases) != 5:
        raise ValueError("Expected five Italian clips")
    requests = "".join(f"auto\tverbatim\t{p}\n"*4 for p, _ in cases)
    for path in (model, model.with_name(model.name + "-nano")):
        result = subprocess.run([args.binary.resolve(), "-d", path, "--batch", "--silent", "--json"],
                                input=requests, text=True, stdout=subprocess.PIPE, check=True)
        report(path.name, cases, result.stdout, 4)
    for size in ("1.7b", "0.6b"):
        qwen = args.strix / "models" / f"qwen3-asr-{size}"
        result = subprocess.run([args.strix / "asr-bench", qwen, *[p for p, _ in cases]],
                                env=dict(os.environ, STRIX_WARMUP="1", STRIX_REPEAT="3", STRIX_Q8="1"),
                                text=True, stdout=subprocess.PIPE, check=True)
        report(qwen.name, cases, result.stdout, 3)


if __name__ == "__main__":
    main()
