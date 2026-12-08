# Transcribe 2 measurements

## Italian latency before and after optimization

Both versions ran the same two public Italian recordings (35.04 seconds
total), using automatic language selection, verbatim output and no word
timing. The baseline is commit `3b05e6f`. For each binary and model,
discard one warmup per clip, take the median of five subsequent requests
per clip and sum the two medians. These are elapsed inference times with
the model resident. The transcript was identical across repeats and
between versions in every comparison.

| Hardware | 2B before → after | Speedup | Nano before → after | Speedup |
| --- | ---: | ---: | ---: | ---: |
| OpenBLAS, Ryzen AI Max+ 395, 8 workers | 4214.7 → 2008.0 ms | 2.10× | 1678.4 → 656.3 ms | 2.56× |
| ROCm, Radeon 8060S | 998.1 → 612.1 ms | 1.63× | 414.4 → 287.3 ms | 1.44× |
| CUDA, NVIDIA GB10 | 405.1 → 331.2 ms | 1.22× | 201.5 → 162.3 ms | 1.24× |
| Metal, Apple M5 Max | 626.2 → 439.7 ms | 1.42× | 281.9 → 186.8 ms | 1.51× |

For 2B, the largest encoder gains came from distributing OpenBLAS work
across one team of workers (2806 → 1395 ms) and using RDNA 3 wave matrix
instructions on the 8060S (434 → 201 ms). Most of the gains on Metal
and CUDA came from the decoder (371 → 195 and 280 → 206 ms respectively).

Save a copy of the previous executable before rebuilding. To reproduce
the ROCm comparison with both sets of test files downloaded, run

```sh
python3 tests/bench.py ./cohere_asr_rocm cohere-transcribe-2.0 \
    cohere-transcribe-2.0-nano --baseline /path/to/old/cohere_asr_rocm --repeat 5
```

Omit `--baseline` to measure a single build. Use `--languages it en` for
another selection of fixtures or `--timestamps` to include alignment.

## Short recordings and process startup

For a four-second excerpt from the beginning of `it_it-1694__row_000233.wav`,
the two columns below measure different ways of running 2B. Resident time
is the median of seven requests after one warmup. Fresh-process time is
the median of three separate invocations of `BINARY -d MODEL -i excerpt.wav`
with the filesystem cache warm. It includes process startup, model loading,
inference and exit. It excludes media conversion and Telegram overhead.

| Backend | Resident before → after | Fresh process before → after |
| --- | ---: | ---: |
| OpenBLAS | 626 → 327 ms | 2042 → 1733 ms |
| ROCm | 139 → 91 ms | 995 → 858 ms |
| CUDA | 66 → 52 ms | 1404 → 1146 ms |
| Metal | 87 → 69 ms | 648 → 533 ms |

On the 8060S, loading the 2B model took a median 717 ms in the new
binary. A caller that keeps the model loaded with `--batch` or the C API
avoids this cost on subsequent requests.

## Reference agreement and throughput

Each row covers the same 28 public recordings, two in each of 14 languages,
once in each of the two transcription modes. Each checkpoint ships its own
expected transcripts and word timings. The test verifies the audio hashes,
forces the fixture language and compares Unicode strings including punctuation.
Exact matches measure implementation agreement with Cohere's model outputs.
Human reference text is used separately in the Italian comparison below.

| Backend and hardware | 2B exact | Nano exact | 2B speed | Nano speed |
| --- | ---: | ---: | ---: | ---: |
| OpenBLAS, Ryzen AI Max+ 395, 8 workers | 56/56 | 56/56 | 16.41× | 50.03× |
| ROCm, Radeon 8060S | 56/56 | 55/56 | 51.21× | 109.08× |
| CUDA, NVIDIA GB10 | 56/56 | 56/56 | 94.61× | 190.61× |
| Metal, Apple M5 Max | 56/56 | 55/56 | 73.74× | 170.78× |

The two differing results are the same punctuation substitution on Nano
in Chinese verbatim mode for `cmn_hans_cn-1759__row_000709.wav`. ROCm
and Metal output a comma where the reference has `。`. This is one
character out of 10,194 per affected suite. The previous version differed
on CUDA and Metal for this clip. All 32 Italian comparisons matched
exactly across checkpoints, modes and backends.

Speed is audio duration divided by summed inference wall time for one
resident pass over 976.8 seconds per model and backend. The first request
is included. Loading the checkpoint, reading WAVs and optional word timing
are excluded. There is one recording in flight at a time. Throughput varies
with clip length, speech density and other work on the machine.

Reproduce with the downloaded test data and the desired executable

```sh
python3 tests/regression.py ./cohere_asr_rocm cohere-transcribe-2.0
python3 tests/regression.py ./cohere_asr_rocm cohere-transcribe-2.0-nano
```

### Word timing

A second pass with `--timestamps` produced the same transcript agreement.
All four backends matched every 2B word triple (1,883/1,883). For Nano,
OpenBLAS matched 1,906/1,906 triples, Metal 1,902, ROCm 1,900 and CUDA
1,898. All word labels agreed. The only differences larger than 10 ms
were the end times for the Japanese piece `成` on the GPUs, 80 ms earlier
than the fixture in both modes. These results measure agreement with the
checkpoint fixtures. Ground-truth timing accuracy requires independent
annotations.

## Italian comparison with Qwen

The following comparison was recorded with `3b05e6f` before the speed
optimizations above. It uses **five public FLEURS clips** totaling 74.04
seconds and 138 reference words. Three came from the strix-asr fixtures
(`it_it_0000` through `it_it_0002`) and two from the Cohere fixtures
(`it_it-1694__row_000233` and `it_it-1842__row_000443`). These are read
sentences. No private voice notes were used. Conversational speech,
regional accents, background noise and Opus compression need separate tests.

| Resident model on Radeon 8060S | Total time | Speed | Word edits | WER |
| --- | ---: | ---: | ---: | ---: |
| Transcribe 2, 2B | 2.183 s | 33.92× | 0/138 | 0.00% |
| Qwen3-ASR 1.7B, Q8 decoder | 7.250 s | 10.21× | 3/138 | 2.17% |
| Transcribe 2 Nano | 0.905 s | 81.85× | 2/138 | 1.45% |
| Qwen3-ASR 0.6B, Q8 decoder | 3.392 s | 21.83× | 9/138 | 6.52% |

Both systems selected the language automatically and used their default
segmentation. Cohere ran in verbatim mode. Each model was loaded once.
For each clip, discard one warmup, take the median of three measured runs
and sum the five medians. Wall time excludes loading and file I/O. The
resulting speed ratios were 3.32× for the larger pair and 3.75× for the
smaller pair. The models differ in size, architecture and numerical format.

For WER, lowercase text, normalize curly apostrophes, keep word characters
and apostrophes, and sum per-clip word-level Levenshtein distances. This
counts an elision written as two words as multiple edits. Nano twice
rendered *rachide* as *arachide*. Qwen 1.7B omitted *in*, *ha* and *il*.
The sample is too small to rank general Italian accuracy.

Run the comparison on Strix Halo with both checkpoints installed, the
2B fixtures downloaded, and a strix-asr checkout containing `asr-bench`,
the two Qwen checkpoints under `models/` and the Italian FLEURS data

```sh
python3 tests/italian.py ~/strix-asr
```
