# Transcribe 2 measurements

## Reference agreement and throughput

Each row covers the same 28 public recordings, two in each of 14 languages,
once in each of the two transcription modes. Each checkpoint ships its own
expected transcripts and word timings. The test verifies the audio hashes,
forces the fixture language and compares Unicode strings including punctuation.
Exact matches measure implementation agreement with Cohere's model outputs.
Human reference text is used separately in the Italian comparison below.

| Backend and hardware | 2B exact | Nano exact | 2B speed | Nano speed |
| --- | ---: | ---: | ---: | ---: |
| OpenBLAS, Ryzen AI Max+ 395, 8 threads | 56/56 | 56/56 | 7.86× | 19.19× |
| ROCm, Radeon 8060S | 56/56 | 56/56 | 31.97× | 76.77× |
| CUDA, NVIDIA GB10 | 56/56 | 55/56 | 75.74× | 154.17× |
| Metal, Apple M5 Max | 56/56 | 55/56 | 50.62× | 112.40× |

The two differing results are the same punctuation substitution on Nano
in Chinese verbatim mode for `cmn_hans_cn-1759__row_000709.wav`. CUDA
and Metal output a comma where the reference has `。`. This is one
character out of 10,194 per affected suite. All 32 Italian comparisons
matched exactly across checkpoints, modes and backends.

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
OpenBLAS reproduced 1,883/1,883 word triples on 2B and 1,906/1,906 on Nano.
Each GPU matched 1,881/1,883 on 2B and 1,902/1,906 on Nano. All word labels
agreed. Across the two modes the differing boundaries were the Chinese
number `29` on 2B, and Japanese `成` and Polish `nowy` on Nano. The
largest difference was 400 ms. These values measure agreement with checkpoint fixtures.
Ground-truth timing accuracy requires independent annotations.

## Italian comparison with Qwen

This is a small comparison of **five public FLEURS clips** totaling 74.04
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
