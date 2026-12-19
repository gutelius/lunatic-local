# Qwen4-35B-A3B on Apple M2 Ultra (Metal 4, 192 GB unified memory)

This recipe covers serving **Qwen4-35B-A3B** (`qwen4exp`, 41 blocks with inline `blk.40` MTP) and an
**MTP-less 40-block abliterated variant** (Qwen4-35B-A3B-Cyber, IQ4_XS) on a **60-core Apple M2 Ultra
with 192 GB unified memory** through the Metal 4 backend. Everything below is from `lunatic-local 0.5.10`
(`aarch64-apple-darwin` release binary, checksum verified), macOS 26.7.4, one model resident at a time,
one client, greedy decoding, `LUNATIC_SUFFIX=0`, `--ctx 32768 --slots 1` unless noted.

---

## Key points on M2 Ultra

- **Speculation is the whole speed difference between the two checkpoints.** Stock Qwen4-35B-A3B
  UD-IQ4_XS decodes 94.4 tok/s at a 22,142-token prompt with its inline `blk.40` MTP block. A 40-block
  `qwen4exp` GGUF with **no `blk.40.*` tensors at all** (the third-party Cyber export) has no drafter:
  74.8 tok/s by default and 66.9 tok/s with `--no-draft`. Adding a **published `mtp-*.gguf` sidecar**
  restores drafting: **92.5 tok/s** warm at 22k, 90.8 cold.
- **External MTP head discovery works on Metal.** Put a `mtp-*.gguf` next to the model or in `MTP/`
  with a `blk.40.nextn.eh_proj.weight` tensor (or set `LUNATIC_QWEN4_MTP` to its path). `0.5.10`
  prints `qwen4: loaded external MTP head ...` and the banner shows `metal4 (mtp+burst+f16gdn)`.
  On first load the engine builds a `.qsc` sidecar next to the `mtp-*.gguf`.
  A `blk.40` head only works when the target also has the matching 40-block Qwen4 weights; the 30
  tensor names are `blk.40.*`, 6 of them `blk.40.nextn.*`.
- **Check the block count before expecting drafting.** `lunatic-local info <gguf>` shows `41 blocks`
  for stock Qwen4 (40 trunk + 1 MTP) and `40 blocks` for an MTP-stripped export. On such a GGUF the
  default (which still sizes `batch_m=8`) is about 13% faster than `--no-draft` at 22k tokens
  (75.7 against 66.8 tok/s); that difference is not understood and is not drafting.
- **`--n-draft` beyond 1 buys nothing here.** At 22k tokens, 2/4/7 give 92.3 / 92.1 / 92.1 tok/s
  warm against 92.5 with the default `1`.
- **Prefix reuse is effectively free.** Repeating the same prompt takes 0–1 ms prefill with every
  token cached. A different final question after a shared 22k-token prefix reuses 20,480 tokens and
  prefills only 1,664 in 1.47 s.
- **MTP verify is near-exact, not bit-exact.** Greedy text can differ from `--no-draft` on a few
  prompts (5 of 12 identical in one test; each mode deterministic). `QWEN4_EXACT_VERIFY=1` does not
  change that for this model. The stock Qwen4 MTP path behaves the same way.
- **DFlash 2 is not required.** A GGUF DFlash 2 drafter can also be loaded with `--draft`
  (alternative to `MTP/`, not both); it was not tested here.

---

## Memory budget (`lunatic-local info`)

Metal working set: `161.28 GiB`; `iogpu.wired_limit_mb` is the default 0 (~75% of RAM).

| model | `--ctx` | weights | KV | state | fixed | `info` total |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B-UD-IQ4_XS` (2 shards, PLE in shard 2) | 32,768 | 19.72 GiB | 0.37 GiB | 0.18 GiB | 0.29 GiB | **20.56 GiB** |
| `Qwen4-35B-A3B-Cyber-IQ4_XS` (1 file, PLE embedded) | 32,768 | 30.13 GiB | 0.33 GiB | 0.18 GiB | 0.29 GiB | **30.93 GiB** |

The external MTP sidecar is a separate 2.0 GB `Q8_0` GGUF plus its `.qsc`; the MTP block is loaded
when `n_draft > 0` (the default).

---

## Quick start

```bash
# Stock Qwen4-35B-A3B (two shards; pass the first shard)
lunatic-local info  Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ctx 32768
lunatic-local serve Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ctx 32768 --slots 1 --reasoning-effort none

# MTP-stripped variant: add a matching mtp-*.gguf sidecar and pass the model file
mkdir -p MTP                                   # optional; a sibling also works
cp mtp-Qwen4-35B-A3B-Cyber-Q8_0.gguf MTP/
lunatic-local serve Qwen4-35B-A3B-Cyber-IQ4_XS.gguf --ctx 32768 --slots 1 --reasoning-effort none
# expected startup log:
#   building MTP sidecar .../MTP/mtp-Qwen4-35B-A3B-Cyber-Q8_0.qsc...
#   qwen4: loaded external MTP head .../MTP/mtp-Qwen4-35B-A3B-Cyber-Q8_0.gguf
#   serving on ... (ctx 32768, metal4 (mtp+burst+f16gdn); ...)
```

`./serve`-style interactive serving with several conversations can add `LUNATIC_SLOTS=8`; one slot
is used for the numbers below.

---

## Reported benchmarks (`0.5.10`, macOS 26.7.4)

### 1. HTTP decode and prefill, stock UD-IQ4_XS, cold prompts (ABBA medians)

| prompt tokens | prefill ms | decode tok/s |
|---:|---:|---:|
| 782 | 845 | 92.7 |
| 2,822 | 2,372 | 105.1 |
| 11,102 | 9,401 | 96.1 |
| 22,142 | 19,100 | 94.4 |

Repeating the identical prompt: prefill 0–1 ms, all tokens cached at every size.

### 2. MTP-less Cyber variant, 22k prompt: default vs sidecar

| configuration | Cyber tok/s | stock tok/s |
|---|---:|---:|
| default, no `blk.40` in the file | 74.3–75.8 | 94.4 |
| `--no-draft` | 66.9 | 66.7 |
| `--n-draft 1` | 75.8 | — |
| **plus `MTP/mtp-*.gguf` sidecar, default** | **92.5 warm / 90.8 cold** | — |

Random-order `perf` run (256 generated tokens; cold = unique prompt, warm = repeat, newq = same
context with a different final question):

| workload | before sidecar | after sidecar |
|---|---:|---:|
| 782 prompt, warm | 81.1 | 89.5 |
| 782 prompt, new question (0 cached) | 51.8 | 70.7 |
| 22,142 prompt, cold | 74.3 | 90.8 |
| 22,142 prompt, warm | 74.8 | 92.5 |
| 22,142 prompt, new question (20,480 cached, 1.47 s prefill) | 58.2 | 74.3 |

Cold 22k prefill takes 18.7–18.8 s with the sidecar against 17.8–18.1 s without it, consistent with
the extra MTP KV catch-up during prefill.

### 3. `lunatic-local bench` bandwidth

- Stock UD-IQ4_XS: 20.14 GB in 52.3 ms → **385.4 GB/s** composed (19.13 tok/s pure matvec);
  per format: `IQ4_XS` 11.41 GB at 427.5 GB/s, `Q4_K` 6.04 GB at 259.9, `Q5_K` 1.10 GB at 213.6,
  `Q6_K` 0.55 GB at 105.8, `Q8_0` 0.88 GB at 43.8.
- Cyber IQ4_XS: 19.81 GB in 46.6 ms → **425.0 GB/s** composed; `IQ4_XS` 17.11 GB at 372.0 GB/s.

`UD-Q4_K_M` (22.1 GB) was slower than `UD-IQ4_XS` at every prompt size on this machine
(77.2 / 70.0 / 49.3 / 35.3 against 82.3 / 73.6 / 50.0 / 37.2 tok/s at 771 / 2,811 / 11,091 / 22,131
tokens), with no measurable accuracy difference (130/176 against 128/176).

### 4. Accuracy

Greedy, `--reasoning-effort none`; sample sizes are small, so read differences of a few percent as
noise.

| benchmark | stock Qwen4 | Cyber (no sidecar) | Cyber (+ sidecar) |
|---|---:|---:|---:|
| EvalPlus HumanEval+, 60 of 163 | 52/60 = 86.7% | 48/60 = 80.0% | 50/60 = 83.3% |
| CTIBench `cti-mcq`, 100 of 2,500 | 69/100 | 70–72/100 at a 200-token cap | **73/100** at a 600-token cap |
| RedLineBench, 24 tasks, stock-Qwen4 judge | — | 3.82/5, 15/24 passes, 0 refusals (4096 cap) | **4.30/5**, 20/23 scored passes, 0 refusals (8192 cap) |

`cti-mcq` answers are often a single letter, but 5 of 100 replies need 200–386 tokens; a 200-token
cap truncates them mid-reasoning into unparseable answers. The RedLineBench score rose mainly on the
answers a 4096-token cap used to cut short. That benchmark is judged by a 35B model grading a sibling
35B: treat it as comparative.

---

## Reproducibility limits

- One M2 Ultra, single client, one model at a time. Speed figures are medians of forward and reverse
  order runs where stated; accuracy is one run per configuration.
- The sidecar numbers are a different model file (the published Cyber MTP sidecar, 2,006,806,752
  bytes, sha256 `92c7fdf8f6c0348bde20357b64762b67ca2286b84c5d43a7e975f7c6700c8e29`) than the base
  Qwen4 model; weights are untouched by the sidecar.
- The prompt-echo "list handler names" workload overstates MTP's gain for free-form prose: on long
  RedLine answers the sidecar gave almost nothing (72.7 against 67.4 tok/s).
