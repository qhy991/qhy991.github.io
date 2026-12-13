---
layout: post
title: "Inkling-2-Mini: Breaking the M5 Ultra Single-Token Bandwidth Wall Inside 19.6 GB"
date: 2026-12-12 09:00:00 +0800
author: Haiyan Qin
tags: [EngineTailor, ApxInf, Metal 4, MLX, Apple Silicon, Roofline, MoE, Speculative Decoding, Inkling-2]
experiment: inkling
reading_time: 13
excerpt: "Squeezing a 26.4B looped MoE onto 19.6 GB at 195.8 tok/s of lossless BF16 decode (4/4 bit-exact), 15.8% past the 169.1 tok/s M=1 single-token bandwidth wall. Three measurement-driven fixes: slot_m4 dedup that amortizes one weight read over 8 verify rows, a ported Qwen4 Q6 screen that first ran 27% slower until xstats were hoisted out of the inner loop, and the multi-turn ShortConv fork at character 101 plus the 320K memory cliff."
cover_image: /assets/blog-inkling2-m5ultra-cover-en.svg
lang: en
math: true
translation: /2026/12/12/inkling2-26b-breaking-dram-roofline/
---

26.4B parameters in a looped MoE, all of it living inside 19.6 GB of peak RSS on an idle Apple M5 Ultra (Metal 4, the APXInf engine). A 48 GB Mac runs the whole thing and still leaves half its memory to the system.

How fast can single-stream decode go? **195.8 tok/s, lossless BF16, 4/4 bit-exact**. That number sits **+15.8%** above the 169.1 tok/s M=1 single-token DRAM bandwidth ceiling. By the usual reasoning a single-token decode cannot cross that wall. It crossed it.

<div class="metric-strip">
  <div><strong>195.8</strong><span>tok/s lossless BF16 · 4/4 bit-exact</span></div>
  <div><strong>+15.8%</strong><span>past the 169.1 tok/s M=1 wall</span></div>
  <div><strong>19.6 GB</strong><span>peak RSS · fits a 48 GB Mac</span></div>
  <div><strong>608 MB</strong><span>saved by the shared Q6 screen</span></div>
</div>

This is not meant to read like a report of "table 1 through table 8". Pushing a 26.4B looped MoE to 195.8 tok/s of bit-exact decode is worth telling through **three moments when a measurement overturned intuition**. Each time the profiler pointed one way, and a controlled experiment showed the answer was somewhere else.

---

## First case: the 169.1 tok/s single-token wall

At M=1, each token costs 48 loop visits that must pull 5.18 GB from DRAM: dense BF16 weights 2.78 GB, MoE experts 1.84 GB, the Q6 screen 0.39 GB, plus 0.17 GB of KV for 40 sliding-window layers.

```text
traffic  = 2.78 + 1.84 + 0.39 + 0.17 = 5.18 GB / token
OI(M=1)  = 9.82 GFLOPs / 5.18 GB      = 1.90 FLOPs/Byte
100% STREAM limit = 5.18 GB / 876 GB/s = 5.91 ms  →  169.1 tok/s
measured MTP-OFF                       = 84.5 tok/s
```

5.91 ms is the hard limit. Even with zero GPU overhead and 100% of the 876 GB/s STREAM bandwidth, a single-token decode never crosses 169.1 tok/s. On this machine MTP-off measured 84.5 tok/s.

The way through is to amortize 8 verify rows over a single weight read: L=8 speculative verify with `slot_m4` dedup, where one verify pass covers 8 rows, the fixed weights are read once, and repeated experts are deduplicated by 19.3%. The naive route is 8×8 = 64 experts, 18.05 GB per cycle; `slot_m4` gives U(8) = 51.6 unique experts, 15.21 GB per cycle, 2.84 GB less. Measured read bandwidth lands at 808–839 GB/s, or 92–96% of STREAM peak. Operational intensity becomes 8 × 9.82 / 15.21 = 5.14 FLOPs/Byte, 2.7× the M=1 figure. Each cycle accepts 3.0–5.3 tokens, cycle median 15.9–19.9 ms, and the measured lossless result is 195.8 tok/s.

<figure>
  <img src="/assets/blog-inkling2-roofline-transcend-en.svg" alt="M=1 single-token decode against the 169.1 tok/s bandwidth wall, versus the operational intensity after L=8 speculative verify with slot_m4 dedup" width="1120" height="460">
  <figcaption>Left is the M=1 wall: 5.18 GB/token, OI = 1.90 FLOPs/Byte, hard limit 169.1 tok/s. Right is L=8 verify reading the fixed weights once and deduplicating repeated experts by 19.3%: U(8) = 51.6 unique experts, 15.21 GB/cycle, 808–839 GB/s, operational intensity lifted to 5.14 FLOPs/Byte.</figcaption>
</figure>

With `#pragma clang fp contract(off)` locking the accumulation order, 4/4 long OpenCode coding tasks are bit-exact under FNV-1a hashing.

---

## Second case: why porting Qwen4's Q6 screen made it slower first

Inkling-2's screen started as a Q8/g64 screen. At L=8 it ran 1.28 ms and held 492 MB: VerifyHeadScreen owns 492 MB, the draft LM-head keeps a second 492 MB copy, 984 MB together; a 7-step draft costs 2.50 ms. Shorter L is faster, L=3 at 0.69 ms and L=6 at 1.04 ms.

Porting qwen4's Q6 screen over as-is made it slower: 1.63 ms at L=8, **a 27% regression**. The odd part is that read traffic did fall by 100 MB, from 492 MB to 392 MB. Less traffic, and yet slower.

The difference is R. qwen4 is R=1, Inkling-2 is R=8. The 201K-row inner loop recomputes abs, square, 3 `simd_shuffle`s and a sqrt per row; R=1 runs it once, R=8 runs it for 8 rows, 216 shuffles and 72 sqrts per row, and the path turns compute-bound. **Bandwidth-bound at R=1 is not bandwidth-bound at R=8.**

What worked was hoisting 1.1 KB of xstats and sharing one copy of the screen between verify and draft:

- one small kernel computes xgsum, xgl2, xl1 up front, so the 201K-row loop has 0 shuffles and 0 sqrts;
- verify and draft share the Q6 weights, saving 608 MB;
- the draft fuses QKV and MLP, 2.28 ms and 66 fewer kernels.

At L=8 that is 1.16 ms, 9.4% faster than the Q8 screen, 608 MB less RAM, 0 fallbacks; L=3 is 0.65 ms, L=6 is 0.93 ms, 4/4 bit-exact.

<figure>
  <img src="/assets/blog-inkling2-q6-hoist-en.svg" alt="Three stages of the Q6 screen: the original Q8, the Qwen4 Q6 ported across that ran 27% slower, and the hoisted xstats version with a zero-copy share" width="1120" height="430">
  <figcaption>One Q6 screen, three forms. Porting it across turns compute-bound at R=8; hoisting the 1.1 KB of xstats leaves the 201K-row loop with 0 shuffles and 0 sqrts, and sharing the weights between verify and draft saves another 608 MB.</figcaption>
</figure>

---

## Third case: the two production walls

Getting inference to run at all is half of it. Wiring the model into real multi-turn chat and long-context agents runs into two more walls.

<div class="callout">
<strong>A · Multi-turn cache: why the answer forks at character 101</strong>
The cache trimmed the KV but forgot the 192 ShortConv (K=4) convolution buffers. After the first turn's decode is discarded, the 192 Conv1D buffers still sit at {P+D-3..P+D-1} and fold the discarded answer into the next turn, so greedy decoding silently diverges from the cold-start answer at character 101. The fix takes one atomic snapshot of KV, SWA and the 48×4 ShortConv, only 3.83 MB, restored at any capture point at or below the longest common prefix. Warm first token drops from 2.43 s to 0.28 s at 26K, 8.79×, and to 211 ms at 242K, 1395×. Multi-turn agentic coding goes end to end from 117.6 s to 51.9 s, 2.27×, zero drift.
</div>

<div class="callout">
<strong>B · The 320K memory cliff: from 87 GB of paging collapse to 31.9 GB inside a 48 GB Mac</strong>
The first version was a 48-visit full KV at 192 KiB/token, which needs 87.0 GB plus 4.4 GB of swap at 317K and collapses to 1.0 tok/s and a 547 s first token. A 40-layer sliding-window ring-KV plus 8 global BF16 layers at 32 KiB/token holds 35.7 GB at 320K, 0 swap, 126.6 tok/s. One opt-in switch puts the global KV in symmetric Q8 at 16 KiB/token: 31.9 GB at 320K, 100% token-exact. So a 48 GB Mac runs losslessly to 240K out of the box, and a single line, `APXINF_INKLING2_KV_QUANT=q8`, takes it to 320K without paging.
</div>

<figure>
  <img src="/assets/blog-inkling2-shortconv-cliff-en.svg" alt="Two production walls: the ShortConv multi-turn fork at character 101, and the 320K memory cliff from 87 GB of paging down to 31.9 GB" width="1120" height="460">
  <figcaption>A: trimming only the KV and forgetting the 192 ShortConv buffers folds the discarded answer into the next turn, and greedy decoding silently diverges at character 101. B: a 48-visit full KV needs 87.0 GB plus 4.4 GB of swap at 317K; 40-SWA ring-KV plus Q8 global KV compresses 320K to 31.9 GB, zero swap.</figcaption>
</figure>

---

## Scorecard and boundaries

Measured on an idle Apple M5 Ultra (Metal 4, the APXInf engine):

| configuration | tok/s | peak RSS | correctness | notes |
|---|---:|---:|---|---|
| oMLX 0.8.2 (reference, 4K–16K) | 68.9 | — | — | same machine, same weights |
| APXInf MTP-off (M=1) | 84.5 | — | lossless | measured with speculation off |
| **APXInf Lossless BF16 (default)** | **195.8** | **19.6 GB** | **4/4 bit-exact** | slot_m4 dedup, +15.8% past the wall |
| Dense Q8 (opt-in) | 204.3 | — | — | single token |
| Batch B=4–8 (opt-in) | 276 | — | — | ragged continuous batching |
| 320K ring-KV + Q8 (opt-in) | 126.6 | 31.9 GB | 100% token-exact | `APXINF_INKLING2_KV_QUANT=q8` |

### Pick a configuration by context length

A **48 GB** Mac runs losslessly to **240K** context out of the box; to reach **320K**, add one line, `APXINF_INKLING2_KV_QUANT=q8`:

```sh
APXINF_INKLING2_KV_QUANT=q8 ./target/release/apxinf generate \
  --model /path/to/Inkling-2-Mini --model-name metal_inkling2 --device metal --greedy \
  --max-tokens 256 --prompt 'Explain the Roofline memory-bandwidth wall in one sentence.'
```

The boundaries, stated plainly:

- **195.8 tok/s is the default lossless line, 4/4 bit-exact**; Dense Q8 at 204.3 tok/s and B=4–8 at 276 tok/s are opt-in tiers, not the default.
- **19.6 GB is the peak RSS below 320K**; the 31.9 GB on the cover is the 320K ring-KV plus Q8 configuration.
- **Every number is measured on an idle Apple M5 Ultra only**; other chips share the same Metal kernels but need their own bandwidth anchors and wall calibration, and cores do not scale linearly.
- **Crossing the wall comes from speculative-verify dedup, not from shrinking the weights**: the default lossless line gives up no bit, 4/4 bit-exact.

The same machine carries a second line, the story of Qwen4's 35B hybrid MoE, told in the sister note [Squeezing a 35B Hybrid MoE to 214 tok/s: Four System Investigations on One Mac](/2026/12/12/qwen4-35b-apple-m5-ultra-en/).

**Code and technical reports**: every Metal 4 kernel and the Rust engine live in [ApxInf](https://github.com/infinigence/ApxInf); the fuller hardware calibration and verification tables are in [EvoInf-Labs Tech Reports](https://github.com/EvoInf-Labs/tech-reports).
