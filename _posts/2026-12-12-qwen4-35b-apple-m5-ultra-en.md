---
layout: post
title: "Squeezing a 35B Hybrid MoE to 214 tok/s: Four System Investigations on One Mac"
date: 2026-12-12 08:00:00 +0800
author: Haiyan Qin
tags: [EngineTailor, ApxInf, Metal 4, MLX, Apple Silicon, Roofline, MoE, Qwen4]
experiment: qwen
reading_time: 14
excerpt: "On an Apple M5 Ultra, Qwen4-35B-A3B-FP8 goes from 56 tok/s to 127.5 tok/s (384/384 bit-identical) and 214.4 tok/s in 4-bit. Four real investigations: a phantom CPU bottleneck, an invisible second sync, a Cauchy-Schwarz lossless vocabulary screen, and the 2.56 ms launch wall that pins three independent configurations to one straight line."
cover_image: /assets/blog-qwen4-m5ultra-cover.svg
lang: en
math: true
translation: /2026/12/12/qwen4-35b-apple-m5-ultra/
---

35B parameters, a 40-layer hybrid architecture (30 layers of linear-attention Gated-Delta-Net plus 10 layers of block-sparse full attention, QSA), 81 four-way Hyper-Connection residual nodes, 256 routed experts with 8 active on each step, and an `lm_head` whose 248K-entry vocabulary alone costs 1.02 GB in BF16.

How fast can a structural monster like this run on a single Apple M5 Ultra (80-core Metal 4 GPU, 96 GB unified memory) at batch size 1?

The answer: **without changing a single bit of output** (across the 1K / 4K / 16K context windows it generates 384/384 strictly identical tokens), **127.5 tok/s** (7.84 ms/tok, 2.27× faster than the native reference and 1.73× faster than oMLX 0.8.2). Switch to the optional 4-bit `q4_ultra` preset and it reaches **214.4 tok/s** (4.67 ms/tok, 3.81× the native reference and 2.90× oMLX), while using 20 GB less peak memory.

In the interactive experiment below the token text is this M5 Ultra's real greedy output, and the arrival times are reconstructed from each configuration's measured TPOT, with token $i$ landing at the first-token clock plus $i \times \mathrm{TPOT}$. Hit **"Start real-time 1× race"** to compare four configurations answering the same question at their relative cadence; or switch to the last two tabs and drag the sliders to play with the Roofline launch wall and the vocabulary bit-width cliff.

<figure class="interactive-demo-figure" style="margin: 2.2em 0;">
  <div style="border: 1.5px solid #0a0d0f; background: #0a0d0f; overflow: hidden;">
    <iframe src="/assets/html/qwen4-m5ultra-demo-en.html" title="Qwen4-35B Apple M5 Ultra live speed race and interactive Roofline experiment" style="display: block; width: 100%; height: 640px; border: 0;" loading="lazy"></iframe>
  </div>
  <figcaption>The token text in all four traces is real greedy output from an idle Apple M5 Ultra (macOS, MLX 0.32.4, 0 swap, thermal pressure 0); the arrival times are reconstructed from each configuration's measured TPOT, so what the race compares is the per-token cadence, not real per-token arrival times. oMLX 0.8.2 has no recorded stream and replays the same lossless output at its measured 13.54 ms/tok (73.8 tok/s) on the same hardware and weights, so the four sit side by side for intuition.</figcaption>
</figure>

<div class="metric-strip">
  <div><strong>127.5</strong><span>tok/s lossless (384/384)</span></div>
  <div><strong>214.4</strong><span>tok/s q4_ultra (3.81×)</span></div>
  <div><strong>987 GB/s</strong><span>marginal decode BW</span></div>
  <div><strong>2.56 ms</strong><span>fixed launch wall</span></div>
</div>

This note is not meant to read like a report of "table 1 through table 8". In dragging a complex model from 17.77 ms down to 7.84 ms and 4.67 ms, what actually paid off was **four moments when intuition was proven wrong**: each time the profiler pointed east, and only the controlled experiment showed the real cause was west.

---

## Case 1: The 4.1 ms that vanished — why does deleting the "slowest CPU call" make the GPU 1 ms slower?

Once lossless decode was down to 8.1 ms and 4-bit was down to 5.0 ms, we put a high-resolution timer on every stage of a single `step()` on the Rust side. The numbers were immediately exciting:

```text
Default-Lossless (total 8,099 µs):
  embed + ple + hc + gdn + qsa + moe  :   703 µs  (all graph building together is only 0.7 ms)
  18 × async_eval()                   : 4,073 µs  <-- a full 4.1 ms! Over half!
  eval_wait (final sync)              : 3,238 µs
  scalar_read (reading the token ID)  :    51 µs
```

Seeing `18 × async_eval() = 4.07 ms`, any engineer's first reaction is identical: flushing `async_eval` every 3 layers is far too eager, and the CPU is burning half its time submitting Metal command buffers in driver overhead. Delete all 18 of those intermediate flushes, leave only one `eval` at the end, and surely we save 2–3 ms?

We did exactly that (`w0_e0_single`, 0 intermediate `async_eval` calls). The measured numbers threw cold water on it:

- **Default-Lossless**: from **8.08 ms → 8.80 ms**, slower by **+0.72 ms**;
- **`q4_ultra`**: from **4.96 ms → 6.00 ms**, outright **+1.05 ms** slower!

Why does deleting a call that "cost 4.1 ms" make the run a full 1 ms longer?

The answer is in another controlled comparison. Run the **exact same 18 `async_eval` calls** under `q4_ultra` — the same 40-layer loop on the CPU side, the same operator count, the same 18 calls — and the `async_eval` cost itself drops from **4.07 ms to 2.26 ms**!

Not one line of CPU code changed. Why would it save 1.8 ms just because the weights got lighter? Because those 4.07 ms were never CPU cost at all: they are **GPU backpressure from MLX's bounded in-flight queue**.

Plotted on a CPU/GPU timeline, it is obvious at a glance:

<figure>
  <img src="/assets/blog-qwen4-async-mirage-en.svg" alt="CPU and GPU execution timeline: explaining the async_eval backpressure mechanism and the removal of the hidden 51-microsecond second sync at the end" width="1040" height="430">
  <figcaption>A: with the intermediate async_eval removed, the CPU spends ~1.05 ms building all 40 layers while the GPU sits completely idle; B: with one async_eval every 3 layers, the first layers are dispatched at once and the GPU runs full with no bubbles, while the CPU "backpressure-waits" behind a full queue in the second half, masquerading as 4.1 ms of CPU time; C: removing the second sync at the end of .to_i32_scalar() saves another 0.08–0.10 ms.</figcaption>
</figure>

This mirage is a classic one: **the wall-clock cost of an asynchronous submission call is often exactly the time spent waiting for the GPU to free up a slot once the queue is full**. Misread that as a CPU bottleneck and merge the submissions, and you only re-expose ~1 ms of graph-building and encoding latency that was previously hidden behind GPU execution, right onto the critical path.

---

## Case 2: The second round-trip hidden inside `.to_i32_scalar()`

On the far right of that timeline sits one very unremarkable little number:

```text
scalar_read : 51.4 µs
```

51 microseconds sounds tiny, but stop for a second. This machine has **unified memory**, and the line above, `eval_step_with_gdn_state()`, has just synchronized the GPU. The next token ID is sitting quietly in shared memory. Does reading one 4-byte integer from memory take 51,400 nanoseconds? An L3 cache miss costs 20 nanoseconds. Here we have invented **2,500×** the time out of nothing!

Follow the call chain into `crates/apxinf-mlx/src/array.rs`, and the culprit appears at once:

```rust
// Original: every generated token ends by quietly firing another GPU round-trip after the main sync
pub fn to_i32_scalar(&self) -> Result<i32> {
    let casted = self.astype(Dtype::Int32)?;     // 1. insert a new Metal cast node
    let contig = casted.contiguous()?;           // 2. insert a contiguous node
    mlx_eval(&contig)?;                          // 3. build another Command Buffer and submit it to the GPU
    mlx_synchronize(&stream)?;                   // 4. do a full CPU<->GPU sync round-trip again!
    Ok(read_i32(&contig))
}
```

Every greedy decode step, the trailing `eval_step_with_gdn_state()` fires one round of `mx::eval + mx::synchronize`, and right after it `.to_i32_scalar()` wraps its own `cast + contiguous + eval + synchronize` layer around it — one extra no-load Metal round-trip for nothing!

The fix is clean:
1. Add `eval_nosync()` to `Stream`, so an already-ready `u32`/`i32` scalar node gets `mx::eval`'d together with the main computation graph (MLX waits internally for the needed arrays to be ready, with no redundant sync inserted);
2. Add `to_i32_scalar_ready()` / `to_u32_scalar_ready()`, which read those 4 bytes straight from the materialized unified-memory pointer.

After the change, `scalar_read` drops from **51.4 µs straight to 0.96 µs**, and both the lossless and 4-bit lines pick up **0.08–0.10 ms** per token for free, with 100% bit-identity.

---

## Case 3: Without changing a bit, how do we cut a 1.02 GB `lm_head` to 429 MB?

Qwen4 has a design that is a headache for edge inference: **a 248,320-entry vocabulary, and the head does not share weights with the input embedding**. The final `lm_head` matrix multiply alone ($248{,}320 \times 2048$, BF16) has to move **1.017 GB** of weights — nearly a fifth of the entire 35B model's active per-step traffic.

On the lossless default line we cannot just quantize it to Q4 and call it done, because the default line has one iron rule: **1K / 4K / 16K free generation, 384/384 token-exact bit-identity**. If even 1 token in 1000 derails on quantization error, autoregressive snowballing changes everything after it.

Can we **carry only quantized weights and still prove mathematically that argmax is 100% identical to full-precision BF16**?

We can. That is the **Certified LM-Head Screen** we implemented in APXInf.

The idea has two steps:
1. **Coarse screen**: for all 248,320 rows, read only the quantized weights $\hat{w}_i$ and compute an approximate inner product $\hat{y}_i = \hat{w}_i \cdot x$, while deriving a **strict mathematical error bound** $\varepsilon_i \ge |y_i - \hat{y}_i|$ for each row.
2. **Eliminate and refine**: find the current highest lower bound $L^* = \max_j (\hat{y}_j - \varepsilon_j)$. Any vocabulary row with $\hat{y}_i + \varepsilon_i < L^*$ mathematically **cannot** be the true argmax, so drop it outright; only the rare "survivors" go on to read the real BF16 row and run an exact dot product in the same accumulation order as the reference. If the survivors exceed the limit (1,024 rows), fall back safely to full BF16.

The earlier version used Q8/g64 with a Hölder ($L_\infty \cdot L_1$) bound, cutting memory and per-step traffic from 1,017 MB to **556.2 MB** with 0 fallbacks. Could we push further, to 6-bit, 5-bit, even 4-bit?

The crux is the tightness of the inequality. For each quantization group of size $G=64$, write the error vector as $e_{i,g} = w_{i,g} - \hat{w}_{i,g}$ and the activation sub-vector as $x_g$:

- **Old Hölder bound**: $|e_{i,g} \cdot x_g| \le \|e_{i,g}\|_\infty \cdot \|x_g\|_1$, which assumes every element simultaneously hits its maximum quantization error — very conservative;
- **New Cauchy–Schwarz ($L_2 \cdot L_2$) bound**:

$$|\hat{y}_i - y_i| \le \sum_{g=1}^{2048/G} \|w_{i,g} - \hat{w}_{i,g}\|_2 \cdot \|x_g\|_2$$

Grouping at $G=64$ isolates activation outliers into a small number of groups, and the $L_2$ norm tightens each group's error bound by about **$\sqrt{3} \approx 1.73\times$** (you only need one FP16 precomputed $\|e_{i,g}\|_2$ per row per group at load time). That let us sweep bit-width and group size all the way from Q8 down to Q4:

<figure>
  <img src="/assets/blog-qwen4-certified-lmhead-en.svg" alt="Certified Q6 g64 Cauchy-Schwarz L2 vocabulary screening mechanism and the Q8-to-Q4 bit-width fallback cliff" width="1040" height="430">
  <figcaption>Every point still guarantees 384/384 bit-identity (since survivors over the limit fall back to full BF16). Q6/g64 L2 sits exactly on the edge of the cliff as the single global optimum: 1 bit less to Q5 and the fallback rate shoots to 13.8%–25.9%, making it slower end to end than Q8.</figcaption>
</figure>

The sweep reads like a clean phase-transition curve:

| Screen config | Vocabulary resident/moved size | End-to-end 1K TPOT | Fallbacks (rate) | 384-step bit-identity |
|---|---:|---:|---:|---:|
| BF16 full (no screen) | 1,017.1 MB | — | 0 (0%) | 384/384 |
| Q8 / g64 (Hölder $L_1$) | 556.2 MB | 7.941 ms | 0 / 896 (0.0%) | 384/384 |
| **Q6 / g64 (Cauchy–Schwarz $L_2$, default)** | **429.1 MB** | **7.831 ms** | **0 / 1,920 (0.0%)** | **384/384** |
| Q6 / g128 ($L_2$) | 405.3 MB | 7.847 ms | 15 / 896 (1.7%) | 384/384 |
| Q5 / g32 ($L_2$) | 413.2 MB | 8.009 ms | 124 / 896 (13.8%) | 384/384 |
| Q5 / g64 ($L_2$) | 365.5 MB | 8.177 ms | 232 / 896 (25.9%) | 384/384 |
| Q4 / g32 ($L_2$) | 349.6 MB | 8.967 ms | 570 / 640 (89.1%) | 384/384 |
| Q4 / g64 ($L_2$) | 302.0 MB | 8.997 ms | 600 / 640 (93.8%) | 384/384 |

`Q6/g64 L2` removes **127.1 MB** of resident memory and per-token traffic in one shot, with **0 fallbacks** across 1,920 full-model greedy calls, saving another **0.11–0.13 ms/tok** over the whole window. Non-greedy sampling requests (`T > 0`, `top_k`, `top_p`) bypass the screen unconditionally and emit full BF16 logits, so sampling precision is untouched.

<div class="callout">
<strong>Two "obvious" changes the experiments rejected</strong>
The worst habit in systems optimization is showing only the wins and hiding the losses. In this pass we tried vectorizing the GDN decode core with <code>float4</code>, and the changed FMA accumulation order broke 384/384 bit-identity by 1 ULP while the speed only differed by 0.006 ms — rolled back on the spot; we also tried spreading the MoE <code>down_shared_combine</code> shared experts across more simdgroups (<code>SH_SG=2/4</code>), and the extra threadgroup shared memory actually lowered occupancy, costing +0.04 ms — rolled back too. Only changes that pass an independent bit-check and 5 sets of AB/BA paired measurements make it into the release branch.
</div>

---

## Case 4: A line with $R^2 = 0.99999$ runs into a 2.56 ms launch wall

After pushing the lossless default line to **7.844 ms (127.5 tok/s)** (stacking the default-on MXFP8 MoE routing+gather fusion that removes 40 launches, and compiling the single-token PLE), we moved both optional 4-bit routed-expert presets onto the same kernel stack (with a newly written `TN=8` merged-access 4-bit Hyper-Connection GEMV and MXFP4 routing fusion):

- **`q4_moe_q8_dense` (high-fidelity speed tier, off by default)**: MXFP4 routed experts + Q8/g64 dense projections + BF16 Hyper-Connection, 1K runs at **6.087 ms (164.3 tok/s)**, KL divergence only **0.075**, 6/6 real Chinese/English Q&A semantically passing;
- **`q4_ultra` (extreme single-concurrency tier, off by default)**: all 4-bit dense projections/HC/lm-head + MXFP4 routed experts, 1K runs at **4.665 ms (214.4 tok/s)**, **20 GB** less peak memory than the lossless tier (41.7 vs 61.4 GB), 6/6 real Chinese/English Q&A semantically passing.

Now a very counterintuitive question appears:

`q4_ultra` slashes per-token active traffic from **5.215 GB** by **60.2%** to **2.077 GB**. If single-concurrency decode were purely memory-bandwidth bound, latency should shrink by **$5.215 / 2.077 = 2.51\times$**, landing at **3.1 ms (320 tok/s)**. So why is it only **1.68×** faster in practice (**4.665 ms**)?

Plot the three fully independent production configurations on axes of "per-token active bytes $B$ vs measured latency $T$", and a striking mathematical fact leaps out — the three points **fall exactly on one straight line, within 0.01 ms ($R^2 = 0.99999$)**:

$$T(B) = 2.56\,\text{ms} + \frac{B}{987.1\,\text{GB/s}}$$

Plug the numbers in:
- **Default-Lossless** ($B = 5.215\,\text{GB}$): $2.56 + 5.215 / 0.9871 = \mathbf{7.84\,\text{ms}}$ (measured **7.844 ms**)
- **`q4_moe_q8_dense`** ($B = 3.493\,\text{GB}$): $2.56 + 3.493 / 0.9871 = \mathbf{6.10\,\text{ms}}$ (measured **6.087 ms**)
- **`q4_ultra`** ($B = 2.077\,\text{GB}$): $2.56 + 2.077 / 0.9871 = \mathbf{4.66\,\text{ms}}$ (measured **4.665 ms**)

<figure>
  <img src="/assets/blog-qwen4-linear-law-en.svg" alt="Linear Roofline law across three production configurations: 987 GB/s marginal bandwidth and a 2.56 ms fixed launch wall" width="1040" height="420">
  <figcaption>We ran a two-anchor hardware calibration on the same M5 Ultra and measured 838.2 GB/s single-stream read bandwidth, 949.0 GB/s read-write bandwidth, and a minimum per-Metal-kernel launch latency of t₀ = 3.61 µs. Our custom MSL GEMV draws on the dual-die memory channels and SLC reuse to pull out 987 GB/s of marginal bandwidth, while ~560 kernel launches form the immovable 2.56 ms floor.</figcaption>
</figure>

This two-parameter line is a verdict on the ceiling of single-concurrency microkernel tuning:

1. **Slope reciprocal = 987.1 GB/s**: our hand-written Metal 4 GEMV already runs past this machine's MLX single-stream read anchor (838.2 GB/s) and read-write anchor (949.0 GB/s), wringing the last drop of marginal bandwidth out of the M5 Ultra's dual-die LPDDR5X + 192 MB SLC.
2. **Intercept = 2.56 ms**: even if you could magically compress 35B of weights to **0 bytes**, as long as you still issue those ~560 independent Metal launches ($560 \times 3.61\,\mu\text{s} = 2.03\,\text{ms}$ of hard launch floor + $0.53\,\text{ms}$ of sync and long-tail overhead), single concurrency absolutely cannot cross 2.56 ms. On `q4_ultra` at 214 tok/s, **a full 55% of the time is already spent "launching kernels" rather than "reading weights"**.

That is why we stopped deliberately at 7.84 ms and 4.67 ms instead of pouring more time into single-concurrency small kernels — the remaining headroom is no longer inside `batch=1`.

---

## Three service walls we took down before shipping

Many inference optimizations stop at the point above and celebrate on social media, but the moment you wire the model into a real conversation or an agent, three more walls show up. We cleared them all before merging into APXInf:

<div class="callout">
<strong>1 · Long-context cold-start prefill wall (16K: 21.2 s → 5.26 s; 64K: 110.9 s → 22.6 s)</strong>
An early version took the generic gather path during prefill of the 10-layer sparse full attention (QSA), pushing 16K time-to-first-token to 21.17 seconds and 64K to 110.9 seconds. After switching to a dedicated fused Metal sparse-attention prefill kernel (aligning the BF16→FP32 MMA accumulation order strictly to keep 16K bit-identity), cold-start time-to-first-token fell to <strong>0.91 s (3.8×)</strong>, <strong>5.26 s (4.0×)</strong>, and <strong>22.57 s (4.9×)</strong> at 4K / 16K / 64K.
</div>

<div class="callout">
<strong>2 · 64K memory-paging wall (76.61 GB +0.44 MiB swap → 69.78 GB / +0.00 MiB swap)</strong>
On macOS with 96 GB of unified memory, even 1 MiB of extra swap collapses long-context latency. By pinning the 20.48 GB of per-layer embedding n-gram shards to a single host-side instance (never copying them on the GPU side), together with linear-step KV/indexer capacity allocation and periodic prefill flushes, the full 65,536-token run keeps physical memory peak at <strong>69.78 GB</strong> with <strong>+0.00 MiB swap</strong>, and 64K decode still holds steady at 9.47 ms/tok.
</div>

<div class="callout">
<strong>3 · Multi-turn prefix-cache wall for a hybrid architecture (44×–665× warm TTFT, 2,880/2,880 exact)</strong>
A pure Transformer only needs to store KV for prefix caching; a hybrid architecture like Qwen4 that stores only KV will produce gibberish in multi-turn dialogue. You must <strong>atomically snapshot four classes of mutable state and roll back exactly at any longest common prefix (LCP)</strong>: the 30-layer GDN's FP32 recurrent matrices and conv1d buffers, the PLE history and convolution state, and the 10-layer QSA's KV and pooled index tables. Across 1K / 4K / 16K × 9 geometric splits × 5 alternating rounds, <strong>2,880/2,880</strong> warm generations are token-exact, and warm time-to-first-token drops straight to <strong>8.1–9.0 ms</strong>.
</div>

---

## Full scorecard and boundaries

On an idle Apple M5 Ultra (`applegpu_g17d`, 80 GPU cores, 96 GB, macOS, MLX 0.32.4, all measured at 0 swap and 0 thermal pressure), the unified release build posts these end-to-end numbers:

| Config tier | 1K TPOT (tok/s) | 4K TPOT (tok/s) | 16K TPOT (tok/s) | 1K / 16K peak memory | Correctness / quality |
|---|---:|---:|---:|---:|---|
| APXInf native reference | 17.77 ms (56.3) | 18.69 ms (53.5) | 19.20 ms (52.1) | — | reference baseline |
| oMLX 0.8.2 | 13.54 ms (73.8) | — | — | — | native block-FP8 |
| **APXInf Default-Lossless** | **7.84 ms (127.5)** | **8.36 ms (119.6)** | **8.40 ms (119.0)** | 61.4 / 68.6 GB | **384/384 bit-identical, 0 fallbacks** |
| `q4_moe_q8_dense` (optional) | **6.09 ms (164.3)** | **6.49 ms (154.0)** | **6.82 ms (146.7)** | 43.1 / 50.1 GB | KL 0.075, 6/6 semantic pass |
| `q4_ultra` (optional) | **4.67 ms (214.4)** | **5.24 ms (191.0)** | **5.41 ms (184.7)** | 41.7 / 48.7 GB | KL 0.371, 6/6 semantic pass |

### Pick a command by your Mac's memory (48 GB / 64 GB / 96 GB+)

For a first installation, start with [Run Qwen4 on one Mac](/2026/12/13/qwen4-35b-a3b-apxinf-en/). The examples here assume a prepared runtime directory. The new guide includes the exact source revision, MLX setup, checkpoint preparation and a local HTTP client.

Qwen4-35B-A3B-FP8 ships a **20.48 GB** host-side Per-Layer Embedding (PLE) table, so even with all active weights quantized to 4-bit the floor for peak memory is around **41.7 GB** (a 32–36 GB Mac will start paging). For each unified-memory configuration, just copy the matching command:

| Your Mac's unified memory | Recommended tier | Measured peak memory (1K / 4K / 16K) | Use case |
|---|---|---:|---|
| **48 GB** (e.g. M5 / M4 Pro 48 GB) | `QWEN4_DENSE_QUANT=q4_ultra` | **41.7 / 43.6 / 48.7 GB** | short/medium context (≤ 4K recommended, close heavy background apps) |
| **64 GB** (e.g. M4 Max 64 GB) | `QWEN4_DENSE_QUANT=q4_moe_q8_dense` | **43.1 / 45.1 / 50.1 GB** | the 164 tok/s high-fidelity main tier (or switch to `q4_ultra` for 214 tok/s up to 64K) |
| **96 GB+** (e.g. M5 Ultra 96 GB / M4 Max 128 GB) | **lossless default** (no env var) | **61.4 / 63.5 / 68.6 GB** (69.8 GB at 64K) | 127.5 tok/s, 384/384 bit-identical all the way to 64K with zero paging |

```sh
# 48 GB Mac (short/medium context ≤ 4K, 214.4 tok/s @ M5 Ultra):
QWEN4_DENSE_QUANT=q4_ultra ./target/release/apxinf generate \
  --model /path/to/Qwen4-35B-A3B-FP8 --model-name metal_qwen4 --device metal --greedy \
  --max-tokens 256 --prompt 'Explain the Roofline memory bandwidth wall in one sentence.'

# 64 GB Mac (high-fidelity 164.3 tok/s, KL only 0.075):
QWEN4_DENSE_QUANT=q4_moe_q8_dense ./target/release/apxinf generate \
  --model /path/to/Qwen4-35B-A3B-FP8 --model-name metal_qwen4 --device metal --greedy \
  --max-tokens 256 --prompt 'Explain the Roofline memory bandwidth wall in one sentence.'

# 96 GB+ Mac (lossless out of the box, 127.5 tok/s, 384/384 bit-identical, zero paging at 64K):
./target/release/apxinf generate \
  --model /path/to/Qwen4-35B-A3B-FP8 --model-name metal_qwen4 --device metal --greedy \
  --max-tokens 256 --prompt 'Explain the Roofline memory bandwidth wall in one sentence.'
```

*(If your machine has **36–48 GB** of unified memory and you want the lossless BF16 default plus 128K–320K long context, see the companion piece [Inkling-2-Mini: Breaking the M5 Ultra Single-Token Bandwidth Wall Inside 19.6 GB](/2026/12/12/inkling2-26b-breaking-dram-roofline-en/).)*

Finally, the boundaries, stated plainly:

- **The 214.4 tok/s figure is the optional 4-bit preset (off by default), not a result of the lossless default line.** What ships out of the box is `Default-Lossless` at 127.5 tok/s and 384/384 bit-identity; to switch to 4-bit you must explicitly pass `QWEN4_DENSE_QUANT=q4_moe_q8_dense` or `q4_ultra`.
- **All speedups and calibrations are answerable only to measurements on the Apple M5 Ultra.** Other Apple Silicon chips share the same Metal implementation, but their bandwidth anchors and `t0` differ and must be re-calibrated individually; you cannot scale them linearly by core count.
- **Single concurrency has already hit the wall; the next jump is concurrency.** Under the line $T(B) = 2.56 + B/987$, the only mechanism still hiding 3–5× of total throughput is **Ragged Continuous Batching ($B=4\text{--}8$)** — letting concurrent requests jointly amortize that 5.22 GB of weights and the 2.56 ms launch wall. That is the story of the next note.

**Code and technical reports**: all the Metal 4 kernels and the Rust engine code are synced to [ApxInf](https://github.com/infinigence/ApxInf); fuller hardware calibration, formula derivations, and production validation tables are in [EvoInf-Labs Tech Reports](https://github.com/EvoInf-Labs/tech-reports).
