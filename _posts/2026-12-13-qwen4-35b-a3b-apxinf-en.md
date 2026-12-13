---
layout: post
title: "Qwen4 at 214.4 tokens/s on one Mac"
date: 2026-12-13 10:00:00 +0800
author: Haiyan Qin
tags: [EngineTailor, Qwen4, ApxInf, MLX, Apple Silicon]
experiment: qwen
reading_time: 10
excerpt: "How much can it write in one second? How long does a 16K document take? Try three ApxInf configurations on an M5 Ultra, then run Qwen4-35B-A3B locally. The headline speed uses the optional 4-bit preset and a 1K prompt."
cover_image: /assets/blog-qwen4-apxinf-deploy.svg
lang: en
translation: /2026/12/13/qwen4-35b-a3b-apxinf/
qwen4_demo: true
example_prompt: "Return JSON only. Convert 20 degrees Celsius to Fahrenheit using the key fahrenheit."
---

Pause the replay at one second. The default run has written **122 tokens**, Balanced has written **160**, and Ultra has reached the end of its **180-token excerpt**. Scroll through the answers. They use different words, examples and sentence lengths. These are three recorded responses from [the earlier investigation](/2026/12/12/qwen4-35b-apple-m5-ultra-en/), not a single paragraph played at three speeds. The Chinese edition uses a different prompt and its own recordings.

Now try **A 16K document**. Imagine asking for a 128-token risk summary of a design review. The estimated wait drops from **9.49 to 8.02 seconds**. Ask for 2,048 tokens of detailed feedback instead, and the estimated saving grows to **7.21 seconds**. The same machine feels different depending on how much of the job is reading and how much is writing.

## Three numbers that changed how I use the model {#highlights}

| What matters to me | M5 Ultra result | What changed |
|---|---|---|
| When does the answer start? | **21.17 → 8.42 s** | Cold 16K prompt, default mode, before and after fusing sparse attention during prefill |
| How much memory can I free? | **19.70 GB less** | 1K prompt, 61.36 GB in default mode versus 41.66 GB in Ultra |
| Did the default path change the answer? | **384 / 384** | Every greedy token ID matched the frozen reference across three 128-token continuations |

The first row compares two implementations at the same precision. The second changes precision. The third checks **only the default path**. None of the tests establishes that 214.4 tokens/s comes with identical output.

**To run it yourself**, [pick a mode](#memory), [build ApxInf](#build), [download the weights](#weights) and [prepare a runtime directory](#runtime). Then try the [command line](#generate) or [local HTTP server](#serve). The [architecture diagram](#architecture) explains why even a 4-bit configuration needs more than 40 GB.

> This guide covers text inference on Apple silicon with `Qwen/Qwen4-35B-A3B-FP8`. The performance data comes from the 96 GB M5 Ultra experiments in [ApxInf PR #283](https://github.com/infinigence/ApxInf/pull/283). On a separate 16 GB M2, I checked compilation, tokenization, configuration parsing and the server's missing-weight error path. I did not run the full model on that M2.

## Pick a mode for your Mac {#memory}

The [benchmark](https://github.com/infinigence/ApxInf/pull/283) used one request at a time on an 80-core M5 Ultra GPU with 96 GB of unified memory and MLX 0.32.4. The measurements refer to `9f60de8c`. The build instructions pin the PR snapshot `80f1ad39`. Treat these figures as a record of the original runs, not a speed guarantee for another build or another Mac.

{% include qwen4-table.html %}

Decode rates are in tokens per second. The 1K, 4K and 16K labels describe the input, not the length of the answer. Time to first token (TTFT) assumes the model is loaded. The peak figures already include the large embedding table. Do not add another 20.48 GB.

- **96 GB or more:** Start with Default. Save its answers as a reference. The 384 matching tokens cover the tested prompts and greedy settings, not every possible request.
- **64 GB:** Try Balanced (`q4_moe_q8_dense`) on a short prompt. It uses 4-bit routed experts and 8-bit dense projections. Reported KL divergence was 0.0754, compared with 0.3708 for Ultra. KL measures a change in the output distribution, not an error rate.
- **48 GB:** Treat Ultra (`q4_ultra`) as a short-context experiment. It peaked at 41.66 GB at 1K and 48.69 GB at 16K. Leave room for macOS and watch memory pressure and swap.
- **32 GB or less:** You can build the binary and inspect the model configuration. I would skip the full download for this runtime. Even the lightest recorded configuration exceeded that capacity.

The default path also uses a low-bit shortcut. For greedy decoding, a Q6 estimate and an error bound can eliminate vocabulary rows that cannot win. The engine recomputes the contenders exactly and falls back when it cannot prove the result. That is different from changing the model weights with Ultra. Random sampling needs a full distribution, so the default path uses the BF16 output head instead.

## 1. Build ApxInf with Metal and HTTP support {#build}

Use an arm64 macOS terminal with Git, the Xcode command line tools, [Rust stable and Cargo](https://www.rust-lang.org/tools/install), Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/). Run `xcode-select --install` if you need the compiler tools. Keep one terminal open through the server launch, then use a second terminal for client calls.

```bash
{{ site.data.qwen4_commands.check }}
```

Look for `arm64`. The index lists about 60.16 GB of tensor data in 33 shards. Allow at least 80 GB of free disk space for the download, build and temporary files. **Selecting a 4-bit mode at load time does not shrink the FP8 download.**

Download the exact PR snapshot. This does not depend on the current state of `main` or change an existing checkout.

```bash
{{ site.data.qwen4_commands.download_source }}
```

The Python wheels supply the C++ SDK. The Rust binary runs inference. This revision's [build script](https://github.com/qhy991/apxinf-metal/blob/80f1ad39fc163baf057cb2e28df8c4a7b516dd38/crates/apxinf-mlx/build.rs#L25-L49) requires **MLX 0.32.4**. Keep the headers, shared library and Metal library together.

```bash
{{ site.data.qwen4_commands.build }}
```

Check that both help pages open before downloading weights. If `serve` is missing, check the `server` feature. In a new shell, restore the path variables, activate the same environment and set `MLX_ROOT`, `DYLD_LIBRARY_PATH` and `BIN` again. There is no need to rebuild.

## 2. Download and inspect the checkpoint {#weights}

```bash
{{ site.data.qwen4_commands.download_model }}
```

Append `--dry-run` to preview the 41-file download. To inspect the architecture without downloading weights, omit the entire `--include '*.safetensors'` option. Run the full command again with the same directory and revision to resume a download.

```bash
{{ site.data.qwen4_commands.inspect }}
```

Expect `qwen4_moe`, 40 layers, 30 `linear_attention` entries, 10 `full_attention` entries and `8 / 256` experts. A complete download should show `33 / 33`. Counting entries in the index alone cannot tell you which files arrived.

## 3. Prepare a separate runtime directory {#runtime}

The first time I pointed this build at the original directory, tokenization succeeded. The loader then stopped here:

```text
unsupported model_type "qwen4_moe"; this family serves qwen4_exp
```

Three names appear in this setup. They do three different jobs.

| Name | Reader | Value used here |
|---|---|---|
| `--model-name` | ApxInf registry | `metal_qwen4` |
| Top-level `model_type` in `config.json` | The pinned model loader | Original: `qwen4_moe`. Runtime copy: `qwen4_exp` |
| `--served-model-name` | HTTP client | `qwen4-local`, a local alias |

Selecting a loader with `--model-name` does not rewrite the JSON it reads. There is also a tokenizer difference. The [official compatibility files](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/7e689cc8aa1658cac9c3186dacd502852f312385/tokenizer-compat) live in a subdirectory. The [CLI](https://github.com/qhy991/apxinf-metal/blob/80f1ad39fc163baf057cb2e28df8c4a7b516dd38/src/main.rs#L1226-L1237) looks there if necessary. The [server](https://github.com/qhy991/apxinf-metal/blob/80f1ad39fc163baf057cb2e28df8c4a7b516dd38/crates/apxinf-serving/src/engine.rs#L99-L116) opens `tokenizer.json` in the model root and requires a chat template.

The [preparation script](/assets/prepare_qwen4.py) checks the model configuration, shard list and combined file size. It changes just the top-level model type in a **copy** of the configuration and symlinks the shards, tokenizer and template. The original directory stays intact. File counts and sizes are not cryptographic checksums.

```bash
{{ site.data.qwen4_commands.prepare }}
```

Press `q` to exit `less`. Look for `Ready: ... | 33 shards | qwen4_exp | tokenizer-compat`. Let the script create `$MODEL` and keep `$RAW` in place. Use a fresh runtime directory if the source changes. This name mapping is specific to the pinned build, not a general fix for Qwen checkpoints.

## 4. Ask one question from the terminal {#generate}

Choose **one** setting. Both the CLI and the server inherit it from your shell.

| Mode | Shell command |
|---|---|
| Default, for reference answers | `unset QWEN4_DENSE_QUANT` |
| Balanced | `export QWEN4_DENSE_QUANT=q4_moe_q8_dense` |
| Ultra | `export QWEN4_DENSE_QUANT=q4_ultra` |

```bash
{{ site.data.qwen4_commands.generate | replace: 'PROMPT_TEXT', page.example_prompt }}
```

This prompt tests instruction following, arithmetic and JSON formatting. The target is `{"fahrenheit":68}`. That is an acceptance criterion, not a recorded response. Disabling thinking for this short test leaves the 96-token budget for the answer. For longer tasks, increase the budget and try `low` or `high`.

Check the model path, the `Metal 0` device line and the generated answer. Each `generate` invocation starts a new process. Total shell time includes loading, so dividing the output length by that time will not give you steady-state decode speed.

## 5. Call it from a local application {#serve}

Start the server in the same terminal. Bind to loopback to keep the unauthenticated endpoint off your local network.

```bash
{{ site.data.qwen4_commands.serve }}
```

In a second terminal, check health and discover the model alias:

```bash
{{ site.data.qwen4_commands.health }}
```

Wait for **HTTP 200** from `/health` and `qwen4-local` in the model list. A listening socket is not enough. When I started the server without weights, `/health` returned 503 with `status: failed` and the name of the missing first shard. Waiting longer would not fix that error.

```bash
{{ site.data.qwen4_commands.chat | replace: 'PROMPT_TEXT', page.example_prompt }}
```

The answer lives in `choices[0].message.content`. Here is the same check in standard-library Python:

```python
{{ site.data.qwen4_commands.client | replace: 'PROMPT_TEXT', page.example_prompt }}
```

For a second turn, send the previous user and assistant messages along with the new question. For streaming, add `-N` to curl and `"stream": true` to the request body. The result is an event stream, not a single JSON document. Stop the server with `Ctrl+C` before changing modes so two copies of the model do not compete for memory.

## What does a faster answer feel like? {#measure}

Once the engine is loaded, estimate the wait for a 16K prompt and a 128-token response like this:

```text
Completion time ≈ first-token delay + (output tokens − 1) × time per token

Default    8.419 + 127 × 0.008401 ≈ 9.49 s
Ultra      7.329 + 127 × 0.005413 ≈ 8.02 s
```

The first token is already in TTFT. Of the estimated **1.47 seconds** saved, **1.09 seconds** come before you see the first token. Faster decoding accounts for the remaining **0.38 seconds**. These estimates exclude network and queueing time. They are not new benchmark runs.

To compare the presets on your machine:

1. Start with a short prompt. Fix the template and greedy settings. Save the entire answer, finish reason and actual output length. Reject unusable answers before comparing speed.
2. Increase the input from 1K to 4K to 16K. The sample server accepts only 4,096 input tokens. For 16K, restart it with `--max-input-tokens 20000` to leave room for the template. Stay within the runtime's [65,536-token limit](https://github.com/qhy991/apxinf-metal/blob/80f1ad39fc163baf057cb2e28df8c4a7b516dd38/crates/apxinf-model/src/metal_qwen4/config.rs#L10-L14), including the answer.
3. Warm up each mode, repeat at least five times and keep the median and range. Separate new prefixes from repeated ones. Check Activity Monitor and `sysctl vm.swapusage` before and after. Swap statistics cover the whole machine.

If you track only one number, track the time until your application has a **usable** answer. A quicker stream can still cost more time if it needs a retry.

## Why does a 4-bit model still need over 40 GB? {#architecture}

The [model card](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/7e689cc8aa1658cac9c3186dacd502852f312385/README.md) counts 35 billion backbone parameters, about 3 billion active per token, plus roughly 20 billion n-gram embedding parameters and 2 billion multi-token prediction parameters. The active count describes one step, not the memory the runtime must keep available. Shipping a module in the checkpoint does not imply it ran in this test.

![Ten groups of three Gated DeltaNet layers and one sparse attention layer, with MoE in each layer.](/assets/blog-qwen4-apxinf-deploy.svg)

Read each column from top to bottom. Three Gated DeltaNet (GDN) layers and one sparse QSA layer repeat ten times. Every layer also has a mixture-of-experts feed-forward network.

| Configuration | Value | Why it matters |
|---|---|---|
| Hidden size and vocabulary | 2,048 and 248,320 rows | The BF16 output weights alone occupy about 1.02 GB |
| GDN | 16 key heads and 32 value heads, width 128 | Retains recurrent state and a short convolution history |
| QSA | 16 query heads, 2 KV heads, width 256 | Tracks historical keys, values and a sparse index |
| Experts | 8 of 256 routed experts plus a shared expert | The next token may need a different set of weights |
| Hyper-connections | 4 residual streams, rank 256 | Even small operations add up across repeated reads and writes |
| N-gram embedding | `ple_layer_ids = [2]` | Only layer 2 uses the table, but the whole table stays resident |

The [checkpoint configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/7e689cc8aa1658cac9c3186dacd502852f312385/config.json) and [ApxInf parser](https://github.com/qhy991/apxinf-metal/blob/80f1ad39fc163baf057cb2e28df8c4a7b516dd38/crates/apxinf-model/src/metal_qwen4/config.rs) are the references for this build. Check the nested `text_config` if another guide lists 48 layers.

While reading the prompt, GDN updates a compact state. QSA can retrieve relevant historical blocks. Its 2,048-position index budget and compression ratio of four give a budget of 512 blocks. That does not cap the request history at 2,048 tokens.

During generation, each layer routes the next token independently. Keeping only the last token's eight selected experts would leave the next token without its weights. Layer 2 also looks up pairs and triples of neighboring tokens. The [loader](https://github.com/qhy991/apxinf-metal/blob/80f1ad39fc163baf057cb2e28df8c4a7b516dd38/crates/apxinf-model/src/metal_qwen4/weights.rs#L969-L1008) keeps one host copy of this roughly 20.48 GB table. It shares physical memory with the GPU, even without a second device copy.

Reusing a conversation prefix means restoring more than the KV cache. GDN recurrence, convolutions, n-gram history and QSA indices must agree on the position. The HTTP layer also caches tokenized prompts. A faster second request alone cannot tell you which cache helped.

## Troubleshooting {#troubleshoot}

| Symptom | First check |
|---|---|
| Missing `MLX_ROOT`, a version assertion or a `libmlx.dylib` error | Activate the environment again. Use headers, library and `mlx.metallib` from the same 0.32.4 installation. |
| `unsupported model_type` | Check the top-level `qwen4_exp` in the runtime copy. Leave `text_config.model_type` alone. |
| CLI tokenizes but the server fails | Check the root links to `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja`. |
| `/health` returns 503 | Read the body. A loading worker may need time. A failed worker needs its startup error fixed. |
| Blank or truncated output | Check the template, reasoning settings and token budget. Start with plain text and no tools. |
| Unknown HTTP model | Use `qwen4-local` rather than the registry name or a directory path. |
| Sudden slowdown | Check swapping, other model processes and prompt length. Keep default and quantized measurements separate. |

Further reading: [Qwen's tokenizer protocol](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/7e689cc8aa1658cac9c3186dacd502852f312385/README-tokenizer.md), [ApxInf implementation and measurements](https://github.com/infinigence/ApxInf/pull/283), and [EngineTailor's Qwen4 experiment](https://enginetailor.github.io/?model=qwen#results). The last link compares two settings of a separate engine. Its gain cannot be multiplied into the ApxInf results.
