---
layout: post
title: "Inkling-2-Mini：如何在 19.6 GB 内存里打破 M5 Ultra 的单 token 带宽物理上限"
date: 2026-12-12 09:00:00 +0800
author: Haiyan Qin
tags: [EngineTailor, ApxInf, Metal 4, MLX, Apple Silicon, Roofline, MoE, Speculative Decoding, Inkling-2]
experiment: inkling
reading_time: 13
excerpt: "把一个 26.4B 的循环 MoE 压进 19.6 GB，跑到 195.8 tok/s 的逐比特无损 BF16 解码（4/4 比特一致），比 M=1 单 token 的 169.1 tok/s 带宽物理墙还高 15.8%。三场实测破案：把 8 行验证摊薄进一次权重读取的 slot_m4 去重、把 Qwen4 的 Q6 词表筛选器搬过来先变慢再靠外提 xstats 挽回，以及多轮缓存第 101 个字符处的 ShortConv 分叉和 320K 显存悬崖。"
cover_image: /assets/blog-inkling2-m5ultra-cover.svg
lang: zh
math: true
translation: /2026/12/12/inkling2-26b-breaking-dram-roofline-en/
---

26.4B 参数、循环复用的 MoE 结构，全部塞进一台空闲 Apple M5 Ultra 的 19.6 GB 峰值 RSS 里（Metal 4、APXInf 引擎）。一台 48 GB 的 Mac 就能整机跑起来，还给系统留一半内存。

单并发解码能跑多快？**195.8 tok/s，逐比特无损的 BF16，4/4 比特一致**。这个数字比 M=1 单 token 的显存带宽物理墙 169.1 tok/s 还高出 **+15.8%**。按常理，单 token 解码不可能越过那道墙；它越过了。

<div class="metric-strip">
  <div><strong>195.8</strong><span>tok/s lossless BF16 · 4/4 bit-exact</span></div>
  <div><strong>+15.8%</strong><span>past the 169.1 tok/s M=1 wall</span></div>
  <div><strong>19.6 GB</strong><span>peak RSS · fits a 48 GB Mac</span></div>
  <div><strong>608 MB</strong><span>saved by the shared Q6 screen</span></div>
</div>

这篇笔记不写成"表 1 到表 8"的实验报告。把一个 26.4B 循环 MoE 推到逐比特无损 195.8 tok/s 的过程中，真正值钱的是**三次测量把直觉掀翻的瞬间**——每一次 profiler 都先指向一个方向，做完对照实验才发现答案在另一边。

---

## 第一案：单 token 解码撞上的 169.1 tok/s 物理墙

单并发（M=1）时，每吐一个 token，48 次循环访问必须从 DRAM 搬 5.18 GB：稠密 BF16 权重 2.78 GB、MoE 专家 1.84 GB、Q6 词表筛选器 0.39 GB，再加 40 层滑动窗口注意力的 KV 0.17 GB。

```text
总流量   = 2.78 + 1.84 + 0.39 + 0.17 = 5.18 GB / token
OI(M=1)  = 9.82 GFLOPs / 5.18 GB      = 1.90 FLOPs/Byte
100% STREAM 上限 = 5.18 GB / 876 GB/s = 5.91 ms  →  169.1 tok/s
实测 MTP-OFF                             = 84.5 tok/s
```

5.91 ms 就是硬上限。哪怕 GPU 一点开销都没有、吃满 876 GB/s 的 100% 带宽，单 token 解码也永远跨不过 169.1 tok/s 这道物理墙。这台机器上实测的 MTP-off 只有 84.5 tok/s。

出路是把 8 行验证摊薄进一次权重读取：L=8 的投机验证配 `slot_m4` 去重，一次验证 pass 覆盖 8 行，固定权重只读一遍，重复的专家按 19.3% 的比例去重。朴素做法是 8×8 = 64 个专家、每周期 18.05 GB；`slot_m4` 给出 U(8) = 51.6 个唯一专家，每周期 15.21 GB，比朴素做法少 2.84 GB。实测读取带宽落在 808–839 GB/s，也就是 STREAM 峰值的 92–96%。算术强度随之变成 8 × 9.82 / 15.21 = 5.14 FLOPs/Byte，是 M=1 的 2.7 倍。每个周期接受 3.0–5.3 个 token，周期中位 15.9–19.9 ms，最终实测无损吞吐 195.8 tok/s。

<figure>
  <img src="/assets/blog-inkling2-roofline-transcend.svg" alt="M=1 单 token 解码的 169.1 tok/s 带宽墙，与 L=8 投机验证配 slot_m4 去重后的算术强度对比" width="1120" height="460">
  <figcaption>左边是 M=1 的物理墙：5.18 GB/token、OI = 1.90 FLOPs/Byte、硬上限 169.1 tok/s。右边是 L=8 验证把固定权重只读一遍、重复专家去重 19.3% 之后：U(8) = 51.6 个唯一专家、15.21 GB/cycle、808–839 GB/s，算术强度抬到 5.14 FLOPs/Byte。</figcaption>
</figure>

加上 `#pragma clang fp contract(off)` 把累加顺序锁死，4/4 道 OpenCode 长代码题在 FNV-1a 哈希下逐比特一致。

---

## 第二案：把 Qwen4 的 Q6 筛选器搬过来，为什么先变慢了

Inkling-2 的词表筛选器一开始用的是 Q8/g64。L=8 时延迟 1.28 ms、占用 492 MB：其中 VerifyHeadScreen 独占 492 MB，draft 的 LM-head 又存了一份 492 MB 的副本，两者合计 984 MB；7 步 draft 要 2.50 ms。更短的 L 更快，L=3 是 0.69 ms，L=6 是 1.04 ms。

把 qwen4 那条线的 Q6 筛选器原样搬过来，反而慢了：L=8 时 1.63 ms，**+27% 的回退**。奇怪的是读流量确实少了 100 MB，从 492 MB 掉到 392 MB。流量少了，为什么更慢？

问题出在 R。qwen4 是 R=1，Inkling-2 是 R=8。那条 201K 行的内循环对每一行都要重算 abs、平方和 3 次 `simd_shuffle`，再开一次 sqrt；R=1 只算一遍，R=8 要对 8 行重复算一遍——每行 216 次 shuffle、72 次 sqrt，这条路直接变成算力瓶颈。**R=1 的带宽受限，不等于 R=8 的带宽受限。**

管用的是把 1.1 KB 的 xstats 外提，并让验证器和 draft 零拷贝共享同一份筛选权重：

- 先用一个小核算出 xgsum、xgl2、xl1，于是那条 201K 行的循环里 0 次 shuffle、0 次 sqrt；
- 验证器和 draft 共享同一份 Q6 权重，省下 608 MB；
- draft 把 QKV 和 MLP 融合起来，2.28 ms、少 66 个 kernel。

结果是 L=8 时 1.16 ms，比原版 Q8 筛选器快 9.4%，少 608 MB 内存，0 次回退；L=3 是 0.65 ms，L=6 是 0.93 ms，4/4 比特一致。

<figure>
  <img src="/assets/blog-inkling2-q6-hoist.svg" alt="Q6 词表筛选器三阶段：原版 Q8、直接搬运 Qwen4 Q6 变慢 27%、外提 xstats 并零拷贝共享后胜出" width="1120" height="430">
  <figcaption>同一份 Q6 筛选器，三种形态。直接搬运在 R=8 下变成算力瓶颈，外提 1.1 KB 的 xstats 让 201K 行内循环只剩 0 次 shuffle、0 次 sqrt，验证器与 draft 共享权重再省 608 MB。</figcaption>
</figure>

---

## 第三案：上线前的两堵服务墙

推理本身跑通只是一半。把模型接进真实的多轮对话和长上下文 Agent，会撞上另外两堵墙。

<div class="callout">
<strong>A · 多轮缓存：答案为什么会在第 101 个字符处分叉</strong>
缓存逻辑把 KV 裁掉了，却忘了 192 个 ShortConv（K=4）卷积缓冲。第一轮的 decode 被丢弃之后，那 192 个 Conv1D 缓冲仍停在 {P+D-3..P+D-1}，把已经丢弃的旧回答卷进了第二轮，贪心解码于是从冷启动答案的第 101 个字符处静默偏离。修法是对 KV、SWA 和 48×4 的 ShortConv 一起做一次原子快照——一共只有 3.83 MB——再在任意不晚于最长公共前缀的捕获点精确恢复。暖首字在 26K 处从 2.43 s 掉到 0.28 s，8.79×；242K 处掉到 211 ms，1395×。多轮 Agentic 编程端到端从 117.6 s 降到 51.9 s，2.27×，零漂移。
</div>

<div class="callout">
<strong>B · 320K 显存悬崖：从 87 GB 换页崩盘到 31.9 GB 装进 48 GB Mac</strong>
第一版是 48 次访问的全量 KV，192 KiB/token，在 317K 处要 87.0 GB 加 4.4 GB 换页，直接崩到 1.0 tok/s、547 s 首字延迟。换成 40 层滑动窗口的 ring-KV 加 8 层全局 BF16（32 KiB/token）之后，320K 处只占 35.7 GB、0 换页、126.6 tok/s。再加一个可选开关，把全局 KV 用对称 Q8（16 KiB/token）：320K 处 31.9 GB，100% 逐 token 一致。于是一台 48 GB 的 Mac 开箱就能无损跑到 240K，加一行 `APXINF_INKLING2_KV_QUANT=q8` 就能不换页跑到 320K。
</div>

<figure>
  <img src="/assets/blog-inkling2-shortconv-cliff.svg" alt="两堵服务墙：第 101 个字符处的 ShortConv 多轮缓存分叉，以及 320K 处 87 GB 换页到 31.9 GB 的显存悬崖" width="1120" height="460">
  <figcaption>A：只裁 KV、忘了 192 个 ShortConv 缓冲，会把丢弃的回答卷进下一轮，贪心解码在第 101 个字符处静默偏离。B：48 次访问的全量 KV 在 317K 处要 87.0 GB 加 4.4 GB 换页；40-SWA ring-KV 加 Q8 全局 KV 把 320K 压到 31.9 GB、零换页。</figcaption>
</figure>

---

## 完整成绩单与边界

在空闲 Apple M5 Ultra（Metal 4、APXInf 引擎）上实测：

| 配置 | tok/s | 峰值内存 | 正确性 | 说明 |
|---|---:|---:|---|---|
| oMLX 0.8.2（对照，4K–16K） | 68.9 | — | — | 同机同权重 |
| APXInf MTP-off（M=1） | 84.5 | — | 无损 | 关闭投机解码时的实测值 |
| **APXInf Lossless BF16（默认）** | **195.8** | **19.6 GB** | **4/4 比特一致** | slot_m4 去重，+15.8% 越墙 |
| Dense Q8（可选） | 204.3 | — | — | 单 token |
| Batch B=4–8（可选） | 276 | — | — | ragged 连续批 |
| 320K ring-KV + Q8（可选） | 126.6 | 31.9 GB | 100% 逐 token 一致 | `APXINF_INKLING2_KV_QUANT=q8` |

### 按上下文长度选配置

一台 **48 GB** 的 Mac 开箱就能无损跑到 **240K** 上下文；要到 **320K**，只加一行 `APXINF_INKLING2_KV_QUANT=q8`：

```sh
APXINF_INKLING2_KV_QUANT=q8 ./target/release/apxinf generate \
  --model /path/to/Inkling-2-Mini --model-name metal_inkling2 --device metal --greedy \
  --max-tokens 256 --prompt '用一句话解释 Roofline 内存带宽墙。'
```

边界说清楚：

- **195.8 tok/s 是默认无损线的成绩，4/4 比特一致**；204.3 tok/s 的 Dense Q8 和 276 tok/s 的 B=4–8 都是可选档位，不是默认。
- **19.6 GB 是不含 320K 长上下文配置的峰值 RSS**；封面标的 31.9 GB 是 320K ring-KV 加 Q8 的配置。
- **所有数字只对空闲 Apple M5 Ultra 实测负责**；换芯片要各自重新校准带宽锚点和那道物理墙，不能按核心数直接换算。
- **越墙靠的是投机验证去重，不是把权重压小**：这条默认无损线没有牺牲一个比特，4/4 逐比特一致。

同一台机器上还有一条线，讲的是把一个 35B 混合 MoE 压到 214 tok/s：姊妹篇 [Qwen4-35B 四场系统破案](/2026/12/12/qwen4-35b-apple-m5-ultra/)。

**代码与技术报告**：所有 Metal 4 内核与 Rust 引擎代码都在 [ApxInf](https://github.com/infinigence/ApxInf)；更完整的硬件校准与验证表格见 [EvoInf-Labs Tech Reports](https://github.com/EvoInf-Labs/tech-reports)。
