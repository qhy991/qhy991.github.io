---
layout: post
title: "把 35B 混合 MoE 压到 214 tok/s：一台 Mac 上的四场系统破案"
date: 2026-12-12 08:00:00 +0800
author: Haiyan Qin
tags: [EngineTailor, ApxInf, Metal 4, MLX, Apple Silicon, Roofline, MoE, Qwen4]
experiment: qwen
reading_time: 14
excerpt: "在 Apple M5 Ultra 上把 Qwen4-35B-A3B-FP8 从 56 tok/s 推到 127.5 tok/s（384/384 比特一致）和 214.4 tok/s（4-bit）。四场真实破案：假 CPU 瓶颈、隐形二次同步、柯西-施瓦茨无损词表筛选，以及把三条独立配置钉死在同一条直线上的 2.56 ms 启动墙。"
cover_image: /assets/blog-qwen4-m5ultra-cover.svg
lang: zh
translation: /2026/12/12/qwen4-35b-apple-m5-ultra-en/
math: true
---

35B 参数、40 层混合架构（30 层线性注意力 Gated-Delta-Net + 10 层块稀疏全注意力 QSA）、81 个四路 Hyper-Connection 残差节点、256 个路由专家每步激活 8 个，外加一张 24.8 万词表、单张 BF16 就占 1.02 GB 的 `lm_head`。

把这样一头结构怪兽搬到单机 Apple M5 Ultra（80 核 Metal 4 GPU、96 GB 统一内存）上，单并发（`batch=1`）最快能跑多快？

答案是：**不改一个比特输出**（1K / 4K / 16K 三个上下文窗口自由生成 384/384 逐 token 严格一致），**127.5 tok/s**（7.84 ms/tok，比原生参考实现快 2.27×，比 oMLX 0.8.2 快 1.73×）；切到可选的 4-bit 预设 `q4_ultra`，**214.4 tok/s**（4.67 ms/tok，比原生参考快 3.81×，比 oMLX 快 2.90×），峰值内存还省下 20 GB。

下面这个交互实验里，token 文本是这台 M5 Ultra 上的真实贪心输出，到达时刻按各自实测的 TPOT 重建（第 $i$ 个 token 落在首 token 时刻加上 $i \times \mathrm{TPOT}$）。点一下**「按真实时间 1× 开跑」**，看四条配置回答同一个问题时的相对节奏；也可以切到后两个标签页，拖滑块玩一把 Roofline 启动墙和词表位宽悬崖。

<figure class="interactive-demo-figure" style="margin: 2.2em 0;">
  <div style="border: 1.5px solid #0a0d0f; background: #0a0d0f; overflow: hidden;">
    <iframe src="/assets/html/qwen4-m5ultra-demo.html" title="Qwen4-35B Apple M5 Ultra 真实速度赛跑与 Roofline 交互实验" style="display: block; width: 100%; height: 640px; border: 0;" loading="lazy"></iframe>
  </div>
  <figcaption>四条轨迹的 token 文本都是空闲 Apple M5 Ultra（macOS，MLX 0.32.4，0 swap，热压力 0）上的真实贪心输出，到达时刻按各自实测的 TPOT 重建，所以同屏比的是每个 token 的节奏，不是逐 token 的真实到达时刻。oMLX 0.8.2 没有录制流，只按同硬件同权重实测的 13.54 ms/tok（73.8 tok/s）播放相同的无损输出，便于同屏直觉对照。</figcaption>
</figure>

<div class="metric-strip">
  <div><strong>127.5</strong><span>tok/s lossless (384/384)</span></div>
  <div><strong>214.4</strong><span>tok/s q4_ultra (3.81×)</span></div>
  <div><strong>987 GB/s</strong><span>marginal decode BW</span></div>
  <div><strong>2.56 ms</strong><span>fixed launch wall</span></div>
</div>

这篇笔记不想写成"表 1 到表 8"的实验报告。把复杂模型从 17.77 ms 压到 7.84 ms 和 4.67 ms 的过程中，真正值钱的是**四次直觉被打脸的瞬间**——每一次 profiler 都指着东边，做完对照实验才发现病根在西边。

---

## 第一案：消失的 4.1 ms —— 为什么删掉"最慢的 CPU 调用"，GPU 反而慢了 1 ms？

当无损解码已经压到 8.1 ms、4-bit 压到 5.0 ms 之后，我们在 Rust 侧对单步 `step()` 里的每一段都打了高精度计时。结果让人瞬间兴奋：

```text
Default-Lossless (total 8,099 µs):
  embed + ple + hc + gdn + qsa + moe  :   703 µs  (全部图构建加起来才 0.7 ms)
  18 × async_eval()                   : 4,073 µs  <-- 整整 4.1 ms！超过一半！
  eval_wait (结尾同步)                  : 3,238 µs
  scalar_read (读出 token ID)          :    51 µs
```

看到 `18 × async_eval() = 4.07 ms`，任何工程师的第一反应都会一样：每 3 层 flush 一次 `async_eval` 太勤了，CPU 提交 Metal Command Buffer 把一半时间全浪费在驱动开销上了！把这 18 次中途 flush 全删掉，整步只留结尾一次 `eval`，岂不是立省 2–3 ms？

我们照做了（`w0_e0_single`，0 次中途 `async_eval`），实测数字泼了一盆冷水：

- **Default-Lossless**：从 **8.08 ms → 8.80 ms**，反而慢了 **+0.72 ms**；
- **`q4_ultra`**：从 **4.96 ms → 6.00 ms**，直接暴慢 **+1.05 ms**！

为什么删掉一个"耗时 4.1 ms"的调用，端到端反而多出整整 1 ms？

真相藏在另一组对照里。把**完全相同的 18 次 `async_eval` 代码**跑在 `q4_ultra` 上——CPU 侧一模一样的 40 层循环、算子数量、18 次调用——`async_eval` 耗时却从 **4.07 ms 掉到 2.26 ms**！

CPU 代码一行没改，它凭什么随权重变轻就少花 1.8 ms？因为这 4.07 ms 根本不是 CPU 开销，而是 **MLX 有界在途队列（in-flight queue）的 GPU 反压（backpressure）**。

画成 CPU/GPU 时间轴，一眼就透了：

<figure>
  <img src="/assets/blog-qwen4-async-mirage.svg" alt="CPU 与 GPU 执行时间轴：解释 async_eval 反压机制以及结尾 51 微秒隐形二次同步的消除" width="1040" height="430">
  <figcaption>A：删掉中途 async_eval 后，CPU 闷头建完 40 层图要花 ~1.05 ms，期间 GPU 完全空转；B：保留每 3 层一次 async_eval 后，前几层立刻下发，GPU 零空泡满载跑完，CPU 在后半段因队列满而"反压等待"，在计时器上伪装成 4.1 ms CPU 耗时；C：同时消掉结尾 .to_i32_scalar() 的二次同步后，再省 0.08–0.10 ms。</figcaption>
</figure>

这个假象非常经典：**异步提交接口的墙钟耗时，经常等于"队列满之后等 GPU 腾位子"的时间**。如果你把它误读成 CPU 瓶颈而合并提交，只会把原本藏在 GPU 执行期后面的 ~1 ms 图构建与编码延迟重新暴露到关键路径上。

---

## 第二案：藏在 `.to_i32_scalar()` 里的第二次往返

看上面那张时间轴最右侧，还有一个极不起眼的小数字：

```text
scalar_read : 51.4 µs
```

51 微秒听着很小，但停下来想一秒：这台机器是**统一内存**，上一行 `eval_step_with_gdn_state()` 刚把 GPU 同步完了，下一个 token ID 就安静地躺在共享内存里。从内存读一个 4 字节整数需要 51,400 纳秒？L3 cache miss 才 20 纳秒，这里凭空多出了 **2,500 倍**的时间！

顺着调用链翻进 `crates/apxinf-mlx/src/array.rs`，罪魁祸首现形：

```rust
// 原版：每生成一个 token 结尾，都在主同步之后悄悄再发一轮 GPU 往返
pub fn to_i32_scalar(&self) -> Result<i32> {
    let casted = self.astype(Dtype::Int32)?;     // 1. 插入一个新的 Metal cast 节点
    let contig = casted.contiguous()?;           // 2. 插入 contiguous 节点
    mlx_eval(&contig)?;                          // 3. 重新建一张 Command Buffer 提交给 GPU
    mlx_synchronize(&stream)?;                   // 4. 再做一次完整的 CPU↔GPU 同步往返！
    Ok(read_i32(&contig))
}
```

每一个贪心解码步，结尾 `eval_step_with_gdn_state()` 先发一轮 `mx::eval + mx::synchronize`，紧接着 `.to_i32_scalar()` 自己又包了一层 `cast + contiguous + eval + synchronize`——白白多跑一次空载 Metal 往返！

修法干净利落：
1. 给 `Stream` 增加 `eval_nosync()`，直接把已就绪的 `u32`/`i32` 标量节点连同主计算图一起 `mx::eval`（MLX 内部会等待所需数组就绪，不再多插一次冗余同步）；
2. 新增 `to_i32_scalar_ready()` / `to_u32_scalar_ready()`，直接从已物化的统一内存指针读这 4 个字节。

改完之后，`scalar_read` 从 **51.4 µs 直接跌到 0.96 µs**，无损线和 4-bit 线每个 token 白捡 **0.08–0.10 ms**，且 100% 比特一致。

---

## 第三案：不改一个比特，怎么把 1.02 GB 的 `lm_head` 砍到 429 MB？

Qwen4 有一个让端侧推理很头疼的设计：**248,320 词表，而且词表头不与输入 embedding 共享权重**。单是最后一步的 `lm_head` 矩阵乘法（$248{,}320 \times 2048$，BF16）就要搬运 **1.017 GB** 权重——几乎占掉整个 35B 模型单步活跃流量的五分之一。

在默认无损线上，不能直接把它量化成 Q4 敷衍过去——默认线有一条铁律：**1K / 4K / 16K 自由生成 384/384 逐 token 比特一致**。1000 步里只要有 1 个 token 因量化误差翻车，自回归滚雪球下去后面全变了。

那能不能**只搬运量化权重，却在数学上证明 argmax 100% 等于全精度 BF16**？

可以，这就是我们在 APXInf 里实现的 **Certified LM-Head Screen（可认证量化筛选器）**。

思路分两步：
1. **粗筛**：对全部 248,320 行只读量化版权重 $\hat{w}_i$，算出近似内积 $\hat{y}_i = \hat{w}_i \cdot x$，同时为每一行算出一个**严格的数学误差上界** $\varepsilon_i \ge |y_i - \hat{y}_i|$。
2. **淘汰与精算**：找出当前最高的下界 $L^* = \max_j (\hat{y}_j - \varepsilon_j)$。任何满足 $\hat{y}_i + \varepsilon_i < L^*$ 的词表行，在数学上**绝对不可能**成为真正的 argmax，直接扔掉；只有极少数"幸存者"才去读真正的 BF16 行，按与参考实现完全一致的累加顺序做精确点积。如果幸存者超过上限（1,024 行），才安全回退（fallback）到全量 BF16。

早先版本用的是 Q8/g64 + 赫尔德（Hölder，$L_\infty \cdot L_1$）上界，显存和每步流量从 1,017 MB 降到 **556.2 MB**，0 次回退。但能不能再往 6-bit、5-bit 甚至 4-bit 压？

关键卡在不等式的松紧上。对每个大小为 $G=64$ 的量化分组，把误差向量记作 $e_{i,g} = w_{i,g} - \hat{w}_{i,g}$，激活子向量记作 $x_g$：

- **旧版 Hölder 上界**：$|e_{i,g} \cdot x_g| \le \|e_{i,g}\|_\infty \cdot \|x_g\|_1$，假设每个元素同时取到最大量化误差，非常保守；
- **新版 Cauchy–Schwarz ($L_2 \cdot L_2$) 上界**：

$$|\hat{y}_i - y_i| \le \sum_{g=1}^{2048/G} \|w_{i,g} - \hat{w}_{i,g}\|_2 \cdot \|x_g\|_2$$

因为分组 $G=64$ 既能把激活里的离群通道（outliers）隔离在极少数组内，又用 $L_2$ 范数把每组误差界收紧了约 **$\sqrt{3} \approx 1.73\times$**（只需在加载时为每行每组预存一个 FP16 的 $\|e_{i,g}\|_2$），我们把位宽和分组大小从 Q8 一直扫到了 Q4：

<figure>
  <img src="/assets/blog-qwen4-certified-lmhead.svg" alt="Certified Q6 g64 柯西-施瓦茨 L2 词表筛选机制与 Q8 到 Q4 位宽回退悬崖" width="1040" height="430">
  <figcaption>所有点都保证 384/384 比特一致（因为一旦幸存者超限就回退全量 BF16）。Q6/g64 L2 正好踩在悬崖边缘的唯一全局最优点：再少 1 bit 到 Q5，回退率立刻飙升到 13.8%–25.9%，端到端反而比 Q8 更慢。</figcaption>
</figure>

这组扫描结果像一道清晰的相变曲线：

| 筛选配置 | 词表常驻/搬运体积 | 端到端 1K TPOT | 回退次数（回退率） | 384 步比特一致 |
|---|---:|---:|---:|---:|
| BF16 全量（无筛选） | 1,017.1 MB | — | 0 (0%) | 384/384 |
| Q8 / g64 (Hölder $L_1$) | 556.2 MB | 7.941 ms | 0 / 896 (0.0%) | 384/384 |
| **Q6 / g64 (Cauchy–Schwarz $L_2$，默认)** | **429.1 MB** | **7.831 ms** | **0 / 1,920 (0.0%)** | **384/384** |
| Q6 / g128 ($L_2$) | 405.3 MB | 7.847 ms | 15 / 896 (1.7%) | 384/384 |
| Q5 / g32 ($L_2$) | 413.2 MB | 8.009 ms | 124 / 896 (13.8%) | 384/384 |
| Q5 / g64 ($L_2$) | 365.5 MB | 8.177 ms | 232 / 896 (25.9%) | 384/384 |
| Q4 / g32 ($L_2$) | 349.6 MB | 8.967 ms | 570 / 640 (89.1%) | 384/384 |
| Q4 / g64 ($L_2$) | 302.0 MB | 8.997 ms | 600 / 640 (93.8%) | 384/384 |

`Q6/g64 L2` 一次干掉 **127.1 MB** 常驻内存和每 token 流量，在 1,920 次全模型贪心调用里 **0 次回退**，全窗口再省 **0.11–0.13 ms/tok**。同时，非贪心采样请求（`T > 0`、`top_k`、`top_p`）会无条件绕过筛选器直出完整 BF16 logits，不牺牲采样精度。

<div class="callout">
<strong>顺带记两个被实验否决的"想当然"改动</strong>
做系统优化最怕只晒赢的、藏起输的。这一轮里我们试过把 GDN 解码核心改成 <code>float4</code> 向量化，结果因为 FMA 累加顺序变了 1 ULP 直接破坏 384/384 比特一致，且速度只差 0.006 ms——当场回滚；也试过把 MoE <code>down_shared_combine</code> 的共享专家拆给更多 simdgroup 并行（<code>SH_SG=2/4</code>），结果额外的 threadgroup 共享内存反而压低了 occupancy，慢了 +0.04 ms——同样回滚。只有过得了独立比特校验与 5 组 AB/BA 成对测量的改动才会合进发布分支。
</div>

---

## 第四案：一条 $R^2 = 0.99999$ 的直线，撞上 2.56 ms 启动墙

把默认无损线压到 **7.844 ms（127.5 tok/s）** 之后（叠加默认开启的 MXFP8 MoE 路由+gather 融合省掉 40 次 launch，以及编译单 token PLE），我们同时把两条可选的 4-bit 路由专家预设也统一推进到了同一套内核栈上（配合新写的 `TN=8` 合并访存 4-bit Hyper-Connection GEMV 与 MXFP4 路由融合）：

- **`q4_moe_q8_dense`（高保真提速档，默认关）**：MXFP4 路由专家 + Q8/g64 稠密投影 + BF16 Hyper-Connection，1K 跑 **6.087 ms（164.3 tok/s）**，KL 散度仅 **0.075**，实测 6/6 真实中英文问答语义通过；
- **`q4_ultra`（极限单并发档，默认关）**：全 4-bit 稠密投影/HC/词表头 + MXFP4 路由专家，1K 跑 **4.665 ms（214.4 tok/s）**，峰值内存比无损档足足省掉 **20 GB**（41.7 vs 61.4 GB），6/6 真实中英文问答语义通过。

这时候一个非常反直觉的问题出现了：

`q4_ultra` 把每 token 活跃流量从 **5.215 GB** 狠砍了 **60.2%** 到 **2.077 GB**。如果单并发解码是纯粹的显存带宽受限，延迟应该缩小 **$5.215 / 2.077 = 2.51\times$**，跑进 **3.1 ms（320 tok/s）** 才对。为什么实测只快了 **1.68×**（4.665 ms）？

把这三条完全独立的生产配置画在"每 token 活跃字节 $B$ vs 实测延迟 $T$"的坐标系里，一个惊人的数学事实自己跳了出来——三个点**精确落在同一条直线上，误差不超过 0.01 ms（$R^2 = 0.99999$）**：

$$T(B) = 2.56\,\text{ms} + \frac{B}{987.1\,\text{GB/s}}$$

代入验算一下：
- **Default-Lossless**（$B = 5.215\,\text{GB}$）：$2.56 + 5.215 / 0.9871 = \mathbf{7.84\,\text{ms}}$（实测 **7.844 ms**）
- **`q4_moe_q8_dense`**（$B = 3.493\,\text{GB}$）：$2.56 + 3.493 / 0.9871 = \mathbf{6.10\,\text{ms}}$（实测 **6.087 ms**）
- **`q4_ultra`**（$B = 2.077\,\text{GB}$）：$2.56 + 2.077 / 0.9871 = \mathbf{4.66\,\text{ms}}$（实测 **4.665 ms**）

<figure>
  <img src="/assets/blog-qwen4-linear-law.svg" alt="三条生产配置的线性 Roofline 规律：987 GB/s 边际带宽与 2.56 ms 固定启动墙" width="1040" height="420">
  <figcaption>我们在同一台 M5 Ultra 上做双锚点硬件校准，测得 MLX 单流只读带宽 838.2 GB/s、读写带宽 949.0 GB/s、单次 Metal 内核最小启动延迟 t₀ = 3.61 µs。自定义 MSL GEMV 借助双 die 内存通道与 SLC 缓存复用拉出 987 GB/s 边际带宽，而 ~560 次内核启动构成了纹丝不动的 2.56 ms 底座。</figcaption>
</figure>

这条只有两个参数的直线，直接宣判了单并发微内核调优的终点：

1. **斜率倒数 = 987.1 GB/s**：我们的手写 Metal 4 GEMV 已经跑穿了这台机器 MLX 单流只读校准锚点（838.2 GB/s）和读写锚点（949.0 GB/s），把 M5 Ultra 双 die LPDDR5X + 192 MB SLC 的边际带宽吃干抹净。
2. **截距 = 2.56 ms**：哪怕你能把 35B 权重施魔法压缩到 **0 字节**，只要还走这 ~560 次独立 Metal launch（$560 \times 3.61\,\mu\text{s} = 2.03\,\text{ms}$ 硬启动底 + $0.53\,\text{ms}$ 同步与长尾开销），单并发也绝对跨不过 2.56 ms。在 214 tok/s 的 `q4_ultra` 上，**整整 55% 的时间已经花在"启动内核"而不是"读权重"上了**。

这也是为什么我们在 7.84 ms 和 4.67 ms 果断收手，不再往单并发小 kernel 里砸时间——剩下的肉已经不在 `batch=1` 里了。

---

## 真正上线前，顺手拆掉的三堵服务墙

很多推理优化做到上面这一步就发推庆祝了，但只要把模型接进真实对话或 Agent，立刻会撞上另外三堵墙。我们在合入 APXInf 之前把它们一并清干净了：

<div class="callout">
<strong>1 · 长上下文冷启动 Prefill 墙（16K：21.2 s → 5.26 s；64K：110.9 s → 22.6 s）</strong>
早期版本在 10 层稀疏全注意力（QSA）的 prefill 阶段走通用 gather 路径，导致 16K 首字延迟高达 21.17 秒、64K 高达 110.9 秒。换上专门的 Metal 融合稀疏注意力 prefill 内核（严格对齐 BF16→FP32 MMA 累加顺序以保持 16K 比特一致）后，4K / 16K / 64K 冷启动首字分别降到 <strong>0.91 s（3.8×）</strong>、<strong>5.26 s（4.0×）</strong> 和 <strong>22.57 s（4.9×）</strong>。
</div>

<div class="callout">
<strong>2 · 64K 内存换页墙（76.61 GB +0.44 MiB swap → 69.78 GB / +0.00 MiB swap）</strong>
在 96 GB 统一内存的 macOS 上，哪怕多触发 1 MiB 换页，长上下文延迟也会瞬间崩盘。通过把 20.48 GB 的 Per-Layer Embedding n-gram 分片锁死在主机侧单例（绝不在 GPU 侧复制）、并配合线性步进的 KV/索引器容量分配与周期性 prefill flush，65,536 token 全程物理内存峰值压在 <strong>69.78 GB</strong>，<strong>+0.00 MiB swap</strong>，64K 解码仍能稳在 9.47 ms/tok。
</div>

<div class="callout">
<strong>3 · 混合架构的多轮前缀缓存墙（44×–665× 暖 TTFT，2,880/2,880 精确一致）</strong>
纯 Transformer 做 prefix cache 只要存 KV；Qwen4 这种混合架构如果只存 KV，多轮对话直接胡言乱语。必须把<strong>四类可变状态原子快照并在任意最长公共前缀（LCP）处精确回退</strong>：30 层 GDN 的 FP32 递归矩阵与 conv1d 缓冲、PLE 历史与卷积状态、以及 10 层 QSA 的 KV 与池化索引表。在 1K / 4K / 16K × 9 种几何切分 × 5 轮交替验证下，<strong>2,880/2,880</strong> 暖热生成逐 token 严格一致，暖首字直接掉进 <strong>8.1–9.0 ms</strong>。
</div>

---

## 完整成绩单与边界

在空闲 Apple M5 Ultra（`applegpu_g17d`，80 GPU cores，96 GB，macOS，MLX 0.32.4，全部实测 0 swap、热压力 0）上，统一发布版的端到端数据如下：

| 配置档位 | 1K TPOT (tok/s) | 4K TPOT (tok/s) | 16K TPOT (tok/s) | 1K / 16K 峰值内存 | 正确性 / 质量 |
|---|---:|---:|---:|---:|---|
| APXInf 原生参考 | 17.77 ms (56.3) | 18.69 ms (53.5) | 19.20 ms (52.1) | — | 参考基线 |
| oMLX 0.8.2 | 13.54 ms (73.8) | — | — | — | 原生 block-FP8 |
| **APXInf Default-Lossless** | **7.84 ms (127.5)** | **8.36 ms (119.6)** | **8.40 ms (119.0)** | 61.4 / 68.6 GB | **384/384 比特一致，0 回退** |
| `q4_moe_q8_dense`（可选） | **6.09 ms (164.3)** | **6.49 ms (154.0)** | **6.82 ms (146.7)** | 43.1 / 50.1 GB | KL 0.075，6/6 语义通过 |
| `q4_ultra`（可选） | **4.67 ms (214.4)** | **5.24 ms (191.0)** | **5.41 ms (184.7)** | 41.7 / 48.7 GB | KL 0.371，6/6 语义通过 |

### 按你的 Mac 内存选命令（48 GB / 64 GB / 96 GB+）

第一次部署请从[《一台 Mac，跑出 214.4 token/s 的 Qwen4》](/2026/12/13/qwen4-35b-a3b-apxinf/)开始。下面是已经准备好运行目录后的档位示例。新文给出了固定源码、MLX 版本、权重目录转换，以及如何用 HTTP 检查服务是否就绪。

Qwen4-35B-A3B-FP8 带了一张 **20.48 GB** 的主机侧 Per-Layer Embedding（PLE）表，即使把全部活跃权重量化到 4-bit，最低峰值显存也在 **41.7 GB** 左右（32–36 GB 内存的 Mac 会触发换页）。不同统一内存配置直接抄对应命令即可：

| 你的 Mac 统一内存 | 推荐档位 | 实测峰值内存（1K / 4K / 16K） | 适用场景 |
|---|---|---:|---|
| **48 GB**（如 M5 / M4 Pro 48 GB） | `QWEN4_DENSE_QUANT=q4_ultra` | **41.7 / 43.6 / 48.7 GB** | 短中上下文（建议 ≤ 4K，关闭重度后台应用） |
| **64 GB**（如 M4 Max 64 GB） | `QWEN4_DENSE_QUANT=q4_moe_q8_dense` | **43.1 / 45.1 / 50.1 GB** | 164 tok/s 高保真主力档（或换 `q4_ultra` 冲 214 tok/s 至 64K） |
| **96 GB+**（如 M5 Ultra 96 GB / M4 Max 128 GB） | **默认无损**（不设环境变量） | **61.4 / 63.5 / 68.6 GB**（64K 69.8 GB） | 127.5 tok/s、384/384 比特一致跑满 64K 零换页 |

```sh
# 48 GB Mac（短中上下文 ≤ 4K，214.4 tok/s @ M5 Ultra）：
QWEN4_DENSE_QUANT=q4_ultra ./target/release/apxinf generate \
  --model /path/to/Qwen4-35B-A3B-FP8 --model-name metal_qwen4 --device metal --greedy \
  --max-tokens 256 --prompt '用一句话解释 Roofline 内存带宽墙。'

# 64 GB Mac（高保真 164.3 tok/s，KL 仅 0.075）：
QWEN4_DENSE_QUANT=q4_moe_q8_dense ./target/release/apxinf generate \
  --model /path/to/Qwen4-35B-A3B-FP8 --model-name metal_qwen4 --device metal --greedy \
  --max-tokens 256 --prompt '用一句话解释 Roofline 内存带宽墙。'

# 96 GB+ Mac（开箱即用无损 127.5 tok/s，384/384 比特一致，64K 零换页）：
./target/release/apxinf generate \
  --model /path/to/Qwen4-35B-A3B-FP8 --model-name metal_qwen4 --device metal --greedy \
  --max-tokens 256 --prompt '用一句话解释 Roofline 内存带宽墙。'
```

*(如果你的机器是 **36–48 GB** 统一内存、又想要默认无损 BF16 外加 128K–320K 长上下文，可以看姊妹篇 [Inkling-2-Mini：如何在 19.6 GB 内存里打破 M5 Ultra 的单 token 带宽物理上限](/2026/12/12/inkling2-26b-breaking-dram-roofline/)。)*

最后把边界说清楚：

- **214.4 tok/s 是可选 4-bit 预设（默认关闭），不是默认无损线的成绩**。默认开箱即用的是 127.5 tok/s、384/384 比特一致的 `Default-Lossless`；要切 4-bit 需显式传 `QWEN4_DENSE_QUANT=q4_moe_q8_dense` 或 `q4_ultra`。
- **所有加速与校准只对 Apple M5 Ultra 实测负责**。其他 Apple Silicon 芯片共享同一套 Metal 实现，但带宽锚点与 `t0` 不同，需要各自重新校准，不能直接按核心数线性换算。
- **单并发已经撞墙，下一跳在并发**。在 $T(B) = 2.56 + B/987$ 这条线下，唯一还藏着 3–5× 总吞吐空间的机制是 **Ragged Continuous Batching（$B=4\text{--}8$）**——让多路并发请求一起摊薄那 5.22 GB 权重与 2.56 ms 启动墙。那是下一篇笔记的故事。

**代码与技术报告**：所有 Metal 4 内核与 Rust 引擎代码均已同步至 [ApxInf](https://github.com/infinigence/ApxInf)；更完整的硬件校准、公式推导与生产验证表格见 [EvoInf-Labs Tech Reports](https://github.com/EvoInf-Labs/tech-reports)。
