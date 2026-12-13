---
layout: post
title: "一台 Mac，跑出 214.4 token/s 的 Qwen4"
date: 2026-12-13 10:00:00 +0800
author: Haiyan Qin
tags: [EngineTailor, Qwen4, ApxInf, MLX, Apple Silicon]
experiment: qwen
reading_time: 12
excerpt: "Qwen4-35B-A3B 一秒能写多少？读完一份 16K 文档要等多久？先看 ApxInf 在 M5 Ultra 上的三档输出回放，再为自己的 Mac 选配置。214.4 token/s 来自 1K 输入的可选 4-bit 档。"
cover_image: /assets/blog-qwen4-apxinf-deploy.svg
lang: zh
translation: /2026/12/13/qwen4-35b-a3b-apxinf-en/
qwen4_demo: true
example_prompt: "只输出 JSON：把摄氏 20 度换成华氏度，键名为 fahrenheit。"
---

上面的中文回答，停在第 1 秒时，默认档已经写了 **121 个 token**，均衡档写了 **159 个**，极速档写了 **205 个**。拖动时间轴，三个版本说的内容也不完全相同。它们是[上篇文章](/2026/12/12/qwen4-35b-apple-m5-ultra/)留存的回答片段，不是用同一串文字调快播放速度。这里比的是输出节奏，不是答案质量。

换成每天更常见的任务：把一份 16K token 的设计文档交给模型，要求它用 128 个 token 总结风险。点开上方的 **「读完 16K 长文」**。默认档约 **9.49 秒**，极速档约 **8.02 秒**。如果让它写一篇 2,048 token 的长评，预计能省 **7.21 秒**。同一台机器，任务变了，最值得优化的部分也会变。

## 三个值得记住的数字 {#highlights}

| 我关心的问题 | M5 Ultra 上的记录 | 条件 |
|---|---|---|
| 能否更快看到第一行？ | **21.17 → 8.42 秒** | 16K 冷前缀，默认档，融合稀疏注意力预填充前后 |
| 能否少占内存？ | **少 19.70 GB** | 1K 输入，默认档 61.36 GB，极速档 41.66 GB |
| 默认档改快以后，答案还一样吗？ | **384 / 384** | 1K、4K、16K 各生成 128 个 token，贪心输出与冻结参考逐个相同 |

第一行比较的是**同一档位的两个实现**，第二行比较的是**两个精度档位**，第三行只检验默认档。不能把三行拼成“214.4 token/s 且输出完全相同”。

**只想在本机用起来？** 先[选内存档位](#memory)，再[编译](#build)、[下载权重](#weights)、[准备运行目录](#runtime)，最后[用命令行提问](#generate)或[启动本地聊天服务](#serve)。想知道为什么 4-bit 仍需四十多 GB，直接看[架构图](#architecture)。

> 本文使用官方 `Qwen/Qwen4-35B-A3B-FP8`，只讲 Apple Silicon 文本推理。跑分来自 [ApxInf PR #283](https://github.com/infinigence/ApxInf/pull/283) 的 96 GB M5 Ultra 记录。教程在 16 GB M2 上验证了编译、分词、配置解析及缺权重时的服务报错，未在 M2 上完成整模推理。

## 先选内存档位，再看速度 {#memory}

以下是 [PR #283 的实验记录](https://github.com/infinigence/ApxInf/pull/283)：M5 Ultra，80 核 GPU，96 GB 统一内存，MLX 0.32.4，单并发。记录的测量版本是 `9f60de8c`，下文用于构建的 PR 快照是 `80f1ad39`。表中是历史实测，不能视为对另一个提交或另一台 Mac 的速度承诺。

{% include qwen4-table.html %}

解码列单位为 token/s。峰值已经包含当时的进程开销，**不要再加一次 20.48 GB**。其中 1K、4K、16K 指输入长度，不是生成长度。这里的首 token 延迟（TTFT）不是从下载权重或启动进程开始算的。

**选机器时，我会先看可用内存，再看速度。**

- **96 GB 及以上**：先跑默认档，留一组原始回答。PR 的三档输入各生成 128 个 token，默认贪心路径的 384 个 token ID 都与冻结参考一致。这个结论只覆盖这些输入和解码设置。
- **64 GB**：从 `q4_moe_q8_dense` 的短输入开始。它把路由专家压到 4-bit，主要稠密投影保留 8-bit。这个档位和 `q4_ultra` 的报告 KL 分别为 0.0754 与 0.3708。KL 描述输出分布差异，不是错误率。
- **48 GB**：只把 `q4_ultra` 短输入当作可试方案。1K 就测到 41.66 GB，16K 更是达到 48.69 GB。给系统和前台程序留下空间，观察内存压力与换页。不要靠增加 swap 强行追长上下文。
- **32 GB 或更少**：可以编译、验证分词和读配置，不建议为这条运行路径下载整包权重。即使是最低档，已有记录也没有给出可装下的证据。

默认路径内部也使用低位宽筛选。贪心选择只需要找到最大分数，ApxInf 可以先用 Q6 估计和误差界淘汰不可能胜出的词，再精确复算剩余项；无法确认时回退。这个技巧和直接使用 `q4_ultra` 改变量化权重是两件不同的事。随机采样需要完整分布，默认路径转回 BF16 输出头，不该照搬贪心速度。

## 第一步：编译带 Metal 和 HTTP 的 ApxInf {#build}

以下命令按 macOS 原生 arm64 终端编写。准备 Xcode 命令行工具、Git、Rust stable、Cargo、Python 3.12 和 `uv`。缺少编译工具时先执行 `xcode-select --install`；Rust 和 uv 的安装分别见 [Rust 官方说明](https://www.rust-lang.org/tools/install)和 [uv 安装说明](https://docs.astral.sh/uv/getting-started/installation/)。下文在同一个终端里依次执行，启动服务后再开第二个终端。

```bash
{{ site.data.qwen4_commands.check | replace: 'PROMPT_TEXT', page.example_prompt }}
```

`uname -m` 应为 `arm64`。权重索引声明的张量合计约 60.16 GB，分成 33 个文件。建议为下载、编译和临时文件留出至少 80 GB 空闲磁盘。**4-bit 是加载时的运行选项，不会缩小要下载的 FP8 权重包。**

先固定目录和版本。这里取的是上述 PR 的源码快照，整个过程不依赖分支名，也不会切换你自己的开发仓库。

```bash
{{ site.data.qwen4_commands.download_source | replace: 'PROMPT_TEXT', page.example_prompt }}
```

`mlx` 在这里有两个含义：Python 包提供匹配的 C++ SDK；真正执行模型的是 Rust 二进制。这个提交的 [build.rs](https://github.com/qhy991/apxinf-metal/blob/80f1ad39fc163baf057cb2e28df8c4a7b516dd38/crates/apxinf-mlx/build.rs#L25-L49) 明确检查 **0.32.4**。不要把旧版头文件和另一个环境的动态库拼起来。

```bash
{{ site.data.qwen4_commands.build | replace: 'PROMPT_TEXT', page.example_prompt }}
```

如果最后一条命令找不到 `serve`，先检查是否漏了 `server` 特性。等这两个帮助页都能打印，再开始下载权重。重开终端后需要恢复前面的路径变量，激活同一虚拟环境并重新设置 `MLX_ROOT`、`DYLD_LIBRARY_PATH` 和 `BIN`，无需重新下载或编译。

## 第二步：下载官方权重，核对结构 {#weights}

```bash
{{ site.data.qwen4_commands.download_model | replace: 'PROMPT_TEXT', page.example_prompt }}
```

给命令末尾加上 `--dry-run`，可以先核对下载清单，不下载权重。只想先看架构，可以去掉整项 `--include '*.safetensors'`，实际下载配置、索引和分词器。这样能跑下面的检查，但不能启动完整模型。下载中断时，再用相同版本和目录执行完整命令。

```bash
{{ site.data.qwen4_commands.inspect | replace: 'PROMPT_TEXT', page.example_prompt }}
```

应看到 `qwen4_moe`、40 层、30 个 `linear_attention`、10 个 `full_attention` 和 `8 / 256`。完整下载后应为 `33 / 33`。索引列出了 33 个名字，不等于磁盘上已经有 33 个完整文件。

## 第三步：为 ApxInf 单独准备运行目录 {#runtime}

我第一次把原始目录直接交给这个提交时，分词已经成功，加载器却报了下面的错误：

```text
unsupported model_type "qwen4_moe"; this family serves qwen4_exp
```

这里有三个不同的名字，改错一个就会误判故障：

| 名字 | 谁读取 | 本文的值 |
|---|---|---|
| `--model-name` | ApxInf 模型注册表 | `metal_qwen4` |
| `config.json` 顶层的 `model_type` | 这个版本的模型加载器 | 原始值 `qwen4_moe`，运行副本 `qwen4_exp` |
| `--served-model-name` | HTTP 客户端 | `qwen4-local`，由你指定 |

`--model-name` 决定调用哪个加载器，不会改写加载器随后读到的 JSON。另一个坑是分词器：[官方兼容文件](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/7e689cc8aa1658cac9c3186dacd502852f312385/tokenizer-compat)放在子目录里。[CLI](https://github.com/qhy991/apxinf-metal/blob/80f1ad39fc163baf057cb2e28df8c4a7b516dd38/src/main.rs#L1226-L1237) 找不到根目录文件时会再找子目录，[服务端](https://github.com/qhy991/apxinf-metal/blob/80f1ad39fc163baf057cb2e28df8c4a7b516dd38/crates/apxinf-serving/src/engine.rs#L99-L116)直接从根目录打开 `tokenizer.json`，还要求可用的聊天模板。

我准备了一个[可下载的 Python 脚本](/assets/prepare_qwen4.py)。它检查这个型号的配置、索引和分片总大小，复制一份配置，只改顶层的 `model_type`。它还把权重、分词器和模板链接到新目录，不重复占用约 60 GB 磁盘。脚本不会修改 `$RAW`。文件数量与大小检查不能替代逐文件校验。

```bash
{{ site.data.qwen4_commands.prepare | replace: 'PROMPT_TEXT', page.example_prompt }}
```

按 `q` 退出 `less`。看到 `Ready: ... | 33 shards | qwen4_exp | tokenizer-compat` 后再继续。不要预先创建 `$MODEL`，也不要移动 `$RAW`。如果原始目录有变动，请换一个新的运行目录。这个名字映射只适用于上面核对过的快照，换版本先看加载器，别把它变成所有 Qwen4 权重的通用改法。

## 第四步：先让命令行回答一道题 {#generate}

下面三条设置只选一条。后面启动的命令行和服务会继承同一个环境变量。

| 目的 | 在终端执行 |
|---|---|
| 默认路径，作为输出参考 | `unset QWEN4_DENSE_QUANT` |
| 兼顾内存与质量 | `export QWEN4_DENSE_QUANT=q4_moe_q8_dense` |
| 测试更低内存和更高解码速度 | `export QWEN4_DENSE_QUANT=q4_ultra` |

```bash
{{ site.data.qwen4_commands.generate | replace: 'PROMPT_TEXT', page.example_prompt }}
```

选择这道题是因为可以同时检查分词、指令遵循、数值和输出格式。期望答案是 `{"fahrenheit":68}`，空格不影响 JSON 解析。它是一个验收目标，不是预录的模型输出。首次先关掉思考模式，避免 96 个 token 全用在推理过程里。实际任务可以放宽输出预算，再试 `low` 或 `high`。

先确认日志中的加载目录是 `$MODEL`，设备是 `Metal 0`，最后确实有生成内容。每次调用 `generate` 都会新建进程，不能把包含加载时间的命令耗时直接换算成解码速度。

## 第五步：让本机应用通过 HTTP 调用 {#serve}

在刚才的终端运行下列命令，保持前台运行。先只监听本机回环地址，避免把未配置鉴权的服务暴露到局域网。

```bash
{{ site.data.qwen4_commands.serve | replace: 'PROMPT_TEXT', page.example_prompt }}
```

另开终端，先看状态，再查模型名：

```bash
{{ site.data.qwen4_commands.health | replace: 'PROMPT_TEXT', page.example_prompt }}
```

等 `/health` 返回 **HTTP 200**，并在模型列表中看到 `qwen4-local`，再发送请求。用 `curl -i` 是为了让你在失败时也看到返回体。我在缺少权重的目录上启动过这个服务：端口已经在监听，`/health` 却返回 503 和 `status: failed`，错误指向第一个缺失的 `.safetensors` 文件。此时继续等待不会自动修好它。

```bash
{{ site.data.qwen4_commands.chat | replace: 'PROMPT_TEXT', page.example_prompt }}
```

读取 `choices[0].message.content`，不要误把整个 HTTP 响应当成答案。下面是同一请求的 Python 版本，只用标准库，适合放进本地应用的启动检查：

```python
{{ site.data.qwen4_commands.client | replace: 'PROMPT_TEXT', page.example_prompt }}
```

要做多轮对话，把上一轮的 `user` 和 `assistant` 消息连同新问题一起发回 `messages`。不要依赖服务端替你保留对话。要看逐段输出，给上面的 curl 请求加 `-N`，在 JSON 中加入 `"stream": true`；这时响应是事件流，不能再用上面的 `json.load` 一次读取。切换量化配置前先在服务终端按 `Ctrl+C`，重新设置变量后重启，避免同时加载两份模型。

## 怎样知道快在了哪里 {#measure}

回到开头的长文档。对于已加载的引擎，可以用这个近似式估计完成时间：

```text
完成时间 ≈ TTFT + (实际生成 token 数 − 1) × TPOT

16K 输入，128 个输出 token：
默认路径    8.419 + 127 × 0.008401 ≈ 9.49 秒
q4_ultra   7.329 + 127 × 0.005413 ≈ 8.02 秒
```

TTFT 包含第一个 token，不能再算一次。两者相差约 1.47 秒，其中首 token 就差 1.09 秒。这个算例基于表中同一档位的实测值，不包含客户端排队、网络开销，也不是额外跑出的一组请求。对长文档短回答，先看预填充；对长篇生成，再看每个 token 的耗时。

建议用自己的提示词做三轮检查：

1. **短输入检查功能**。固定提示词、模板和贪心设置，保存完整回答、结束原因与实际生成长度。先看格式和结果，再比较速度。
2. **长输入检查容量**。按 1K、4K、16K 逐步增加输入。上面的 HTTP 服务只允许 4,096 个输入 token；测 16K 前先调高 `--max-input-tokens` 并重启，例如设为 `20000`，给模板留余量。这个实现的 [MAX_CONTEXT](https://github.com/qhy991/apxinf-metal/blob/80f1ad39fc163baf057cb2e28df8c4a7b516dd38/crates/apxinf-model/src/metal_qwen4/config.rs#L10-L14) 是 65,536，输入与输出合计要留在容量内。模型配置的位置上限不是服务器可用的窗口。
3. **固定负载比较档位**。每个档位先预热，再至少重复五次，保留中位数与范围。冷前缀和重复前缀分开记录。用活动监视器查看内存压力，运行前后执行 `sysctl vm.swapusage`。这个命令反映整机换页，不能把后台应用造成的变化全算在模型上。

如果只记录一个数字，就记录**你的典型请求从提交到拿到可用答案的时间**。有些量化档位每秒能生成更多 token，却因为输出变长、格式错误或重试，让应用更慢。

## 为什么 4-bit 还要四十多 GB？ {#architecture}

把 `35B-A3B` 理解成“下载 35B，运行只要 3B”会同时低估硬盘和内存需求。按[官方模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/7e689cc8aa1658cac9c3186dacd502852f312385/README.md)的计数方式，主干约 350 亿参数，每个 token 激活约 30 亿；还另列约 200 亿 n-gram 嵌入参数和约 20 亿多 token 预测参数。**激活量描述这一步用到了多少参数，不决定整个进程要保留多少权重。** 权重包里有某个模块，也不代表本次生成就启用了它。

![Qwen4-35B-A3B 的十组混合层，每组包含三个 GDN、一个 QSA，各层均有 MoE。](/assets/blog-qwen4-apxinf-deploy.svg)

图中的每一列是连续四层，按从上到下、从左到右的顺序读。前三层用 Gated DeltaNet（GDN），第四层用稀疏注意力 QSA。重复十组，得到 30 层 GDN 和 10 层 QSA。**每层还有自己的 MoE 前馈网络**，不是前 40 层跑注意力、最后再过一次 MoE。

| 读配置时看什么 | 固定权重中的值 | 对本地推理有什么影响 |
|---|---|---|
| 隐藏维度和词表 | 2,048；248,320 行 | 仅 BF16 输出权重就约 1.02 GB |
| GDN | 16 个 key 头、32 个 value 头，头宽均为 128 | 保存递归状态和短卷积历史 |
| QSA | 16 个查询头、2 个 KV 头，头宽 256 | 保留历史 KV，还要维护稀疏索引 |
| 路由专家 | 每层 256 选 8，另有共享专家 | 同一层不同 token 可以选中不同权重 |
| Hyper-Connection | 4 路残差，低秩维度 256 | 两个子层都要读写残差，短小操作的调度也会累积 |
| n-gram 嵌入 | `ple_layer_ids = [2]` | 只在第 2 层注入，查表仍需一份大容量常驻数据 |

这些数值来自固定版本的 [config.json](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/7e689cc8aa1658cac9c3186dacd502852f312385/config.json) 和 [ApxInf 配置解析器](https://github.com/qhy991/apxinf-metal/blob/80f1ad39fc163baf057cb2e28df8c4a7b516dd38/crates/apxinf-model/src/metal_qwen4/config.rs)。如果你看到某份说明写着 48 层，可以直接运行下文的配置检查。这里读的是嵌套的 `text_config`，不能拿另一个模型的参数替代。

### 读长文档和逐字回答，瓶颈不同

**读入文档时**，GDN 把历史压进持续更新的状态，QSA 则让当前查询找回需要的历史片段。配置把 QSA 层标成 `full_attention`，但实现并不要求长序列的每个查询都遍历完整前缀。这个版本的索引预算为 2,048，压缩比为 4，`block_topk()` 因此得到 512 个候选块的预算。这是选择预算，不是说整个请求只保存 2,048 个 token。

**开始逐 token 生成后**，每层路由器都要决定用哪 8 个专家。某一步只读其中一部分，不等于另外 248 个可以从内存里删掉。下一步的路由可能不同。还有一项常被忽略的固定成本：第 2 层要根据相邻 token 构成的二元组、三元组查表。ApxInf 从权重分片读出这张表，保留约 20.48 GB 的主机侧数据，不再额外做一份完整的设备副本。Apple 芯片的 CPU 和 GPU 使用同一池物理内存，所以这部分仍然要算进预算。实现见[权重加载器](https://github.com/qhy991/apxinf-metal/blob/80f1ad39fc163baf057cb2e28df8c4a7b516dd38/crates/apxinf-model/src/metal_qwen4/weights.rs#L969-L1008)。

**复用对话前缀时**，只恢复 KV 不够。还要把 GDN 递归和卷积状态、n-gram 历史、QSA 的索引与 KV 一起恢复到相同位置。PR 中有全状态前缀复用的专项测试；本文使用的 HTTP 入口另有一层分词结果缓存。第二次请求更快，不能单凭这个现象就认定命中了模型状态缓存。

## 出错时先检查哪一层 {#troubleshoot}

| 现象 | 先查什么 |
|---|---|
| `MLX_ROOT`、版本断言或 `libmlx.dylib` 报错 | 重新激活虚拟环境，确认头文件、动态库和 `mlx.metallib` 来自同一套 0.32.4。 |
| `unsupported model_type` | 核对 `$MODEL/config.json` 顶层为 `qwen4_exp`，不要改 `text_config.model_type`。 |
| CLI 可分词，服务找不到 tokenizer 或模板 | 查看 `$MODEL` 根目录的 `tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja` 三个链接。 |
| `/health` 返回 503 | 读响应体。加载中可以稍等；`failed` 时回到服务日志，先解决具体错误。 |
| 返回空白、思考标签或截断提示 | 检查模板、`reasoning_effort` 与输出预算，再看是否命中停止符。首次测试不要混用工具或图片输入。 |
| 模型列表正常，聊天请求报模型名错误 | 客户端请求用 `qwen4-local`，不是 `metal_qwen4`，也不是本地目录名。 |
| 解码突然变慢 | 先排除换页、并行模型进程和过长提示词，再把默认档与量化档分开测。 |

继续阅读：[官方分词协议与兼容模板的差异](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/7e689cc8aa1658cac9c3186dacd502852f312385/README-tokenizer.md) · [ApxInf 实现和测量记录](https://github.com/infinigence/ApxInf/pull/283) · [EngineTailor 的 Qwen4 稀疏注意力实验](https://enginetailor.github.io/index.zh.html?model=qwen#results)。最后一项是独立引擎内的开关对照，不能与 ApxInf 端的增益相乘。
