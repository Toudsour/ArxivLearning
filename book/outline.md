# 从 GPT-2 到前沿 LLM：架构、训练与演进

> 一本面向工程师与学习者的 HTML 动态教程 · **10 篇 46 章** · 覆盖 2019–2026 主流技术脉络
> 
> **书籍首页**：[index.html](index.html) · **全书导读**：[preface.html](preface.html) · **交互版大纲**：[outline.html](outline.html) · **完整 BibTeX 题录**：[references.bib](references.bib) · **本地论文库**：[LLM/README.md](../LLM/README.md)

## 编写理念与阅读说明

- **问题驱动，拒绝论文流水账**：不按论文发布日期硬凑章节。每一篇、每一章都只回答一个清晰的问题——*上一章做好了，现在遇到了什么瓶颈？怎么解决的？* 绝不在没讲 SFT 之前讲 DPO，绝不在没讲 KV Cache 之前讲 GQA/MLA。
- **为“人”而写，专业且通俗**：先讲直觉和动机，再落到公式、张量维度和深入细节点（如 `8/3 d` 推导、MLA 矩阵吸收与 Decoupled RoPE、Online Softmax 修正因子、DPO 概率同时下降反例、GRPO 长度与难度偏差、Sinkhorn-Knopp 双随机约束等）。
- **术语规范**：行业通用英文术语**不硬翻成中文**（如 `Token`、`Embedding`、`KV Cache`、`Prefill`、`Decode`、`Causal Mask`、`Dropout`、`Logits`、`Loss Spike`、`Checkpoint`、`Attention Sink`、`Rollout` 等），缩写首次出现时给出英文全称与简称（例如 `Rotary Position Embedding (RoPE)`）。
- **为 HTML 动态书而生**：每一章都配套具体的**动态交互组件设计**（可拖动滑块、可点击矩阵、甘特图动画、实时计算器），让抽象的矩阵乘法和训练调度“点一点就懂”。
- **读者起点与收获**：只需基础 Python 编程和大学微积分/线性代数常识。第 1 篇带你手写一台可运行、可训练的微型 GPT-2；读完全书后，你能独立看懂 2026 年任何一篇前沿 LLM 技术报告，还原其单层计算与显存账本，并分辨真实创新与跑分水分。

## 全书总览（10 篇 46 章）

| 阶段 | 篇目 | 主题 | 章节 | 解决的核心问题 |
| --- | --- | --- | --- | --- |
| 打好地基 | 第 01 篇 | [从零搭起一台 GPT-2](#part-01) | 01–06 | 大模型底层到底在算什么？怎么从零搭出来？ |
| 打好地基 | 第 02 篇 | [现代 Transformer 架构升级](#part-02) | 07–11 | 放大模型、拉长上下文后，GPT-2 哪些零件先扛不住？ |
| 做大做强 | 第 03 篇 | [Scaling Laws 与预训练方法](#part-03) | 12–16 | 怎么分配算力、洗数据、定配方，并把训练稳住？ |
| 做大做强 | 第 04 篇 | [MoE 与超大规模训练系统](#part-04) | 17–21 | 怎么做到“总参数很大、只算一小部分”并拆到千卡？ |
| 做大做强 | 第 05 篇 | [突破长序列：线性、稀疏与混合 Attention](#part-05) | 22–26 | 上下文来到 1M Token，怎么干掉 O(N²) 复杂度？ |
| 思考与行动 | 第 06 篇 | [Post-Training 与偏好对齐](#part-06) | 27–30 | 怎么把只会续写的 Base Model 驯化成听话的助手？ |
| 思考与行动 | 第 07 篇 | [深度推理、RLVR 与现代蒸馏](#part-07) | 31–35 | 怎么用 RLVR 让模型学会深度思考，再把能力蒸馏下去？ |
| 思考与行动 | 第 08 篇 | [多模态、Tool Use 与 Agent](#part-08) | 36–39 | 怎么给模型装上眼耳口手，在真实环境中自主干活？ |
| 部署与前沿 | 第 09 篇 | [推理加速与部署优化](#part-09) | 40–42 | 模型训好了，怎么在线上跑得又快又省？ |
| 部署与前沿 | 第 10 篇 | [2026 前沿架构与科学评测](#part-10) | 43–46 | 2026 年最前沿的架构长什么样？怎么看穿跑分？ |

## 详细大纲

<a id="part-01"></a>
### 第 01 篇　从零搭起一台 GPT-2（第 01–06 章）

**[阅读第 01 篇导读 →](part-01.html)**

> 大模型并不神秘。这一篇我们只用基础编程和微积分，从“猜下一个词”出发，一步步手写出一台能训练、能续写的微型 GPT-2，把后续所有章节共用的概念和代码骨架立起来。

<a id="ch-01"></a>
#### 01　自回归语言模型：从“猜下一个词”到 Cross-Entropy Loss

**[阅读第 01 章正文 →](chapter-01.html)**

**核心问题**：模型怎么把“写文章”变成一道可以精确打分的数学题？

**章节导读**：不管是翻译、写代码还是聊天，LLM (Large Language Model) 最底层的动作其实只有一个：根据前面已经出现的内容，预测下一个最可能出现的词。这一章我们不碰神经网络，先用最简单的概率直觉推导出 Cross-Entropy Loss，搞清楚模型到底在优化什么。

- **01.1　Autoregressive 与条件概率**：用概率链式法则把“整句话出现的概率”拆成“每一步根据上文猜下一个 Token”的连乘；为什么取对数能把连乘变成求和并避免数值下溢。
- **01.2　Token 是什么**：为什么既不直接按整词切分（词表爆炸），也不直接按单字母切分（序列太长）；先建立最小预测单位的直觉。
- **01.3　Cross-Entropy Loss 与 Perplexity**：即使两个模型猜的第一名都错了，给正确答案分了 0.3 的模型也该比只分 0.01 的少扣分；手算负对数似然与 Perplexity（困惑度）。
- **01.4　输入与标签的错位对齐**：如何把一条长度为 N+1 的文本同时切出输入 X[:N] 和目标 Y[1:]，一次前向传播并行算出所有位置的 Loss（Teacher Forcing）。

- **动态交互设计**：【打分板演示】拖动 4 个候选词的概率滑块（自动归一化），实时观察 Cross-Entropy Loss 曲线在概率趋近 0 时如何飙升，并对比“错位 1 位”的 X/Y 对齐视图。
- **核心参考**：[GPT-2 (2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)（[本地](../LLM/GPT/2019-02-14.%20GPT-2/paper.pdf)）

<a id="ch-02"></a>
#### 02　Tokenizer 与 Embedding：把文字变成数字向量

**[阅读第 02 章正文 →](chapter-02.html)**

**核心问题**：神经网络只认识数字，中英文、空格、Emoji 和代码是怎么被切开并编码的？

**章节导读**：上一章我们暂时把文本按“字”拆开。到了真实世界，你会遇到生僻字、缩进空格、代码符号和 Emoji。这一章看 GPT-2 如何用 Byte-level BPE (Byte-Pair Encoding) 彻底消灭“未知词”，再通过 Embedding 查表把离散编号变成连续向量。

- **02.1　Byte-level BPE 的合并过程**：从 256 个 UTF-8 字节起步，反复统计并合并最高频的相邻字节对；为什么永远不会出现 UNK（未知词）。
- **02.2　Pre-tokenization 与特殊 Token**：正则切分如何防止标点、数字乱合并；为什么很多 LLM 算不好多位数加减法；SentencePiece / Unigram 与 BPE 的核心差异。
- **02.3　Token Embedding 查表**：Embedding 矩阵本质上是一张形状为 [vocab_size, d_model] 的大表，以及它与 One-Hot 乘法的等价性。
- **02.4　Learned Positional Embedding**：为什么只给词向量、不加位置向量，模型就分不清“狗咬人”和“人咬狗”；GPT-2 固定长度绝对位置向量的写法与局限。

- **动态交互设计**：【BPE 合并动画】输入任意短句（含中英文、数字、Emoji），单步点击查看字节对如何逐轮合并为 Token，并高亮展示不同词表下同一句话的 Token 数量差异。
- **核心参考**：[GPT-2 (2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)（[本地](../LLM/GPT/2019-02-14.%20GPT-2/paper.pdf)） · [BPE (Sennrich et al., 2015)](https://arxiv.org/abs/1508.07909) · [SentencePiece (2018)](https://arxiv.org/abs/1808.06226)

<a id="ch-03"></a>
#### 03　Self-Attention 与 Multi-Head：让每个 Token 学会“回头看”

**[阅读第 03 章正文 →](chapter-03.html)**

**核心问题**：每个位置有了向量之后，模型怎么知道“它”指代前文的哪个词？

**章节导读**：Embedding 阶段，每个 Token 还是孤立的，不知道周围发生了什么。Self-Attention 是整个 Transformer 的心脏：它让每个 Token 拿着自己的“问题”去和前面的 Token 匹配，按权重把有用的信息汇总回来。只要看懂这一章的矩阵形状，后面所有 Attention 变体都只是换皮。

- **03.1　Q、K、V 的直觉与矩阵乘法**：把 Q (Query)、K (Key)、V (Value) 理解成一次“模糊字典查询”；三个线性投影 W_Q / W_K / W_V 各自在干什么。
- **03.2　Scaled Dot-Product 与 Softmax**：为什么要除以 sqrt(d_k)？（防止点积方差随维度变大，把 Softmax 推入梯度消失的饱和区。）
- **03.3　Causal Mask：严禁偷看未来**：在 Softmax 之前把上三角填成 -inf，确保第 t 个 Token 只能看 ≤t 的历史；与 BERT 双向 Attention 的直观对比。
- **03.4　Multi-Head Attention (MHA)**：为什么拆成多个头比只用一个大头更强（不同头可以同时关注语法、指代、距离）；拆头、拼接与 W_O 输出投影的完整 Tensor 维度追踪。

- **动态交互设计**：【Attention 矩阵沙盒】点击句子里的任意 Token，实时显示它与前文的 Q·K 点积、Causal Mask 遮挡、Softmax 权重热力图，以及关闭 Mask 后“偷看未来”导致的泄漏提示。
- **核心参考**：[Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762) · [GPT-2 (2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)（[本地](../LLM/GPT/2019-02-14.%20GPT-2/paper.pdf)） · [BERT (2018)](https://arxiv.org/abs/1810.04805)

<a id="ch-04"></a>
#### 04　组装 Transformer Block：Residual、LayerNorm 与 FFN

**[阅读第 04 章正文 →](chapter-04.html)**

**核心问题**：单靠 Attention 够吗？把几十层叠在一起时，为什么不会把信号越传越乱？

**章节导读**：Attention 负责让不同位置的 Token 彼此交流，但它本身几乎没有“独立思考和记知识”的非线性变换能力。这一章我们把 Attention、Residual Connection、LayerNorm 和 FFN (Feed-Forward Network) 拼成一个完整的 Decoder Block，再把 N 层叠起来，得到真正的 GPT-2。

- **04.1　Residual Connection（残差连接）**：x + Sublayer(x) 如何给梯度修一条“高速公路”，让深层网络不至于在反向传播时梯度消失。
- **04.2　Pre-LN vs Post-LN**：LayerNorm 如何把每个 Token 的向量拉回均值 0、方差 1；为什么 GPT-2 把 LayerNorm 挪到子层前面（Pre-LN），彻底改变了训练稳定性。
- **04.3　FFN 与 GELU 激活函数**：先升维 4 倍、过 GELU、再降回 d_model；为什么很多研究把 FFN 看作模型的“键值知识库”；GELU 相比 ReLU 在小负值区的平滑优势。
- **04.4　输出头与 Weight Tying**：末尾 Final LayerNorm 与 LM Head（投影到 vocab_size 得到 Logits）；输入 Embedding 和输出矩阵共享权重（Weight Tying）如何省参数；GPT-2 残差分支 1/sqrt(2N) 初始化细节与参数量手算。

- **动态交互设计**：【Decoder Block 数据流图】点击任意模块查看张量形状 [B, T, C] 的实时变化，并切换层数/宽度动态核算真实 GPT-2 (124M / 355M / 774M / 1.5B) 各部分参数占比（排除 Weight Tying 重复计数）。
- **核心参考**：[GPT-2 (2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)（[本地](../LLM/GPT/2019-02-14.%20GPT-2/paper.pdf)） · [Layer Normalization (2016)](https://arxiv.org/abs/1607.06450) · [Pre-LN vs Post-LN (2020)](https://arxiv.org/abs/2002.04745) · [GELU (2016)](https://arxiv.org/abs/1606.08415) · [Weight Tying (2016)](https://arxiv.org/abs/1608.05859)

<a id="ch-05"></a>
#### 05　训练闭环：反向传播、AdamW 与 Learning Rate 调度

**[阅读第 05 章正文 →](chapter-05.html)**

**核心问题**：搭好网络后，怎么让几亿个随机数字一点点学会说人话？

**章节导读**：随机初始化的 GPT-2 输出全是乱码。这一章跑通完整的训练循环：算 Loss、反向传播求梯度、用优化器更新权重。我们会把工程里最常碰到的几个“玄学”讲透——为什么用 AdamW 而不是 SGD，为什么要 Warmup，为什么还要给梯度裁剪。

- **05.1　从有限差分到 Backpropagation**：拨动一个权重看 Loss 怎么变，理解链式法则如何用一次反向遍历算出所有参数的梯度。
- **05.2　Adam 与 AdamW**：一阶矩（动量）和二阶矩（自适应步长）的直觉；为什么 Adam + L2 正则不对劲，AdamW 的 Decoupled Weight Decay 改了哪一行代码；顺便算清显存里优化器状态占多少字节。
- **05.3　Learning Rate Schedule 与 Gradient Clipping**：Linear Warmup + Cosine Decay 的常见曲线；为什么要给梯度设 Global Norm 上限（防止单批脏数据把模型炸飞）。
- **05.4　训练、验证与 Overfitting**：区分 Training Loss 与 Validation Loss；先故意在一个 Batch 上过拟合验证代码没错，再看独立验证集上的泛化与 Checkpoint 保存。

- **动态交互设计**：【LR 曲线与梯度更新模拟器】拖动 Warmup 步数、Min LR 和 Weight Decay 观察学习率曲线变化，并在 2D Loss 地形上对比 SGD、Adam 与 AdamW 的下降轨迹。
- **核心参考**：[GPT-2 (2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)（[本地](../LLM/GPT/2019-02-14.%20GPT-2/paper.pdf)） · [Adam (2014)](https://arxiv.org/abs/1412.6980) · [AdamW (2017)](https://arxiv.org/abs/1711.05101)

<a id="ch-06"></a>
#### 06　文本生成入门：Sampling 策略与 KV Cache

**[阅读第 06 章正文 →](chapter-06.html)**

**核心问题**：模型训练好了，怎么让它一个词一个词地吐出流畅文本，还不用每步都重算一遍？

**章节导读**：训练时我们可以一次看完整句话并并行计算；推理时，模型只能先读完你的 Prompt，再把刚生成的词接回末尾、循环往下猜。这一章讲透两种采样控制技巧，并引出整个 LLM 推理优化的第一大主角——KV Cache。

- **06.1　Decoding 与 Sampling 策略**：Greedy（贪心）为什么容易复读机；Temperature 如何调节 Logits 分布的尖锐度；Top-k 与 Top-p (Nucleus Sampling) 怎么砍掉长尾胡话。
- **06.2　Prefill 与 Decode 两阶段**：读入整个 Prompt（Prefill，一次并行算完）和逐个吐出新 Token（Decode，每步串行算 1 个）在计算模式上的本质区别。
- **06.3　KV Cache：为什么不用重算历史**：因为 Causal Mask 的存在，旧 Token 的 K 和 V 永远不会随新 Token 改变；缓存下来后如何用显存换算力。
- **06.4　GPT-2 的零样本（Zero-shot）初现**：把翻译、摘要写成不同开头就能续写出来，为什么这一发现催生了后续的 GPT-3 路线。

- **动态交互设计**：【Temperature / Top-p 实时分布器】拖动 T、k、p 三个滑块，观察 10 个候选词的概率柱状图如何重排、哪些词被灰掉淘汰；切换步数对比“无 Cache”与“有 KV Cache”的重复计算量。
- **核心参考**：[GPT-2 (2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)（[本地](../LLM/GPT/2019-02-14.%20GPT-2/paper.pdf)） · [Top-p / Nucleus Sampling (2019)](https://arxiv.org/abs/1904.09751)

**本篇产出**：一台约 4 层 / 4 头 / 隐藏维度 128 的微型 PyTorch GPT-2，包含 Tokenizer、训练脚本、生成脚本，以及 Causal Mask 防泄漏与 KV Cache 等价性两项单元测试。

<a id="part-02"></a>
### 第 02 篇　现代 Transformer 架构升级（第 07–11 章）

**[阅读第 02 篇导读 →](part-02.html)**

> GPT-2 跑通了，但它诞生于 2019 年。当人们把模型放大到百亿参数、上下文拉长到数万 Token 时，旧架构里的几个零件立刻露出了短板。这一篇逐个拆换，带你走到 LLaMA、Mistral 与 DeepSeek-V2 确立的现代标准架构。

<a id="ch-07"></a>
#### 07　升级 Decoder Block：RMSNorm、SwiGLU 与 QK-Norm

**[阅读第 07 章正文 →](chapter-07.html)**

**核心问题**：为什么 LLaMA 之后，几乎所有开源大模型都放弃了 LayerNorm 和 GELU？

**章节导读**：如果你把 GPT-2 和 LLaMA 的源码并排打开，会发现整体骨架几乎没变，但归一化层和 FFN 全换了。这一章拆解 LLaMA 确立的现代 Decoder Block 配方——每个改动都很小，拼在一起却让效果、速度和稳定性全面提升。

- **07.1　从 LayerNorm 到 RMSNorm**：去掉“减均值”中心化步骤，只保留均方根缩放；数学上为什么效果不掉，工程上怎么省掉一次归约和显存读写。
- **07.2　从 GELU 到 SwiGLU**：门控线性单元 GLU 的三矩阵投影结构；亲手推导为什么中间宽度要从 4d 缩到 8/3 d（并对齐到 128/256 的倍数）才能保证参数量公平。
- **07.3　去掉 Bias 与并行残差分支**：现代模型为何普遍去掉线性层里的 bias；PaLM 的并行 Attention + FFN 为什么流行过又大多回到串行。
- **07.4　QK-Norm 与 Logit Soft-Capping**：在 Q 和 K 做点积前各自加一层 RMSNorm（Qwen3、Gemma 等广泛采用），为什么能提前掐灭深层 Attention Logit 爆炸。

- **动态交互设计**：【GPT-2 vs LLaMA Block 对比开关】勾选/取消 RMSNorm、SwiGLU、No-Bias、QK-Norm，实时高亮代码差异与参数量变化，并验证 4d 与 8/3 d 三矩阵的 FLOPs 对齐。
- **核心参考**：[RMSNorm (2019)](https://arxiv.org/abs/1910.07467) · [GLU Variants / SwiGLU (2020)](https://arxiv.org/abs/2002.05202) · [LLaMA (2023)](https://arxiv.org/abs/2302.13971v1)（[本地](../LLM/Llama/2023-02-27.%20LLaMA/README.md)） · [PaLM (2022)](https://arxiv.org/abs/2204.02311) · [Gemma (2024)](https://arxiv.org/abs/2403.08295)（[本地](../LLM/Gemma/2024-03-13.%20Gemma/README.md)） · [Gemma 2 (2024)](https://arxiv.org/abs/2408.00118v3)（[本地](../LLM/Gemma/2024-07-31.%20Gemma%202/README.md)）

<a id="ch-08"></a>
#### 08　旋转位置编码 RoPE：用二维旋转表达相对距离

**[阅读第 08 章正文 →](chapter-08.html)**

**核心问题**：如何不用固定长度的位置表，还能让 Attention 只关心两个词“隔了多远”？

**章节导读**：GPT-2 的绝对位置表只有 1024 行，第 1025 个词根本没法编码，而且学不到“位置 5 和 6 的关系”等同于“位置 500 和 501 的关系”。RoPE (Rotary Position Embedding) 用一个极其漂亮的几何技巧——把向量两两配对旋转——同时解决了这两个问题。

- **08.1　绝对位置 vs 相对位置**：为什么“昨天我买了苹果”整体后移 10 个词，语义不该改变；早期相对位置偏置（如 ALiBi）的直观做法。
- **08.2　RoPE 的二维旋转推导**：把第 m 个位置的 Q 旋转 mθ，第 n 个位置的 K 旋转 nθ，点积展开后为什么只剩下 (m - n)θ。
- **08.3　多频率通道：像时钟的时针和分针**：低维高频像秒针（区分相邻 1–2 个词），高维低频像时针（感知数千词之外的距离）；base 频率（10000 → 500000+）意味着什么。
- **08.4　长距离外推为什么还是会崩？**：当 m - n 超过训练时的最大长度，未曾见过的旋转角度如何打乱 Attention 分数；顺带对比 ALiBi 的优缺点。

- **动态交互设计**：【2D 旋转时钟演示】分别拖动 Token m 和 Token n 的位置滑块，观察二维平面上 Q、K 向量旋转及其夹角（只取决于 m-n！），并切换高频/低频通道看衰减曲线。
- **核心参考**：[RoFormer / RoPE (2021)](https://arxiv.org/abs/2104.09864) · [ALiBi (2021)](https://arxiv.org/abs/2108.12409)

<a id="ch-09"></a>
#### 09　拉长 Context Window：如何让模型读懂超长文档？

**[阅读第 09 章正文 →](chapter-09.html)**

**核心问题**：明明训练时只看过 4K 长度，为什么用很少的算力就能扩到 128K 甚至 1M？

**章节导读**：直接用 128K 从头预训练太烧钱了。工业界的做法是先在短上下文训出强模型，再通过修改 RoPE 频率 + 少量长文继续训练来“扩窗”。但能把 10 万字塞进去，不代表模型真的用得上中间那句话。

- **09.1　Position Interpolation (PI)：整体压缩位置**：把 0..8192 线性挤进 0..4096；为什么“内插”比直接“外推”容易适应，但会损失高频局部分辨率。
- **09.2　ABF、NTK-Aware 与 YaRN**：“别去压高频秒针，只拉慢低频时针！”——分频调整（NTK-by-parts）的直觉，以及 YaRN 对 Attention 温度的补偿。
- **09.3　长文继续预训练的数据配方**：ABF (Adjusted Base Frequency) 如何配合长文上采样（Llama 3、Qwen2.5-1M）把窗口从 8K 逐步推到 128K / 1M。
- **09.4　名义长度 vs 有效长度**：Lost in the Middle（U 型准确率曲线）；为什么“大海捞针 (NIAH)”太简单，需要 RULER 的多针聚合、变量追踪来测真实有效长度。

- **动态交互设计**：【RoPE 频谱缩放滑块】切换目标扩展倍数（1× → 32×），对比原生外推、PI、NTK 与 YaRN 在不同维度频率上的波长变化，直观看到“高频保留、低频拉伸”。
- **核心参考**：[Position Interpolation (2023)](https://arxiv.org/abs/2306.15595) · [YaRN (2023)](https://arxiv.org/abs/2309.00071) · [Lost in the Middle (2023)](https://arxiv.org/abs/2307.03172) · [RULER (2024)](https://arxiv.org/abs/2404.06654) · [Qwen2.5-1M (2025)](https://arxiv.org/abs/2501.15383v1)（[本地](../LLM/Qwen/2025-01-26.%20Qwen2.5-1M/README.md)） · [Qwen Technical Report (2023)](https://arxiv.org/abs/2309.16609)（[本地](../LLM/Qwen/2023-09-28.%20Qwen/README.md)） · [Claude 3 Model Card (2024)](https://www.anthropic.com/news/claude-3-family)（[本地](../LLM/Claude/2024-03-04.%20Claude%203/README.md)）

<a id="ch-10"></a>
#### 10　给 KV Cache 瘦身：MQA、GQA 与 MLA

**[阅读第 10 章正文 →](chapter-10.html)** · [KV Cache 计算器](chapter-10.html#calculator) · [矩阵吸收单步推演](chapter-10.html#steps)

**核心问题**：为什么上下文一长、并发一高，GPU 算力明明很闲，生成速度却卡得要命？

**章节导读**：模型读完一份 32K Token 的合同，刚回答了一个“会”。为了接着写出依据，它还要把合同再读一遍吗？从第 6 章的 KV Cache 出发，算清一次 Decode 要搬多少数据，再比较 MHA、MQA、GQA 和 MLA 各自在缓存里留下了什么。

- **10.1　Memory-Bound：Decode 阶段的 Roofline 直觉**：亲手算一遍 Arithmetic Intensity（每搬运 1 字节做几次浮点运算）；为什么长 Prompt 的 Prefill 更容易受限于算力，而逐 Token 的 Decode 常受限于显存带宽。
- **10.2　MQA 与 GQA：少存几组 K、V**：MQA (Multi-Query Attention) 让所有 Q 头共用 1 组 KV，GQA (Grouped-Query Attention) 只在组内共享。看 Llama 3 的 32 个 Q 头怎样分成 8 组，以及如何用 Mean Pooling 和 Uptraining 转换 MHA 权重。
- **10.3　MLA (Multi-Head Latent Attention) 的核心思想**：DeepSeek-V2 不直接共享 K 和 V，而是共享一份低维表示。为什么 512 维的内容加上 64 维的位置分支，就能供 128 个头使用？
- **10.4　Matrix Absorption 与 Decoupled RoPE**：如何利用结合律把 W_UK 吸收到 Q 侧、W_UV 吸收到输出侧？为什么随位置变化的 RoPE 旋转让固定权重无法直接合并，单独的 64 维分支又如何解决这个问题？

- **动态交互设计**：【KV Cache 实时对比计算器】调节序列长度、Batch Size 与 GQA 组数，实时对比 MHA / GQA / MQA / MLA 的显存占用，并单步动画展示 MLA 矩阵吸收如何改写乘法括号。
- **核心参考**：[MQA (Shazeer, 2019)](https://arxiv.org/abs/1911.02150) · [GQA (2023)](https://arxiv.org/abs/2305.13245) · [DeepSeek-V2 (2024)](https://arxiv.org/abs/2405.04434v5)（[本地](../LLM/DeepSeek/2024-05-07.%20DeepSeek-V2/README.md)）

<a id="ch-11"></a>
#### 11　FlashAttention：数学完全等价，为什么能快好几倍？

**[阅读第 11 章正文 →](chapter-11.html)**

**核心问题**：一行公式都没近似，怎么就能把显存从 O(N²) 降到 O(N) 还跑得更快？

**章节导读**：标准 Attention 的慢，不是因为乘法太多，而是因为 GPU 反复把 N×N 的巨大注意力矩阵在慢速大显存（HBM）和极快小缓存（SRAM）之间倒腾。FlashAttention 是 IO-Aware 算法设计的教科书级范例，也是每个 LLM 工程师必懂的底层原理。

- **11.1　GPU 存储层级：HBM vs SRAM**：对比容量和带宽（例如几十 GB 慢 HBM vs 几十 MB 超快 SRAM）；为什么读写中间矩阵 P = Softmax(QK^T) 成了最大瓶颈。
- **11.2　Online Softmax：分块也能算精确值**：Softmax 的分母需要整行求和，还要减全局最大值防溢出。怎么在“只看到一半数据”时，用运行最大值 m 和缩放因子动态修正前面块的结果？
- **11.3　Tiling（分块）与前向融合**：把 Q、K、V 切成小块搬进 SRAM，在片上一次性做完乘法、Mask、Online Softmax 和加权求和，彻底不把 N×N 矩阵写回 HBM。
- **11.4　反向 Recomputation 与 FlashAttention-3 演进**：反向传播时宁可多算一遍 QK^T（只存轻量 logsumexp），也不愿存 N×N；简介 Hopper 架构上异步搬运与 FP8 重叠的 FlashAttention-3。

- **动态交互设计**：【分块 Online Softmax 手算器】把 6 个分数分成 3 块（故意把最大值放在最后一块！），逐步点击看旧分母和加权和如何乘上修正因子，最终与标准 Softmax 精确对齐。
- **核心参考**：[FlashAttention (2022)](https://arxiv.org/abs/2205.14135) · [Online Softmax (2018)](https://arxiv.org/abs/1805.02867) · [FlashAttention-3 (2024)](https://arxiv.org/abs/2407.08608)

**本篇产出**：一张从 GPT-2 到 LLaMA 与 DeepSeek-V2 的逐层升级对照表：精确标出每一项改动替换了哪段代码、能否直接复用旧权重、以及对显存与速度的实际影响。

<a id="part-03"></a>
### 第 03 篇　Scaling Laws 与预训练方法（第 12–16 章）

**[阅读第 03 篇导读 →](part-03.html)**

> 有了现代架构，接下来进入真金白银的预训练阶段。假如你手里有固定的一笔 GPU 算力，该训一个大而吃不饱的模型，还是小而吃得撑的模型？数据怎么洗？训练到一半 Loss 突然飙升怎么办？这一篇讲清现代 Base Model 的炼丹科学。

<a id="ch-12"></a>
#### 12　Scaling Laws：算力、参数与数据怎么分配最划算？

**[阅读第 12 章正文 →](chapter-12.html)**

**核心问题**：为什么 GPT-3 是 175B 训 300B Token，而现在的 8B 模型却要训 15T 以上？

**章节导读**：大模型能吸引全球投入千亿美元，很大程度上因为它的效果出奇地可预测：在双对数坐标下，Loss 随着参数量、数据量和算力呈平滑的幂律下降。这一章厘清 Scaling Laws 的演进，以及为什么业界后来主动“违背”了 Chinchilla 比例。

- **12.1　Kaplan Scaling Laws 与 GPT-3**：如何用 C ≈ 6ND 估算训练总 FLOPs；GPT-3 固定 300B Token 对比 125M 到 175B 时，为什么事后看 175B 严重“欠训练”？
- **12.2　Chinchilla Compute-Optimal 定律**：把 Loss 拆成不可约熵 + 参数项 + 数据项；固定训练算力时，参数量和数据量应同步等比放大，经验法则约 20 Tokens / Param。
- **12.3　Inference-Optimal 与 Over-training**：如果模型上线后要被调用几十亿次，推理成本远超训练成本！LLaMA、Llama 3、Qwen 为什么宁可多花训练算力，把小模型训到 1000+ Tokens / Param？
- **12.4　规模带来的涌现：ICL 与 Induction Heads**：GPT-3 展示的 In-Context Learning (ICL)：不改权重，只靠 Few-shot 示例就能做新任务；机制可解释性发现的 Induction Heads（两层注意力头配合实现复制）提供了直观窗口。

- **动态交互设计**：【6ND 与 Tokens/Param 试算器】切换 GPT-3 八组经典尺寸，或自由拖动参数量 N 和数据量 D，即时对比 Chinchilla 20:1 基准线与总训练 FLOPs。
- **核心参考**：[Scaling Laws (Kaplan et al., 2020)](https://arxiv.org/abs/2001.08361) · [GPT-3 (2020)](https://arxiv.org/abs/2005.14165v4)（[本地](../LLM/GPT/2020-05-28.%20GPT-3/README.md)） · [Chinchilla (2022)](https://arxiv.org/abs/2203.15556) · [DeepSeek LLM (2024)](https://arxiv.org/abs/2401.02954v1)（[本地](../LLM/DeepSeek/2024-01-05.%20DeepSeek%20LLM/README.md)） · [Induction Heads (Olsson et al., 2022)](https://arxiv.org/abs/2209.11895) · [GPT-4 Technical Report (2023)](https://arxiv.org/abs/2303.08774)（[本地](../LLM/GPT/2023-03-15.%20GPT-4/README.md)）

<a id="ch-13"></a>
#### 13　预训练数据工程：高质量语料是怎么炼成的？

**[阅读第 13 章正文 →](chapter-13.html)**

**核心问题**：同样训 10 万亿 Token，为什么有的模型聪明得多？

**章节导读**：有一句圈内共识：“Garbage in, garbage out。”在架构高度趋同之后，拉开源模型差距的最大变量往往是数据。这一章揭开万亿级语料清洗、去重和配比的流水线，看“100 篇读 100 遍”和“1 万篇各读 1 遍”差在哪里。

- **13.1　网页抓取、提取与过滤（FineWeb / DCLM）**：从 Common Crawl 到干净文本：HTML 解析、语言识别、启发式规则（重复率、标点比例），以及用模型打分筛选教育类语料（如 FineWeb-Edu、DCLM fastText 分类器）。
- **13.2　多层级去重与数据重复的代价**：Exact Dedup（URL / 哈希）、MinHash LSH 模糊去重、语义去重；重复数据不仅浪费算力，还会诱发背诵（Memorization）甚至过拟合。
- **13.3　Domain Mixing：领域配比的艺术**：网页、书籍、代码、数学、论文怎么搭？为什么哪怕你不做编程，多混高质量代码也能提升通用逻辑推理？简介 DoReMi 等用代理模型自动找配比的方法。
- **13.4　Tokenizer 压缩率与多语公平性**：同一段中文在不同词表下占多少 Token；为什么直接比较两个不同词表模型的 Perplexity 不公平，需要折算成 Bits-Per-Byte (BPB)。

- **动态交互设计**：【语料漏斗与 BPB 换算器】可视化展示从 100% 原始网页经规则过滤、去重、质量打分后仅剩 ~10% 的漏斗图；输入同一段话在两个词表下的 Token 数与 Loss，自动换算公平的 BPB。
- **核心参考**：[FineWeb (2024)](https://arxiv.org/abs/2406.17557) · [DataComp-LM / DCLM (2024)](https://arxiv.org/abs/2406.11794) · [DoReMi (2023)](https://arxiv.org/abs/2305.10429) · [Qwen2 (2024)](https://arxiv.org/abs/2407.10671v4)（[本地](../LLM/Qwen/2024-07-15.%20Qwen2/README.md)） · [Llama 3 / 3.1 (2024)](https://arxiv.org/abs/2407.21783v3)（[本地](../LLM/Llama/2024-07-31.%20Llama%203%20and%203.1/README.md)） · [Qwen Technical Report (2023)](https://arxiv.org/abs/2309.16609)（[本地](../LLM/Qwen/2023-09-28.%20Qwen/README.md)） · [Mistral NeMo (2024)](https://mistral.ai/news/mistral-nemo/)（[本地](../LLM/Mistral/2024-07-18.%20Mistral%20NeMo/README.md)）

<a id="ch-14"></a>
#### 14　预训练配方演进：从 Next-Token Prediction 到 Mid-training

**[阅读第 14 章正文 →](chapter-14.html)**

**核心问题**：为什么现代大模型不再一成不变地训到底，而是分成 Pre-training、Annealing 和 Mid-training？

**章节导读**：早期 GPT-2/3 只有一个阶段：把所有数据混在一起用同一套学习率训完。到了 2024–2026，几乎所有主流模型都采用了“粗粮打底 → 精粮退火 → 中期专项强化”的多阶段配方，还悄悄加入了 MTP 和知识蒸馏等更密集的监督信号。

- **14.1　训练目标的变体：NTP、GLM 与 FIM**：标准 Next-Token Prediction (NTP) vs GLM 的自回归空白填充（2D 位置编码）vs 代码模型必用的 Fill-in-the-Middle (FIM)——如何只改样本排列就让模型看懂上下文右侧。
- **14.2　MTP (Multi-Token Prediction) 作为预训练信号**：DeepSeek-V3 等模型在训练时同时预测未来 1–2 个 Token：为什么能逼模型提前规划表征、提升数据效率？（推理时如何用 MTP 加速，留到第 42 章展开。）
- **14.3　WSD 与 Mid-training（中期训练 / 退火）**：Cosine 衰减的痛点：你必须一开始就猜准总步数。Warmup-Stable-Decay (WSD) 如何让你随时分叉；在末尾 Decay 阶段混入高纯度数学/代码/合成数据（Annealing）和长上下文数据（Mid-training，如 Llama 3、GLM-4.5、MiMo）。
- **14.4　预训练阶段的小模型蒸馏**：Gemma 2 的做法：小模型不再只看 0/1 硬标签（One-Hot），而是直接模仿大模型教师输出的完整概率分布（Soft Logits），为什么信息量高出几个数量级？

- **动态交互设计**：【多阶段训练时间线】对比 2020 年“单段 Cosine”与 2025 年“WSD + Annealing + Long-Context Mid-training”的数据配比堆叠图与学习率曲线，点击阶段查看数据成分切换。
- **核心参考**：[GLM (2021)](https://arxiv.org/abs/2103.10360v2)（[本地](../LLM/GLM/2021-03-18.%20GLM/README.md)） · [MiniCPM / WSD (2024)](https://arxiv.org/abs/2404.06395) · [Gemma 2 (2024)](https://arxiv.org/abs/2408.00118v3)（[本地](../LLM/Gemma/2024-07-31.%20Gemma%202/README.md)） · [MiMo-7B (2025)](https://arxiv.org/abs/2505.07608v2)（[本地](../LLM/MiMo/2025-05-12.%20MiMo-7B/README.md)） · [GLM-4.5 (2025)](https://arxiv.org/abs/2508.06471v1)（[本地](../LLM/GLM/2025-08-08.%20GLM-4.5/README.md)） · [DeepSeek-V3 (2024)](https://arxiv.org/abs/2412.19437v2)（[本地](../LLM/DeepSeek/2024-12-27.%20DeepSeek-V3/README.md)）

<a id="ch-15"></a>
#### 15　训练稳定性实战：驯服 Loss Spike 与超参数迁移

**[阅读第 15 章正文 →](chapter-15.html)**

**核心问题**：为什么小模型怎么训都稳，一放大到千亿参数就动不动 Loss 飙升、梯度变 NaN？

**章节导读**：在千卡集群上跑三个月，最噩梦的事莫过于第 60 天 Loss 突然竖起一根大尖刺（Loss Spike），然后整炉模型废掉。这一章总结 OPT、GLM-130B 到现代前沿模型踩过的血泪坑，以及如何用 μP 在小模型上调好超参、直接搬到大模型。

- **15.1　FP16 vs BF16：数值精度里的暗礁**：对比指数位和尾数位：FP16 只有 5 位指数（极易上溢 >65504 变 NaN），BF16 保留 8 位指数与 FP32 相同动态范围；为什么 BF16 彻底接管了大模型训练。
- **15.2　Loss Spike 的常见元凶与急救手段**：GLM-130B 的 Embedding 梯度缩小、OPT 的日志回滚与跳过脏 Batch；Attention Logit 爆炸与 z-loss（ST-MoE / PaLM 约束 Softmax 归一化常数 log Z 不要漂移）。
- **15.3　监控面板与排查思路**：按层记录 Activation Norm、Gradient Norm、Max Attention Logit、Adam 二阶矩：如何在 Loss 炸掉之前提前嗅出数值异常，区分硬件静默错误与算法发散。
- **15.4　μP (Maximal Update Parametrization) 超参数迁移**：大模型训一次太贵，根本试不起学习率。μP 通过按宽度缩放初始化与各层学习率，让 40M 小模型上找到的最优 LR 直接零样本迁移到百亿模型。

- **动态交互设计**：【浮点精度位宽透视图】直观对比 FP32 / BF16 / FP16 / FP8 的符号位、指数位、尾数位布局，输入任意数字查看它在不同精度下的表示范围、舍入误差与何时会溢出。
- **核心参考**：[BF16 Study (2019)](https://arxiv.org/abs/1905.12322) · [GLM-130B (2022)](https://arxiv.org/abs/2210.02414v2)（[本地](../LLM/GLM/2022-10-05.%20GLM-130B/README.md)） · [OPT (2022)](https://arxiv.org/abs/2205.01068) · [ST-MoE (2022)](https://arxiv.org/abs/2202.08906) · [μP (Yang et al., 2022)](https://arxiv.org/abs/2203.03466)

<a id="ch-16"></a>
#### 16　超越 AdamW：矩阵级优化器 Muon 与 MuonClip

**[阅读第 16 章正文 →](chapter-16.html)**

**核心问题**：统治深度学习十年的 AdamW，为什么在 2025–2026 开始被 Muon 挑战？

**章节导读**：AdamW 把一个权重矩阵拆成几百万个彼此独立的数字，各自算各自的步长，完全忽略了“它本质上是一个线性变换矩阵”。Muon 从矩阵几何出发，用极快的多项式迭代把更新方向近似正交化，在 Kimi K2、Kimi K3 和 DeepSeek-V4 上展现出显著的样本效率优势。

- **16.1　AdamW 的盲区与 Muon 的直觉**：为什么梯度矩阵的奇异值往往极度不均匀（少数大方向主导更新，大量弱方向学得很慢）？把动量矩阵变成“最接近的正交矩阵”为什么能均衡利用每个方向？
- **16.2　Newton-Schulz 迭代：不用 SVD 也能正交化**：精确 SVD 太慢了；Muon 如何用几步纯矩阵乘法（Newton-Schulz / The Polar Express）在 GPU Tensor Core 上高效逼近，计算开销几乎可以忽略。
- **16.3　MuonClip / QK-Clip：驯服大模型里的 Logit 爆炸**：Kimi K2 把 Muon 扩到万亿参数时踩到的坑：Max Attention Logit 失控飙升。MuonClip 如何在触发阈值时直接温和缩放 Q、K 投影权重（同时保持点积不变形）。
- **16.4　工程细节：形状缩放、Per-Head Muon 与切换**：矩阵长宽比与 Weight Decay 的匹配（Embedding/LM Head 仍用 AdamW）；Kimi K3 的 Per-Head Muon 细粒度切分；DeepSeek-V4 采用 Muon 的实践；预训练与后训练之间能否切换优化器。

- **动态交互设计**：【奇异值对比图】展示同一个随机梯度矩阵经 AdamW（逐元素缩放）与 Muon（Newton-Schulz 近似正交化）更新后的奇异值谱对比，直观看到弱方向如何被“拉平放大”。
- **核心参考**：[Muon / Moonlight (2025)](https://arxiv.org/abs/2502.16982) · [Kimi K2 (2025)](https://arxiv.org/abs/2507.20534v2)（[本地](../LLM/Kimi/2025-07-28.%20Kimi%20K2/README.md)） · [The Polar Express (2025)](https://arxiv.org/abs/2505.16932) · [DeepSeek-V4 (2026)](https://arxiv.org/abs/2606.19348v1)（[本地](../LLM/DeepSeek/2026-04-26.%20DeepSeek-V4/README.md)） · [Kimi K3 (2026)](https://arxiv.org/abs/2607.24653v2)（[本地](../LLM/Kimi/2026-07-27.%20Kimi%20K3/README.md)） · [Adam to Muon Switching (2026)](https://arxiv.org/abs/2605.10468)

**本篇产出**：一份固定计算预算的预训练设计方案模板：能根据 6ND 估算参数与 Token 配比、列出数据配比与 WSD 学习率阶段，并给出监控 Loss Spike 的核心指标清单。

<a id="part-04"></a>
### 第 04 篇　MoE 与超大规模训练系统（第 17–21 章）

**[阅读第 04 篇导读 →](part-04.html)**

> 在 Dense 模型里，参数翻倍意味着每次前向计算也要翻倍，很快就会撞上算力和成本的天花板。这一篇先看 MoE (Mixture-of-Experts) 如何实现“容量超大、每次只激活一小撮”，再拆解如何把万亿参数拆到成千上万张 GPU 上用 FP8 高效跑起来。

<a id="ch-17"></a>
#### 17　MoE 架构演进：让模型学会“术业有专攻”

**[阅读第 17 章正文 →](chapter-17.html)**

**核心问题**：为什么现在的旗舰模型动辄总参数上万亿，每个 Token 实际只算几十 B？

**章节导读**：如果把 FFN 比作一家公司的全科员工，Dense 模型是每次来一个问题，全公司 1000 人一起开会；MoE 则是前台加一个 Router（路由器），根据问题特点只叫 2–8 个最对口的专家进会议室。模型脑容量暴增，单次计算成本却几乎不变。

- **17.1　稀疏门控 MoE 的基本结构**：用一组独立的专家 FFN + 一个轻量线性 Router 替换普通 FFN；分清总参数（决定显存和容量）与激活参数（决定 FLOPs 和速度）。
- **17.2　从 Switch Transformer 到 Mixtral**：Switch Transformer 的 Top-1 单专家路由与 Mixtral 8×7B 的 Top-2 路由（为什么 8×7B 总参数不是 56B，而是约 46.7B？——Attention 和 Embedding 是共享的！）。
- **17.3　DeepSeekMoE：细粒度拆分 + Shared Expert**：与其用 8 个大专家选 2 个，不如拆成 64/256 个小专家选 8 个（组合空间暴增、特化更强），再抽出 1–2 个永远激活的 Shared Expert 承接通用语法知识，避免所有专家重复学同一件事。
- **17.4　LatentMoE：把专家搬进更窄的潜空间**：2026 前沿演进：专家越切越细（如 Kimi K3 的 896 选 16），跨卡通信和显存读写就越重。Stable LatentMoE 先把 Token 降维到潜空间再路由进专家、算完再升维，同时配合归一化与 SiTU-GLU 稳住极端稀疏下的激活。

- **动态交互设计**：【MoE 路由模拟器】把 8 个不同词性的 Token 送入 Router，切换 Mixtral (8 选 2)、DeepSeekMoE (细粒度 + 共享专家) 与 LatentMoE，动态统计总参数、激活参数与每个专家收到的 Token 数。
- **核心参考**：[Switch Transformer (2021)](https://arxiv.org/abs/2101.03961) · [Mixtral 8x7B (2024)](https://arxiv.org/abs/2401.04088v1)（[本地](../LLM/Mistral/2024-01-08.%20Mixtral%208x7B/README.md)） · [DeepSeekMoE (2024)](https://arxiv.org/abs/2401.06066v1)（[本地](../LLM/DeepSeek/2024-01-11.%20DeepSeekMoE/README.md)） · [DeepSeek-V2 (2024)](https://arxiv.org/abs/2405.04434v5)（[本地](../LLM/DeepSeek/2024-05-07.%20DeepSeek-V2/README.md)） · [LatentMoE (2026)](https://arxiv.org/abs/2601.18089) · [Kimi K3 (2026)](https://arxiv.org/abs/2607.24653v2)（[本地](../LLM/Kimi/2026-07-27.%20Kimi%20K3/README.md)） · [Qwen1.5-MoE (2024)](https://qwenlm.github.io/blog/qwen-moe/)（[本地](../LLM/Qwen/2024-03-28.%20Qwen1.5-MoE/README.md)） · [Hunyuan-A13B (2025)](https://arxiv.org/abs/2609.27284)（[本地](../LLM/Hunyuan/2025-06-26.%20Hunyuan-A13B/README.md)）

<a id="ch-18"></a>
#### 18　MoE 负载均衡：解决专家“冷热不均”与路由塌缩

**[阅读第 18 章正文 →](chapter-18.html)**

**核心问题**：如果所有 Token 都挤去找同一个“卷王专家”，其他专家在旁边摸鱼怎么办？

**章节导读**：MoE 训练最经典的麻烦叫 Routing Collapse（路由塌缩）：某个专家一开始稍微好用一点，Router 就把更多 Token 塞给它，它被喂得越来越强，最后 90% 的流量全压在一张 GPU 上，其他卡全部干等。如何既均衡又不逼着专家“干外行活”，是一门精细的平衡术。

- **18.1　Capacity Factor 与 Token Dropping**：给每个专家设容量上限：超出的 Token 要么直接丢弃走残差（损失信息），要么用 Drop-less / 动态块稀疏（MegaBlocks）硬算。
- **18.2　Auxiliary Loss 的代价**：传统的辅助均衡损失把“负载均匀”塞进总 Loss，强行拉偏 Router 的梯度；系数 α 太小均衡不住，太大又会迫使数学 Token 被分给文学专家，拖累模型质量。
- **18.3　DeepSeek-V3 的 Auxiliary-Loss-Free 策略**：绝妙解耦：选 Top-k 时给每个专家加上一个动态偏置 b_i（过载就减一点、空闲就加一点），但加权求和时依然用原始分数！零额外梯度干扰，只保留极弱的序列级防塌缩约束。
- **18.4　Kimi K3 的 Quantile Balancing 与专家学习率**：当专家数飙到 896 个时，固定步长偏置容易震荡；Kimi K3 如何用分位数估计精确校准热/冷专家；顺带看 Hunyuan-Large 为不同访问频率的专家分配专属学习率的思路。

- **动态交互设计**：【热点制造机】拖动“流量偏斜度”滑块制造 1 个热门专家和 3 个冷门专家，观察 Capacity Factor 溢出比例，并单步运行 V3 动态偏置更新看负载如何自动拉平。
- **核心参考**：[ST-MoE (2022)](https://arxiv.org/abs/2202.08906) · [Auxiliary-Loss-Free Balancing (2024)](https://arxiv.org/abs/2408.15664) · [MegaBlocks (2022)](https://arxiv.org/abs/2211.15841) · [DeepSeek-V3 (2024)](https://arxiv.org/abs/2412.19437v2)（[本地](../LLM/DeepSeek/2024-12-27.%20DeepSeek-V3/README.md)） · [Hunyuan-Large (2024)](https://arxiv.org/abs/2411.02265v3)（[本地](../LLM/Hunyuan/2024-11-04.%20Hunyuan-Large/README.md)） · [Kimi K3 (2026)](https://arxiv.org/abs/2607.24653v2)（[本地](../LLM/Kimi/2026-07-27.%20Kimi%20K3/README.md)）

<a id="ch-19"></a>
#### 19　分布式并行训练：把一个大模型拆到千张 GPU 上

**[阅读第 19 章正文 →](chapter-19.html)**

**核心问题**：一个 70B 模型光 FP32 权重 + 梯度 + AdamW 状态就要 1TB 以上，单卡 80GB 怎么装？

**章节导读**：先算清单卡显存账，再决定怎么切。分布式并行其实就围绕三个动作：切数据、切模型、切状态。只要用“4 张卡放一个矩阵”的简单模型理解了四种通信原语（All-Reduce / All-Gather / Reduce-Scatter / All-to-All），5D 并行就再也不吓人了。

- **19.1　显存账本：权重、梯度、优化器与激活**：以混合精度 AdamW 为例，精确拆出每参数约 16–18 字节静态占用，以及为什么长序列时 Activation 显存才是真正的大头；Selective Activation Checkpointing（用重算换显存）。
- **19.2　DP 与 ZeRO / FSDP**：Data Parallelism 每卡存全量副本；ZeRO Stage 1/2/3 如何依次把优化器状态、梯度、权重切分到各卡，用 All-Gather 和 Reduce-Scatter 换取显存线性下降。
- **19.3　TP（张量并行）与 PP（流水线并行）**：Megatron-LM 如何对 FFN/Attention 按列切再按行切，让一个 Block 只需两次 All-Reduce；PP 按层切卡带来的“流水线气泡（Bubble）”与 1F1B 调度。
- **19.4　CP（上下文并行）与 EP（专家并行）**：超长序列怎么切？Ring Attention / Context Parallelism 按序列维分卡；MoE 专用的 Expert Parallelism 把不同专家放到不同卡，以及它引发的 All-to-All 全局洗牌通信。

- **动态交互设计**：【单卡显存拆解器】输入模型参数量、GPU 数量、ZeRO Stage 与 TP/PP/DP/EP 切分方式，实时堆叠显示每张卡上的静态状态显存与是否超出 80GB HBM 红线。
- **核心参考**：[ZeRO (2019)](https://arxiv.org/abs/1910.02054) · [Megatron-LM (2019)](https://arxiv.org/abs/1909.08053) · [Megatron-LM 3D Parallelism (2021)](https://arxiv.org/abs/2104.04473) · [Ring Attention (2023)](https://arxiv.org/abs/2310.01889) · [Selective Activation Recomputation (2022)](https://arxiv.org/abs/2205.05198)

<a id="ch-20"></a>
#### 20　计算与通信重叠：DualPipe 与大规模流水线调度

**[阅读第 20 章正文 →](chapter-20.html)**

**核心问题**：为什么 MoE 跨节点跑 EP 时，GPU 经常一半时间都在发呆等网卡？

**章节导读**：卡越堆越多，真正决定训练速度的往往不再是算力，而是通信。谁能把“网卡传数据”的时间严丝合缝地藏进“GPU 做矩阵乘法”的缝隙里，谁就能把集群利用率翻倍。这一章拆解 DeepSeek-V3 令人拍案叫绝的 DualPipe 与 Zero-Bubble 调度。

- **20.1　MoE 的 All-to-All 通信瓶颈与节点受限路由**：NVLink（机内超快）和 InfiniBand（跨机较慢）的带宽鸿沟；DeepSeek-V2/V3 的 Node-Limited Routing 如何限制每个 Token 最多发往 M 个节点，从算法层面砍掉跨机流量。
- **20.2　把反向传播拆成 B_x 和 B_w（Zero Bubble）**：反向传播包含两件事：算传给上一层的输入梯度 dX（有依赖，必须立刻算），和算本层权重梯度 dW（无下游依赖，可以往后拖！）。用 dW 填满流水线气泡。
- **20.3　DualPipe 双向流水线**：DeepSeek-V3 从流水线两端同时喂入 Micro-batch，把一个方向的前向/反向计算和另一个方向的 All-to-All Dispatch/Combine 精确重叠，在跨节点 EP 下几乎“免费”隐藏通信。
- **20.4　系统与算子协同的细节**：为什么 DualPipe 需要留一部分 SM（流多处理器）专门当“通信搬运工”；以及 2026 年动态负载均衡（如 UltraEP）如何进一步消除最慢卡（Straggler）拖后腿。

- **动态交互设计**：【流水线甘特图对比】对比传统 GPipe、1F1B、Zero-Bubble 与 DualPipe 在 4 台设备上的时间线动画，高亮气泡占比与通信被计算覆盖的区间。
- **核心参考**：[GPipe (2018)](https://arxiv.org/abs/1811.06965) · [Zero Bubble Pipeline Parallelism (2024)](https://arxiv.org/abs/2401.10241) · [DeepSeek-V3 (2024)](https://arxiv.org/abs/2412.19437v2)（[本地](../LLM/DeepSeek/2024-12-27.%20DeepSeek-V3/README.md)） · [DeepSeek-V4 (2026)](https://arxiv.org/abs/2606.19348v1)（[本地](../LLM/DeepSeek/2026-04-26.%20DeepSeek-V4/README.md)） · [UltraEP (2026)](https://arxiv.org/abs/2606.04101)

<a id="ch-21"></a>
#### 21　FP8 混合精度训练：如何省下一半算力却不掉点？

**[阅读第 21 章正文 →](chapter-21.html)**

**核心问题**：8 个比特只能表示 256 个不同的数，怎么可能用来训练 671B 的大模型？

**章节导读**：从 BF16 降到 FP8，Tensor Core 理论吞吐直接翻倍，通信和显存占用几乎减半。但 8 比特的动态范围极窄，只要张量里混进一个离群异常值（Outlier），整块矩阵的精度就会被挤崩。DeepSeek-V3 是首个公开用原生 FP8 训出顶流万亿级模型的蓝本。

- **21.1　FP8 格式：E4M3 vs E5M2**：4 位指数 3 位尾数（精度高、范围小，最大 448，适合权重与前向激活）vs 5 位指数 2 位尾数（范围大、精度低，适合梯度）。
- **21.2　Fine-Grained Quantization：为什么逐张量缩放不行？**：离群值如何毁掉 Per-Tensor Scaling；DeepSeek-V3 的 1×128 Tile（激活）与 128×128 Block（权重）细粒度在线缩放，把异常值的影响关进小格子里。
- **21.3　高精度累加与“不可量化”的保留项**：硬件底层坑：Hopper Tensor Core 上 FP8 MMA 的累加器实际精度只有约 14 位！如何每算 128 个元素就搬到 CUDA Core 用 FP32 累加；Embedding、LM Head、Router、Norm、Master Weights 必须留在 BF16/FP32。
- **21.4　低精度通信与 Batch-Invariant Kernel**：把 FP8 量化直接顺手用于 All-to-All Dispatch；以及为什么低精度下不同 Batch Size 的浮点累加顺序会导致微弱差异（为后面 RL 训练/推理一致性埋下伏笔）。

- **动态交互设计**：【离群值挤压实验】在一组 16 个正常小数字里点击插入一个 100 倍的离群值，对比 Per-Tensor 缩放（所有小数字全归零！）和 4 元素分组缩放的量化重构误差。
- **核心参考**：[DeepSeek-V3 (2024)](https://arxiv.org/abs/2412.19437v2)（[本地](../LLM/DeepSeek/2024-12-27.%20DeepSeek-V3/README.md)） · [FP8-LM / Trillion-Token FP8 (2024)](https://arxiv.org/abs/2409.12517) · [DeepSeek-V4 (2026)](https://arxiv.org/abs/2606.19348v1)（[本地](../LLM/DeepSeek/2026-04-26.%20DeepSeek-V4/README.md)）

**本篇产出**：一张 DeepSeek-V3 级别的分布式训练步剖析图：算清单卡显存分布、标出 TP/PP/DP/EP 通信边界，以及 DualPipe 与 FP8 分别把瓶颈搬去了哪里。

<a id="part-05"></a>
### 第 05 篇　突破长序列：线性、稀疏与混合 Attention（第 22–26 章）

**[阅读第 05 篇导读 →](part-05.html)**

> 哪怕用上了 FlashAttention 和 MLA，标准 Attention 的计算量依然是 O(N²)。当用户丢进整个代码仓库，或 Agent 连续跑了几百轮工具调用，上下文来到 1M Token 时，O(N²) 彻底扛不住了。这一篇沿着“切窗口 → 压状态 → 动态查 → 分层压”四步，看 2023–2026 的超长序列大战。

<a id="ch-22"></a>
#### 22　Sliding Window 与 Attention Sink：只看最近的局部窗口够吗？

**[阅读第 22 章正文 →](chapter-22.html)**

**核心问题**：如果每个词只看前面最近的 4096 个词，远处的信息会彻底丢失吗？

**章节导读**：打破 O(N²) 最朴素的想法就是“少看点”：既然语言具有很强的局部性，那就只留一个固定宽度的滑动窗口（Sliding Window Attention, SWA）。但工程上直接丢掉窗口外最早的 Token，模型竟然会瞬间崩掉——原因非常反直觉。

- **22.1　Sliding Window Attention (SWA) 与感受野叠加**：Mistral 7B 的做法：每层只看 W 个邻居，通过层层叠加，第 L 层的理论感受野可以扩大到 L×W（就像 CNN）；KV Cache 变成固定大小的环形缓冲区（Rolling Buffer）。
- **22.2　Attention Sink 现象：为什么要留住开头几个词？**：Softmax 强迫所有权重加起来必须等于 1。当模型当前不需要关注任何前文时，它会把多余的注意力全倒进第 1 个 Token（哪怕只是一个句号或 <bos>）。StreamingLLM 如何靠“4 个 Sink + 局部窗口”实现无限流式生成。
- **22.3　Hybrid SWA：局部层与全局层交替**：纯 SWA 依然难以精确抄出 10 万字前的一个密钥。Gemma 3 和 MiMo-V2-Flash 采取 5:1 交替比例（5 层极窄 SWA + 1 层全注意力，MiMo-V2-Flash 甚至把窗口压到 128 Token！），用极低成本保住远距回忆。

- **动态交互设计**：【窗口与感受野画板】拖动窗口宽度 W 和层数 L，实时画出每个位置在注意力矩阵里的带状可见区、跨层有效感受野，并切换“是否保留 Attention Sink”观察权重溢出。
- **核心参考**：[Mistral 7B (2023)](https://arxiv.org/abs/2310.06825v1)（[本地](../LLM/Mistral/2023-10-10.%20Mistral%207B/README.md)） · [StreamingLLM (2023)](https://arxiv.org/abs/2309.17453) · [Gemma 3 (2025)](https://arxiv.org/abs/2503.19786v1)（[本地](../LLM/Gemma/2025-03-25.%20Gemma%203/README.md)） · [MiMo-V2-Flash (2026)](https://arxiv.org/abs/2601.02780v2)（[本地](../LLM/MiMo/2026-01-06.%20MiMo-V2-Flash/README.md)）

<a id="ch-23"></a>
#### 23　SSM 与 Linear Attention：把历史压进固定大小的状态

**[阅读第 23 章正文 →](chapter-23.html)**

**核心问题**：能不能像 RNN 一样，不管前面读了 100 万字，脑子里永远只存一个固定大小的矩阵？

**章节导读**：Attention 像开卷考试，每次都要翻整本笔记；RNN 像闭卷考试，边读边把重点写进一张固定大小的草稿纸。老一代 RNN 之所以输给 Transformer，是因为训练时不能并行。SSM (State Space Model) 和 Linear Attention 用漂亮的数学重新夺回了并行训练能力。

- **23.1　Linear Attention：去掉 Softmax 换结合律**：标准 Attention 必须先算 (QK^T)V（O(N²d)）；去掉 Softmax 后，改算 Q(K^TV)（O(Nd²)）！其中 S_t = S_{t-1} + k_t v_t^T 就是一个固定大小 d×d 的累积状态矩阵。
- **23.2　Lightning Attention 与 Chunkwise 并行**：纯递推在训练时吃不满 GPU Tensor Core。MiniMax-01 的 Lightning Attention 如何把序列切块：块内用标准矩阵乘法并行，块间用递推传递状态，把理论 O(N) 变成真实的墙钟加速。
- **23.3　Mamba：Selective SSM 的选择性遗忘**：传统 SSM 的转移矩阵固定不变，分不清重点和废话；Mamba 让 B、C、Δ 随当前输入动态变化——遇到重点就写入、遇到废话就跳过，并给出 Mamba-2 的 State Space Duality (SSD) 统一视角（结构化矩阵乘法 = 递推）。
- **23.4　固定状态的天然天花板**：当你要在 10 万字里精确记下 500 个随机键值对（Associative Recall）时，固定大小的草稿纸总会被写满；为什么纯线性模型几乎都演变成了“线性 + 周期全注意力”的混合体。

- **动态交互设计**：【矩阵结合律与状态大小动画】切换 (QK^T)V 与 Q(K^TV) 演示张量维度如何从 [N, N] 消失；拉长序列长度 N，对比 Attention KV Cache 线性暴涨与线性状态矩阵纹丝不动。
- **核心参考**：[Transformers are RNNs (2020)](https://arxiv.org/abs/2006.16236) · [Lightning Attention-2 (2024)](https://arxiv.org/abs/2401.04658) · [MiniMax-01 (2025)](https://arxiv.org/abs/2501.08313v1)（[本地](../LLM/MiniMax/2025-01-14.%20MiniMax-01/README.md)） · [Mamba (2023)](https://arxiv.org/abs/2312.00752) · [Mamba-2 / SSD (2024)](https://arxiv.org/abs/2405.21060)

<a id="ch-24"></a>
#### 24　会“改写”的记忆：Gated DeltaNet 与 KDA

**[阅读第 24 章正文 →](chapter-24.html)**

**核心问题**：如果旧消息说“教室在 201”，新消息说“改到 302”，线性注意力为什么会把两个混成一团？

**章节导读**：上一章的 Linear Attention 只会做加法：S_new = S_old + k·v^T。当你给同一个键连续写入两个值，旧值根本擦不掉，取出来的是 201 和 302 的糊状叠加。Gated DeltaNet 和 Kimi Delta Attention (KDA) 引入了经典的 Delta Rule：写入前先读出旧值，只把差值写回去。

- **24.1　从加法累积到 Delta Rule（纠错写回）**：直观对比：S_t = S_{t-1} + β_t (v_t - S_{t-1} k_t) k_t^T。先用 k_t 查出自己现在记得什么，算出和新值 v_t 的误差，再精准擦旧写新。
- **24.2　Gated DeltaNet (GDN)：加上快速清屏门**：Delta Rule 擅长精准改写单条记录，但遇到话题彻底切换时擦除太慢；GDN 引入一个遗忘门 α_t，把“全局衰减遗忘”和“精准单键覆盖”结合起来（Qwen3-Next、Qwen3.8-Next 核心层）。
- **24.3　Kimi Delta Attention (KDA)：更细粒度的通道门控**：Kimi Linear 把标量门控升级为按通道/对角细粒度门控（并结合 DPLR 对角加低秩结构的硬件高效 Chunkwise 算法），首次在公平对比的短文、长文与 RL 场景全面追平甚至超越 Full Attention。
- **24.4　Hybrid 混合架构成为新主流**：3:1 经典比例（每 3 层 GDN/KDA 穿插 1 层全局 Attention，如 Qwen3-Next、Qwen3.8-Flash-Next、Kimi Linear/K3）：为什么哪怕只留 25% 的全局层，就能补齐精确复制的短板？

- **动态交互设计**：【键值对覆盖沙盒】向同一个 Key 连续写入 3 个不同 Value，实时对比“简单累加”“带衰减累加”与“Delta Rule 擦旧写新”读回结果的准确度与串扰误差。
- **核心参考**：[Parallelizing Linear Transformers / DeltaNet (2024)](https://arxiv.org/abs/2406.06484) · [Gated DeltaNet (2024)](https://arxiv.org/abs/2412.06464) · [Qwen3-Next (2025)](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct)（[本地](../LLM/Qwen/2025-09-11.%20Qwen3-Next/README.md)） · [Kimi Linear / KDA (2025)](https://arxiv.org/abs/2510.26692v2)（[本地](../LLM/Kimi/2025-10-30.%20Kimi%20Linear/README.md)）

<a id="ch-25"></a>
#### 25　Sparse Attention：给长上下文装上“搜索引擎”

**[阅读第 25 章正文 →](chapter-25.html)**

**核心问题**：不想把历史压成固定状态丢失细节，能不能保留原文，只在需要时挑出最相关的 5% 来细读？

**章节导读**：线性注意力赌的是“压缩”，稀疏注意力赌的是“检索”。2025–2026 年，DeepSeek、MiniMax、Qwen 等不约而同收敛到同一个两阶段范式：先用一个极轻量的 Indexer（索引器）粗略扫一遍历史，选出 Top-k 最相关的块或位置，再让主 Attention 只对这少数候选做精确计算。

- **25.1　两阶段稀疏的共同范式**：粗筛（Indexer 打分选 Top-k）→ 精读（只加载选中 KV 做精确 Attention）；加上强制保留的近期局部窗口与 Sink，防止漏掉眼前的上下文。
- **25.2　NSA、MoBA 与硬件友好的块级选择**：为什么随机挑散落的单个 Token 在 GPU 上跑得比全算还慢？（显存不连续、Tensor Core 吃不满。）Native Sparse Attention (NSA) 与 MoBA 如何把选择粒度对齐到硬件 Block。
- **25.3　DeepSeek-V3.2 的 DSA (DeepSeek Sparse Attention)**：超轻量级 Lightning Indexer 如何配合 MLA：先用稠密热身让索引器对齐主 Attention 分布（KL 蒸馏信号），再切换稀疏训练，大幅砍掉长文成本且几乎无损。
- **25.4　MiniMax-M3 的 MSA 与 Qwen3.8 的 QSA**：MSA 按 GQA 分组独立做块级稀疏，特别研究“KL 梯度只传给索引分支、不污染主干”与可学习 Attention Sink；QSA 在继续预训练阶段把 1/4 的全注意力层直接平滑替换成压缩索引微块稀疏。

- **动态交互设计**：【两阶段检索演示】在 64 个历史 Token 块中（藏着 2 块关键证据），拖动 Indexer 预算 Top-k，实时观察“粗筛热力图 → 选中块加载 → 精确 Attention 输出”，统计召回率与实际节省的计算量。
- **核心参考**：[Native Sparse Attention (2025)](https://arxiv.org/abs/2502.11089) · [MoBA (2025)](https://arxiv.org/abs/2502.13189) · [DeepSeek-V3.2-Exp (2025)](https://raw.githubusercontent.com/deepseek-ai/DeepSeek-V3.2-Exp/main/DeepSeek_V3_2.pdf)（[本地](../LLM/DeepSeek/2025-09-29.%20DeepSeek-V3.2-Exp/README.md)） · [DeepSeek-V3.2 / DSA (2025)](https://arxiv.org/abs/2512.02556v1)（[本地](../LLM/DeepSeek/2025-12-02.%20DeepSeek-V3.2/README.md)） · [MiniMax-M3 MSA (2026)](https://arxiv.org/abs/2606.13392v2)（[本地](../LLM/MiniMax/2026-06-11.%20MiniMax-M3%20-%20MSA%20Architecture%20Report/README.md)） · [Qwen3.8-Flash-Next (2026)](https://arxiv.org/abs/2608.30320v1)（[本地](../LLM/Qwen/2026-08-26.%20Qwen3.8-Flash-Next/README.md)）

<a id="ch-26"></a>
#### 26　极致 KV Cache 压缩：CSA、HCA 与跨层复用

**[阅读第 26 章正文 →](chapter-26.html)**

**核心问题**：哪怕只算 Top-k，100 万 Token 的 KV Cache 依然得存着占满显存——还能怎么压？

**章节导读**：DSA 解决了“算得多”的问题，但没完全解决“存得多”的问题：所有 100 万个原始 Token 的 KV 还是得躺在显存里等索引器来挑。2026 年的 DeepSeek-V4 和 V4.1-Flash 更进一步——先沿序列维度把相邻 Token 合并压缩，再让不同层之间直接共用同一份 KV 和索引！

- **26.1　DeepSeek-V4：CSA 与 HCA 的混合压缩**：CSA (Compressed Sparse Attention) 先把每 m 个连续 Token 的 KV 合并成 1 条，再做 DSA 稀疏筛选；HCA (Heavily Compressed Attention) 用大得多的压缩率 m' 合并后直接全读（不用稀疏），两种层交替配合局部滑窗，1M 上下文下 KV 相对 BF16 GQA-8 压到约 2%。
- **26.2　跨层复用思想：CLA 与 IndexCache**：相邻几层看的历史其实高度相似！先看 Cross-Layer Attention (CLA) 共用 KV，再看 IndexCache 只复用稀疏索引——各自省的是显存还是索引算力？
- **26.3　DeepSeek-V4.1-Flash 的 CSA2：Full / Reindex / Reuse**：把解码层静态分成三种模式：Full 层负责生成全局 KV 并建索引；Reindex 层复用前层 KV，只用自己的 Q 重新挑 Top-k；Reuse 层连 KV 和 Top-k 索引一起直接沿用。
- **26.4　叠加 FP4 KV Cache：压到每 Token 890 字节**：CSA2 跨层复用再叠上 FP4 量化，把 DeepSeek-V4.1-Flash 常驻 HBM 的全局 KV 压到 890 bytes/token（约为 V4-Flash 的 1/4）；同时牢记把常驻全局 KV 与局部 SWA / 临时状态分开核算。

- **动态交互设计**：【CSA2 层级复用图】点击一条 Full → Reindex → Reuse 的 6 层链路，高亮每一层哪些张量是“新建计算”、哪些是“指针复用”，并实时对比逐层 HBM 占用与 890 B/tok 的量级。
- **核心参考**：[DeepSeek-V4 (2026)](https://arxiv.org/abs/2606.19348v1)（[本地](../LLM/DeepSeek/2026-04-26.%20DeepSeek-V4/README.md)） · [Cross-Layer Attention (2024)](https://arxiv.org/abs/2405.12981) · [IndexCache (2026)](https://arxiv.org/abs/2603.12201) · [DeepSeek-V4.1-Flash (2026)](https://arxiv.org/abs/2609.19969v1)（[本地](../LLM/DeepSeek/2026-09-17.%20DeepSeek-V4.1-Flash/README.md)）

**本篇产出**：一张长上下文方案决策矩阵：横向对比 SWA、SSM/Linear、Delta Rule、Sparse Attention 与 CSA2 的复杂度、状态大小、精确回忆能力与硬件友好度。

<a id="part-06"></a>
### 第 06 篇　Post-Training 与偏好对齐（第 27–30 章）

**[阅读第 06 篇导读 →](part-06.html)**

> 预训练刚结束的 Base Model 像一个博览群书却不懂社交的怪才——你问它“法国首都是哪里？”，它可能会接着帮你出下一道题“2. 德国首都是哪里？”。这一篇我们通过 SFT、LoRA、RLHF/PPO 和 DPO，把它一步步驯化成真正听话、好用的助手。

<a id="ch-27"></a>
#### 27　指令微调 SFT：教模型学会对话与遵循指令

**[阅读第 27 章正文 →](chapter-27.html)**

**核心问题**：只是给几万条高质量问答，模型怎么突然就会聊天了？

**章节导读**：SFT (Supervised Fine-Tuning) 并没有改损失函数——依然是 Cross-Entropy Loss——它只是把训练数据换成了“用户提问 + 理想回答”的格式。真正关键的细节藏在 Loss Mask 和数据质量里。

- **27.1　Chat Template 与 Special Tokens**：用 <|system|>、<|user|>、<|assistant|>、<|eot|> 等特殊标记拼出多轮对话，让模型知道“谁在说话、该什么时候停嘴”。
- **27.2　Response-Only Loss Mask**：为什么只对 Assistant 生成的回答算 Loss，而把 User 提问和 System Prompt 的 Loss 屏蔽掉？（你不想让模型去学怎么生成用户的提问！）
- **27.3　FLAN 与 LIMA：泛化与“少而精”**：FLAN 证明在多任务指令上微调能激发零样本跨任务迁移；LIMA 的 Superficial Alignment 假设：知识大多在预训练就学完了，SFT 主要是教会模型“用哪种风格和格式调出知识”。
- **27.4　Rejection Sampling（拒绝采样）**：怎么低成本批量造高质量 SFT 数据？让模型对同一题采样 N 次，用评分器或人工筛出最好的一条，喂回去做下一轮微调（Llama 2/3 核心循环）。

- **动态交互设计**：【多轮对话 Loss Mask 标色器】展示一段 2 轮对话的原始 Token 序列，绿色高亮“参与算 Loss”的回答 Token，灰色标出被 Mask 掉的提示词与角色标记，点击查看 `<|eot|>` 为什么必须算 Loss。
- **核心参考**：[InstructGPT (2022)](https://arxiv.org/abs/2203.02155v1)（[本地](../LLM/GPT/2022-03-04.%20InstructGPT/README.md)） · [FLAN (2021)](https://arxiv.org/abs/2109.01652) · [LIMA (2023)](https://arxiv.org/abs/2305.11206) · [Llama 2 (2023)](https://arxiv.org/abs/2307.09288v2)（[本地](../LLM/Llama/2023-07-18.%20Llama%202/README.md)） · [Llama 3 / 3.1 (2024)](https://arxiv.org/abs/2407.21783v3)（[本地](../LLM/Llama/2024-07-31.%20Llama%203%20and%203.1/README.md)）

<a id="ch-28"></a>
#### 28　参数高效微调：LoRA 与 QLoRA 的原理与取舍

**[阅读第 28 章正文 →](chapter-28.html)**

**核心问题**：全量微调一个 70B 模型要几百 GB 显存，普通显卡能不能只改 1% 的参数？

**章节导读**：绝大多数团队买不起千卡集群。LoRA (Low-Rank Adaptation) 观察到一个惊人现象：微调时的权重变化量 ΔW 其实是“低秩”的——不需要改整个 d×d 大矩阵，冻结原权重，在旁边挂两个很窄的小矩阵就够了。

- **28.1　LoRA 原理：W_0 + (α/r) · BA**：A 用高斯初始化、B 用全零初始化（保证训练第 0 步 ΔW = 0，完全不破坏原模型）；推理时直接把 BA 加回 W_0，零额外推理延迟。
- **28.2　超参数实战：秩 r、α 与挂载位置**：r 选 8、16 还是 64？α/r 的缩放作用；为什么早年只挂 Q/V，后来发现把所有线性层（含 FFN）都挂上效果才逼近全量微调。
- **28.3　QLoRA：把基座压到 4-bit 再挂 LoRA**：NF4 (NormalFloat 4) 信息论最优量化数据类型、Double Quantization（连缩放因子也再量化一次）与 Paged Optimizers，实现单张 48GB 显卡微调 65B 模型。
- **28.4　LoRA vs 全量微调：什么时候不该省？**：格式对齐、垂直领域风格迁移用 LoRA 性价比极高；注入海量全新知识或复杂多阶段能力时，LoRA 的容量上限会显现。

- **动态交互设计**：【LoRA 参数与显存对比器】拖动基座维度 d、秩 r 和挂载层开关，实时算出可训练参数占比（如 0.4%），并对比全量 BF16、LoRA 与 QLoRA 三者的显存柱状图。
- **核心参考**：[LoRA (2021)](https://arxiv.org/abs/2106.09685) · [QLoRA (2023)](https://arxiv.org/abs/2305.14314)

<a id="ch-29"></a>
#### 29　人类偏好对齐：RLHF、Reward Model 与 PPO

**[阅读第 29 章正文 →](chapter-29.html)**

**核心问题**：两份回答在语法上都对，怎么教模型分清“哪一份更靠谱、更让人满意”？

**章节导读**：SFT 只能说“照我这样写”，却很难说清“这份回答比那份好在哪”。当 InstructGPT / ChatGPT 引入 RLHF (Reinforcement Learning from Human Feedback) 后，大模型开始从“模仿标准答案”转向“追求更高的人类偏好分数”。

- **29.1　Reward Model 与 Bradley-Terry 损失**：比起让人直接打 1–10 分（每个人标准不一），让人二选一“A 比 B 好”稳定得多；如何用成对比较数据训练一个输出标量分数的 Reward Model。
- **29.2　PPO 里的“四座大山”**：拆解标准 RLHF-PPO 同时挂在显存里的 4 个模型：Actor（正在训的策略）、Critic（估计状态价值的 Value Network）、Reference（冻结的 SFT 基线）、Reward（冻结的打分器）。
- **29.3　Clipped Surrogate Objective 与 KL Penalty**：概率比 r_t = π_new / π_old 和 [1-ε, 1+ε] 裁剪（防止一次步子迈太大把模型训歪）；KL Penalty 如何像一根橡皮筋把新模型拴在 Reference 附近。
- **29.4　Reward Hacking 与 Constitutional AI**：模型很快会学会“钻打分器空子”（比如疯狂写长文、堆奉承话刷高分）；Goodhart 定律演示；Anthropic 的 Constitutional AI 如何用原则 + AI 反馈（RLAIF）替代部分昂贵人工。

- **动态交互设计**：【PPO 裁剪函数绘图器】拖动 Advantage A（正/负）与裁剪阈值 ε，在坐标轴上实时看到概率比 r_t 超过边界后曲线如何被“削平”（梯度归零），以及 KL 惩罚项的拉力变化。
- **核心参考**：[InstructGPT (2022)](https://arxiv.org/abs/2203.02155v1)（[本地](../LLM/GPT/2022-03-04.%20InstructGPT/README.md)） · [PPO (2017)](https://arxiv.org/abs/1707.06347) · [Reward Model Overoptimization (2022)](https://arxiv.org/abs/2210.10760) · [Constitutional AI (2022)](https://arxiv.org/abs/2212.08073)

<a id="ch-30"></a>
#### 30　离线与在线偏好优化：DPO 及其分布偏移陷阱

**[阅读第 30 章正文 →](chapter-30.html)**

**核心问题**：PPO 要塞 4 个模型进显存太折腾了，能不能直接把偏好对变成一个简单 Loss？

**章节导读**：DPO (Direct Preference Optimization) 是后训练历史上最受欢迎的论文之一：它通过几行优雅的代数变换，证明你可以跳过训练 Reward Model，直接用好/坏回答的对数概率差来优化策略。但它也有一个新手必踩的隐蔽陷阱。

- **30.1　DPO 的推导直觉：从 KL-RL 到闭式解**：写出带 KL 约束的 RL 目标的理论最优解，反解出“隐式奖励” r(x,y) = β log(π(y|x)/π_ref(y|x))，代回 Bradley-Terry 损失——Reward Model 神奇地消失了！
- **30.2　为什么好/坏回答的概率会“一起下降”？**：DPO 的经典反例：只要坏回答概率掉得比好回答更快，DPO Loss 就会完美下降，但模型生成好回答的绝对概率也在掉，反而把概率质量挤给了标注者从未见过的怪异第三种回答。
- **30.3　离线（Off-Policy）的分布偏移**：DPO 用的偏好对是旧模型生成的静态数据；随着训练推进，新模型自己说的话已经和数据集越差越远，离线 Loss 下降不再等于真实生成胜率提升。
- **30.4　Iterative DPO 与 Online Sampling**：Llama 3、Qwen2.5 等工业界的解法：定期停下来让当前最新模型重新采样、重新打分，把静态离线 DPO 变成多轮准在线循环——自然过渡到下一篇真正的在线 RL。

- **动态交互设计**：【DPO 概率塌缩反例演示】给 3 个回答（好 / 坏 / 未知乱码）拖动概率，构造“好回答概率从 0.5 降到 0.2、坏回答从 0.4 降到 0.01”的场景，亲眼看 DPO 间距变大、Loss 变小，但模型实际最可能输出乱码！
- **核心参考**：[DPO (2023)](https://arxiv.org/abs/2305.18290) · [Llama 2 (2023)](https://arxiv.org/abs/2307.09288v2)（[本地](../LLM/Llama/2023-07-18.%20Llama%202/README.md)） · [Llama 3 / 3.1 (2024)](https://arxiv.org/abs/2407.21783v3)（[本地](../LLM/Llama/2024-07-31.%20Llama%203%20and%203.1/README.md)） · [Qwen2.5 (2024)](https://arxiv.org/abs/2412.15115v2)（[本地](../LLM/Qwen/2024-12-19.%20Qwen2.5/README.md)）

**本篇产出**：一条完整的 Post-Training 演化对比：同一组用户提问与回答，在 SFT、Reward Model、PPO、DPO 与 Online DPO 中分别长什么样、梯度从哪来、哪些坑会导致效果退化。

<a id="part-07"></a>
### 第 07 篇　深度推理、RLVR 与现代蒸馏（第 31–35 章）

**[阅读第 07 篇导读 →](part-07.html)**

> 这是 2024–2026 年大模型最激动人心的范式跃迁。过去我们靠人类教模型怎么答；现在，只要题目有客观对错（数学答案、代码单元测试），就可以用 RLVR (Reinforcement Learning with Verifiable Rewards) 让模型自己在试错中涌现出反思、验算与纠错能力。

<a id="ch-31"></a>
#### 31　CoT 与 Test-Time Compute：用推理时间换准确率

**[阅读第 31 章正文 →](chapter-31.html)**

**核心问题**：为什么把同一道数学题让模型“多写几步草稿”，哪怕不改权重准确率也会暴涨？

**章节导读**：Transformer 每生成一个 Token 只能做固定深度的计算，相当于“不许打草稿心算三位数乘法”。CoT (Chain-of-Thought) 把生成的中间文本当成了模型的外部草稿纸。这一章在不更新参数的前提下，先建立“用推理时算力换智力”的基线。

- **31.1　CoT：用 Token 长度换计算深度**：直觉理解：每个中间 Token 都给模型多一次前向传播和 Attention 读写草稿的机会；Zero-shot CoT 与 Few-shot CoT。
- **31.2　Self-Consistency（多数投票）与相关错误**：对同一题采样 N 条独立解法取出现最多的答案；反例：如果模型系统性地踩同一个坑，100 次投票只会把错误答案投得更稳。
- **31.3　PRM vs ORM 与 Verifier 重排**：ORM (Outcome Reward Model) 只看最终答案，PRM (Process Reward Model) 给每一步打分；Best-of-N、Majority Vote 与 Beam Search 各自的计算开销。
- **31.4　Test-Time Scaling Laws**：固定推理预算时，什么情况下该选“小模型多试几次 / 多想久一点”，什么情况下该直接换大模型？（简单题 vs 难题的不同最优策略。）

- **动态交互设计**：【推理预算分配器】固定总 Token 预算（例如 8,192），切换“1 次长推理 / 4 次中等采样投票 / 8 次短采样 + Verifier”，对比 pass@1、pass@k 覆盖率与最终准确率。
- **核心参考**：[Chain-of-Thought (2022)](https://arxiv.org/abs/2201.11903) · [Self-Consistency (2022)](https://arxiv.org/abs/2203.11171) · [Let's Verify Step by Step (2023)](https://arxiv.org/abs/2305.20050) · [Scaling Test-Time Compute (Snell et al., 2024)](https://arxiv.org/abs/2408.03314) · [OpenAI o1 (2024)](https://arxiv.org/abs/2412.16720v2)（[本地](../LLM/GPT/2024-12-21.%20OpenAI%20o1/README.md)） · [Gemini 2.5 Deep Think (2025)](https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-2-5-Deep-Think-Model-Card.pdf)（[本地](../LLM/Gemini/2025-08-01.%20Gemini%202.5%20Deep%20Think/README.md)）

<a id="ch-32"></a>
#### 32　RLVR 与 GRPO：DeepSeek-R1 是如何学会深度思考的？

**[阅读第 32 章正文 →](chapter-32.html)**

**核心问题**：没有人工写好的思考过程，模型是怎么自己学会“等等，我再检查一下”的？

**章节导读**：OpenAI o1 揭开了推理模型的大幕，而 DeepSeek-R1 把整套开源配方摊在了阳光下。核心突破有两个：用客观可验证的规则奖励（RLVR）取代容易被钻空子的 Reward Model；用 GRPO 砍掉昂贵的 Critic Network。

- **32.1　RLVR：告别 Reward Hacking**：数学题用符号比对判对错，代码题跑单元测试判通过——没有可被“奉承话”骗过的神经网络打分器，信号干净且能无限扩展。
- **32.2　GRPO (Group Relative Policy Optimization)**：PPO 里最占显存的 Critic Network 只是为了给 Advantage 提供一个基线；GRPO 对同一道题一次采样 G 条回答，直接用这组人的平均分和标准差当基线：A_i = (r_i - μ) / σ，省掉一整个大模型！
- **32.3　DeepSeek-R1-Zero vs DeepSeek-R1 四阶段配方**：R1-Zero 直接在 Base Model 上纯 RL，涌现出“Aha Moment”自我反思，但出现中英混杂、可读性差；R1 如何用“少量冷启动 SFT → 推理 RL → 拒绝采样 + 通用 SFT → 全场景 RL”做成完美产品。
- **32.4　RLVR 的能力边界争议**：RLVR 到底是教会了 Base Model 全新的推理知识，还是只是把原本隐藏在高 k 采样（pass@100）里的好路径搬到了第一名（pass@1）？

- **动态交互设计**：【GRPO 组内 Advantage 实时试算】点击 6 条采样回答的 ✅/❌ 状态，实时计算 μ、σ 与每条的 Advantage A_i；亲手点出“全对”或“全错”触发 σ=0 梯度消失警告！
- **核心参考**：[DeepSeekMath / GRPO (2024)](https://arxiv.org/abs/2402.03300) · [DeepSeek-R1 (2025)](https://arxiv.org/abs/2501.12948v2)（[本地](../LLM/DeepSeek/2025-01-22.%20DeepSeek-R1/README.md)） · [Kimi k1.5 (2025)](https://arxiv.org/abs/2501.12599v4)（[本地](../LLM/Kimi/2025-01-22.%20Kimi%20k1.5/README.md)） · [QwQ-32B (2025)](https://qwenlm.github.io/blog/qwq-32b/)（[本地](../LLM/Qwen/2025-03-06.%20QwQ-32B/README.md)） · [Does RLVR Truly Incentivize Reasoning? (2025)](https://arxiv.org/abs/2504.13837)

<a id="ch-33"></a>
#### 33　长链 RL 演进：DAPO、CISPO、GSPO 与训练稳定性

**[阅读第 33 章正文 →](chapter-33.html)**

**核心问题**：直接拿原版 GRPO 训 32K 长思维链，为什么模型会越写越啰嗦、或者中途塌缩？

**章节导读**：DeepSeek-R1 开源后不到半年，社区把 GRPO 放到显微镜下反复折腾，挖出了一系列隐蔽但致命的数学偏差和工程暗坑。这一章一次性讲清 2025 年最核心的几种 GRPO 改进算法，每一招都直击一个具体病灶。

- **33.1　长度偏差与难度偏差（Dr. GRPO）**：按“每条回答先平均再组内平均”会导致：答对的短回答每个 Token 梯度极大、答错的长回答每个 Token 惩罚极小——模型反而被鼓励在不会做的题上疯狂胡言乱语！此外除以 σ 会过度放大“极简单/极难”题目的权重。
- **33.2　DAPO：四招开源复现长链 RL**：Clip-Higher（放宽裁剪上界 ε_high，保护低概率的探索性 Token 防止 Entropy 塌缩）、Dynamic Sampling（过滤掉全对/全错的零梯度组）、Token-Level Loss（消除长度偏差）、Overlong Reward Shaping（温和惩罚超长截断）。
- **33.3　CISPO 与 GSPO：改变裁剪与重要性采样的粒度**：MiniMax-M1 的 CISPO 不再直接丢弃被裁剪 Token 的梯度，而是裁剪重要性权重本身，保留“Wait/However”等关键转折词的梯度信号；Qwen 团队的 GSPO 把逐 Token 概率比改成整段序列级概率比，大幅提升 MoE RL 稳定性。
- **33.4　MoE 在 RL 中的特殊坑：训练/推理不一致**：为什么 MoE 模型在 RL 阶段特别容易炸？（推理引擎和训练引擎的微小数值差异会导致同一个 Token 路由到不同专家！）如何通过冻结 Router 参数或重放采样路由解决。

- **动态交互设计**：【长度偏差梯度显微镜】设定 1 条 10 Token 错答和 1 条 100 Token 错答，对比原版 GRPO（Sample-level 平均）与 DAPO（Token-level 平均）下单个 Token 分到的梯度权重差距。
- **核心参考**：[DAPO (2025)](https://arxiv.org/abs/2503.14476) · [Dr. GRPO (2025)](https://arxiv.org/abs/2503.20783) · [MiniMax-M1 / CISPO (2025)](https://arxiv.org/abs/2506.13585v1)（[本地](../LLM/MiniMax/2025-06-16.%20MiniMax-M1/README.md)） · [GSPO (2025)](https://arxiv.org/abs/2507.18071) · [Entropy Mechanism of RL (2025)](https://arxiv.org/abs/2505.22617) · [Aligning MoE Training & Inference Routers (2025)](https://arxiv.org/abs/2510.11370)

<a id="ch-34"></a>
#### 34　异步 RL 系统与混合思考：效率与速度的兼得

**[阅读第 34 章正文 →](chapter-34.html)**

**核心问题**：100 条轨迹里有 1 条思考了 64K Token，其他 99 张卡都要干等它吗？简单题也要想半天吗？

**章节导读**：长思维链 RL 把两个现实痛点推到了台前：训练时，因为生成长度极度长尾，同步 RL 的 GPU 大多时间都在傻等最慢的那一条；上线后，用户问个“1+1 等于几”模型也要默念 500 字，体验极差。这一章同时解决这两件事。

- **34.1　同步 RL 的长尾阻塞问题**：在一轮 RL 里，Rollout（生成采样）往往吃掉 70–85% 的时间，而且必须等整个 Batch 最长那条轨迹写完才能开始更新权重。
- **34.2　异步 RL 与 Policy Lag（策略滞后）**：AReaL、GLM-5 (slime)、MiniMax-M2 (Forge) 等如何把 Rollout 集群和 Training 集群彻底解耦：写完一条就立刻送去训；随之而来的“陈旧样本（Staleness）”问题如何用窗口队列、版本截断与离线重要性修正化解。
- **34.3　Thinking / Non-Thinking 混合模式融合**：Qwen3 与 gpt-oss 的做法：一个权重同时支持“快答”和“深思”；四阶段融合配方如何让用户通过 /think、/no_think 或 Reasoning Effort 档位按需控制思考深度。
- **34.4　自适应推理与长度控制**：Kimi k1.5 的 Long2Short 压缩、Hunyuan-TurboS 的自适应快慢思考，以及 Magistral 等如何在“答对、简短、不混用语言”三个互相打架的奖励之间找平衡。

- **动态交互设计**：【同步 vs 异步 RL 集群时间线】在 8 个 Rollout Worker 上生成长短不一的轨迹，直观动画对比同步模式下的大片空白等待区与异步解耦后的高吞吐流水线，同时监控样本的 Policy Version 延迟。
- **核心参考**：[AReaL (2025)](https://arxiv.org/abs/2505.24298) · [GLM-5 (2026)](https://arxiv.org/abs/2602.15763v2)（[本地](../LLM/GLM/2026-02-17.%20GLM-5/README.md)） · [MiniMax-M2 Series (2026)](https://arxiv.org/abs/2605.26494v2)（[本地](../LLM/MiniMax/2026-05-26.%20MiniMax-M2%20Series/README.md)） · [Qwen3 (2025)](https://arxiv.org/abs/2505.09388v1)（[本地](../LLM/Qwen/2025-05-14.%20Qwen3/README.md)） · [Hunyuan-TurboS (2025)](https://arxiv.org/abs/2505.15431v3)（[本地](../LLM/Hunyuan/2025-05-21.%20Hunyuan-TurboS/README.md)） · [gpt-oss-120b/20b (2025)](https://arxiv.org/abs/2508.10925v1)（[本地](../LLM/gpt-oss/2025-08-08.%20gpt-oss-120b%20and%20gpt-oss-20b/README.md)） · [Magistral (2025)](https://arxiv.org/abs/2506.10910v1)（[本地](../LLM/Magistral/2025-06-12.%20Magistral/README.md)） · [Claude 3.7 Sonnet (2025)](https://www-cdn.anthropic.com/9ff93dfa8f445c932415d335c88852ef47f1201e.pdf)（[本地](../LLM/Claude/2025-02-24.%20Claude%203.7%20Sonnet/README.md)） · [Hunyuan-A13B (2025)](https://arxiv.org/abs/2609.27284)（[本地](../LLM/Hunyuan/2025-06-26.%20Hunyuan-A13B/README.md)）

<a id="ch-35"></a>
#### 35　现代知识蒸馏：从 R1 蒸馏到 On-Policy Distillation

**[阅读第 35 章正文 →](chapter-35.html)**

**核心问题**：为什么用 R1 蒸馏出来的 32B 模型，比拿 32B 直接做纯 RL 强出 25 分？还有比这更好的方法吗？

**章节导读**：DeepSeek-R1 论文里有一个震撼行业的数字：Qwen2.5-32B 直接纯 RL 在 AIME 2024 拿了 47.0，而直接拿 R1 的推理轨迹做 SFT 蒸馏却拿了 72.6！但 2026 年，更强大的 On-Policy Distillation 正在接棒，把“小模型学大模型”推到了新高度。

- **35.1　Offline Distillation（离线轨迹蒸馏）的威力与成本**：大教师负责探索出高质量推理轨迹，小模型直接照抄；为什么这比小模型自己盲目 RL 摸索高效得多——但别忘了把隐藏的教师推理成本算进总账。
- **35.2　Exposure Bias：离线模仿的致命伤**：训练时小模型永远在“教师写对的前缀”后面续写；到了考场，只要自己第一步写歪了一点，后面就彻底懵了，完全不知道怎么纠错。
- **35.3　On-Policy Distillation (OPD)：在学生自己踩坑的地方纠错**：反转流程：让学生自己采样生成前缀（Rollout），然后把学生写到一半的轨迹交给教师，让教师在每一个 Token 位置给出完整的 Soft Logits（反向 KL / 概率分布），教学生“哪怕你刚才写偏了，这一步该怎么拉回来”。
- **35.4　多教师能力融合：MOPD 与跨阶段蒸馏**：MiMo-V2-Flash / MiMo-V2.6 的 Multi-Teacher On-Policy Distillation (MOPD / MOPD2)：把分别专精代码、数学、开放写作的多个顶尖教师，无缝融进同一个全能学生模型里；以及 GLM-5 的跨阶段在线蒸馏防止遗忘。

- **动态交互设计**：【Offline vs On-Policy 蒸馏对比图】在第 3 步人为插入一个小模型的错误 Token，对比离线蒸馏（看不到这个错分支）与 OPD（教师就着错前缀在每步给出修正分布箭头）的恢复路径。
- **核心参考**：[DeepSeek-R1 (2025)](https://arxiv.org/abs/2501.12948v2)（[本地](../LLM/DeepSeek/2025-01-22.%20DeepSeek-R1/README.md)） · [On-Policy Distillation / GKD (2023)](https://arxiv.org/abs/2306.13649) · [MiMo-V2-Flash (2026)](https://arxiv.org/abs/2601.02780v2)（[本地](../LLM/MiMo/2026-01-06.%20MiMo-V2-Flash/README.md)） · [MOPD (2026)](https://arxiv.org/abs/2606.30406) · [MiMo-V2.6 (2026)](https://arxiv.org/abs/2610.11959v1)（[本地](../LLM/MiMo/2026-10-08.%20MiMo-V2.6/README.md)） · [GLM-5 (2026)](https://arxiv.org/abs/2602.15763v2)（[本地](../LLM/GLM/2026-02-17.%20GLM-5/README.md)）

**本篇产出**：一套推理模型训练与预算分析框架：能手算 GRPO/DAPO 梯度权重、分清 Training-Time Compute 与 Test-Time Compute 的收益，并画清 On-Policy Distillation 的数据流。

<a id="part-08"></a>
### 第 08 篇　多模态、Tool Use 与 Agent（第 36–39 章）

**[阅读第 08 篇导读 →](part-08.html)**

> 只会看文字、聊废话的 LLM 只是“缸中之脑”。这一篇给它装上眼睛（视觉）、耳朵与嘴巴（音视频）、外挂大脑（RAG）和双手（Tool Use），最后用 Agentic RL 教它在真实的代码仓库、操作系统和多智能体协作中端到端完成长任务。

<a id="ch-36"></a>
#### 36　视觉与多模态融合：从外挂投影到 Native Multimodal

**[阅读第 36 章正文 →](chapter-36.html)**

**核心问题**：一张 1080p 的图片，是怎么和文字一起塞进同一个 Transformer 里计算的？

**章节导读**：核心思想其实极其统一：既然 Transformer 只吃一排向量（Token Sequence），那就把图像切成小块（Patch）变成一排“视觉 Token”，和文字 Token 拼在一起送进去！真正拉开差距的，是“怎么切”和“什么时候融合”。

- **36.1　ViT + Projector：最经典的外挂路线（LLaVA）**：ViT (Vision Transformer) 如何把图片切成 Patch；用一个轻量 MLP Projector 把视觉向量对齐到 LLM 的词向量空间；两阶段训练（先对齐投影器，再解冻做视觉指令微调）。
- **36.2　动态分辨率与 Token 预算**：如果把所有图片硬缩成 224×224，小字表格根本看不清；AnyRes / Native Resolution ViT（如 Qwen-VL、Kimi K2.5）如何按原图长宽比切分，以及高分辨率如何迅速吃光 Context Window。
- **36.3　Native Multimodal（原生早期融合）**：从“训完文本再嫁接视觉”（Late Fusion）走向“预训练阶段就图文交错联合训练”（Gemini 1.0、Llama 4、Kimi K2.5），让视觉与文本推理真正互相促进；简介 Kimi K2.5 的 Zero-Vision SFT 迁移技巧。
- **36.4　Encoder-Free 探索**：能不能连独立的 ViT 都省掉？Gemma 4 12B 等模型直接把原始图像 Patch 和音频帧线性投影后喂进统一主干的思路与取舍。

- **动态交互设计**：【图像 Patch 切分器】切换图片分辨率（448 / 1024 / 1920）与 Patch 大小（14 / 28）及合并倍数（2×2 pooling），实时算出视觉 Token 数量占 8K/128K 上下文的比例。
- **核心参考**：[ViT (2020)](https://arxiv.org/abs/2010.11929) · [LLaVA (2023)](https://arxiv.org/abs/2304.08485) · [Gemini 1.0 (2023)](https://arxiv.org/abs/2312.11805v5)（[本地](../LLM/Gemini/2023-12-19.%20Gemini%201.0/README.md)） · [GPT-4 Technical Report (2023)](https://arxiv.org/abs/2303.08774)（[本地](../LLM/GPT/2023-03-15.%20GPT-4/README.md)） · [Claude 3 Model Card (2024)](https://www.anthropic.com/news/claude-3-family)（[本地](../LLM/Claude/2024-03-04.%20Claude%203/README.md)） · [Llama 4 Model Card (2025)](https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md)（[本地](../LLM/Llama/2025-04-05.%20Llama%204/page.html)） · [Kimi K2.5 (2026)](https://arxiv.org/abs/2602.02276v2)（[本地](../LLM/Kimi/2026-02-02.%20Kimi%20K2.5/README.md)） · [Gemma 4 (2026)](https://arxiv.org/abs/2607.02770v2)（[本地](../LLM/Gemma/2026-07-02.%20Gemma%204/README.md)）

<a id="ch-37"></a>
#### 37　全模态 Omni 与端侧模型：实时音视频与轻量部署

**[阅读第 37 章正文 →](chapter-37.html)**

**核心问题**：如何让模型一边看着实时摄像头、听着你说话、还能随时被打断并秒回语音？

**章节导读**：从“看静态图片”到“边听边看边说”，最大的挑战不再只是理解，而是**时间同步**和**极低延迟**。同时，手机和笔记本电脑也在呼唤能塞进几 GB 内存的全模态小模型。这一章拆解 Omni-modal 与端侧模型的核心架构。

- **37.1　音频与视频的时间建模**：音频编码器（连续特征 vs 离散 Audio Codec Token）；视频如何按帧率采样并打上时间戳，与空间音频/语音流在时间轴上精确对齐。
- **37.2　Thinker-Talker 解耦架构（Qwen3.8-Omni）**：为什么让一个主干同时思考逻辑和直接吐语音波形很别扭？Thinker 负责多模态理解、文字推理与工具调用；Talker 像“嘴巴”一样流式接收 Thinker 的隐藏表示，同步合成低延迟语音，互不拖累智商。
- **37.3　全双工（Full-Duplex）与打断机制**：区分感知延迟、首包语音延迟（TTFA）与持续流式输出；用户在模型说到一半时插话，系统如何管理双流缓冲与状态重置。
- **37.4　端侧轻量多模态设计（Gemma 4）**：在手机/端侧极度受限的内存与算力下，如何平衡视觉/音频编码开销、Dense vs 小 MoE 选择、量化与自带轻量草稿解码器。

- **动态交互设计**：【音视频时间轴对齐与延迟拆解】模拟一条 10 秒的视频+语音输入流，拖动帧率与 Thinker/Talker 缓冲块大小，直观观察首包响应延迟与 Token 消耗的权衡。
- **核心参考**：[GPT-4o System Card (2024)](https://arxiv.org/abs/2410.21276v1)（[本地](../LLM/GPT/2024-10-25.%20GPT-4o/README.md)） · [Qwen3.8-Omni (2026)](https://arxiv.org/abs/2609.25611v1)（[本地](../LLM/Qwen/2026-09-18.%20Qwen3.8-Omni/README.md)） · [Gemma 4 (2026)](https://arxiv.org/abs/2607.02770v2)（[本地](../LLM/Gemma/2026-07-02.%20Gemma%204/README.md)） · [Gemini 1.5 (2024)](https://arxiv.org/abs/2403.05530v5)（[本地](../LLM/Gemini/2024-03-08.%20Gemini%201.5/README.md)） · [Llama 3.2 (2024)](https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/MODEL_CARD.md)（[本地](../LLM/Llama/2024-09-25.%20Llama%203.2/README.md)） · [Gemma 3n (2025)](https://ai.google.dev/gemma/docs/gemma-3n/model_card)（[本地](../LLM/Gemma/2025-06-26.%20Gemma%203n/README.md)）

<a id="ch-38"></a>
#### 38　RAG 与 Tool Use：给模型接上外部知识与工具

**[阅读第 38 章正文 →](chapter-38.html)**

**核心问题**：模型记不住昨天的新闻、算不对复杂方程、改不了你的数据库——怎么给它接外设？

**章节导读**：把所有知识硬背进权重既贵又容易过时。更聪明的做法是让模型变成“调度中枢”：需要查资料就走 RAG (Retrieval-Augmented Generation)，需要算账、搜网页、跑代码就吐出一段结构化的 Tool Call，等外部程序执行完把结果塞回上下文。

- **38.1　RAG 核心链路与常见盲区**：切块（Chunking）→ 向量检索 / 混合检索（BM25 + Dense）→ 重排（Rerank）→ 拼进 Prompt 生成；为什么 RAG 失败大多是“没检出来”，以及模型固执己见无视检索证据的冲突。
- **38.2　ReAct 与 Function Calling 协议**：Thought → Action → Observation 循环；如何把工具的 JSON Schema 写进 System Prompt，用特殊停止词拦截模型输出、解析参数、执行工具并把返回结果贴回上下文。
- **38.3　工具调用的训练细节**：类比第 27 章：在多轮工具轨迹里，**Observation（工具返回）必须 Mask 掉不参与算 Loss**！否则模型会去学着“伪造工具返回”。
- **38.4　Interleaved Thinking（交错思考）**：2025–2026 的关键升级（DeepSeek-V3.2、MiniMax-M2 等）：不再只在开头想一次，而是在每一次工具返回后都插入一段新的 Thinking，根据实时结果动态修正计划——以及跨轮如何保留或清理历史推理态。

- **动态交互设计**：【单轮工具调用生命周期图】逐步点击播放：用户提问 → 模型 Think → 输出 JSON → 暂停生成 → 外部执行 → 注入 Observation (Loss Mask=0) → 模型继续 Think → 给出最终回答。
- **核心参考**：[RAG (2020)](https://arxiv.org/abs/2005.11401) · [ReAct (2022)](https://arxiv.org/abs/2210.03629) · [ChatGLM & GLM-4 (2024)](https://arxiv.org/abs/2406.12793v2)（[本地](../LLM/GLM/2024-06-18.%20ChatGLM%20and%20GLM-4/README.md)） · [OpenAI o3 & o4-mini (2025)](https://cdn.openai.com/pdf/2221c875-02dc-4789-800b-e7758f3722c1/o3-and-o4-mini-system-card.pdf)（[本地](../LLM/GPT/2025-04-16.%20OpenAI%20o3%20and%20o4-mini/README.md)） · [DeepSeek-V3.2 / DSA (2025)](https://arxiv.org/abs/2512.02556v1)（[本地](../LLM/DeepSeek/2025-12-02.%20DeepSeek-V3.2/README.md)） · [MiniMax-M2 Series (2026)](https://arxiv.org/abs/2605.26494v2)（[本地](../LLM/MiniMax/2026-05-26.%20MiniMax-M2%20Series/README.md)）

<a id="ch-39"></a>
#### 39　Agentic RL 与多智能体协作：在环境中完成长任务

**[阅读第 39 章正文 →](chapter-39.html)**

**核心问题**：会调单个工具不等于能修好整个开源项目的 Bug——怎么用 RL 训出真正的 Agent？

**章节导读**：2026 年大模型竞争的绝对主战场，已经从“单轮做数学题”全面转向“在真实可交互环境中跑几十上百轮”。当你把模型放进 Linux 终端和代码库里做 RL，环境怎么大规模造？两条都改对的轨迹哪条更优雅？单个 Agent 太慢怎么办？

- **39.1　可重置、可执行环境与终态验证**：从静态问答升级到沙盒环境（Coding / Terminal / OSWorld / τ-bench）；为什么不能只听模型说“我改好了”，必须重置初始状态、执行动作、检查环境终态与不可变约束。
- **39.2　大规模任务与轨迹合成**：人工造环境太慢；Kimi K2、MiniMax-M2、SWE-smith 如何自动合成工具定义、构建可运行代码库任务、筛选有效轨迹，并设计防作弊的 Artifact-Aligned Reward。
- **39.3　细粒度判分：当“0/1 终态分”不够用时**：两条轨迹都改对了 Bug，一条改 3 行且一次通过，另一条试错 20 次还留了一堆垃圾文件。MiMo-V2.6 的 GRS (Groupwise Reward Synthesis，离线对比构造 Rubric) 与 GAR (Groupwise Advantage Redistribution) 如何把细粒度好坏转成 RL 信号。
- **39.4　Multi-Agent 并行协作（Agent Swarm）**：面对庞杂任务，Kimi K2.5 的 Agent Swarm 如何让模型自主把任务拆成异构子问题、派给多个并行子 Agent 执行再汇总——对比总 Token 消耗与关键路径延迟（Critical Path）。

- **动态交互设计**：【单 Agent 串行 vs Swarm 并行对比】把一个 4 步骤任务切换为串行单轨迹与并行子 Agent 协作，对比“墙钟耗时（关键路径）”与“总 Token 账单”，并演示单条失败轨迹的逐步替换归因。
- **核心参考**：[OSWorld (2024)](https://arxiv.org/abs/2404.07972) · [τ-bench (2024)](https://arxiv.org/abs/2406.12045) · [SWE-smith (2025)](https://arxiv.org/abs/2504.21798) · [Kimi K2 (2025)](https://arxiv.org/abs/2507.20534v2)（[本地](../LLM/Kimi/2025-07-28.%20Kimi%20K2/README.md)） · [MiniMax-M2 Series (2026)](https://arxiv.org/abs/2605.26494v2)（[本地](../LLM/MiniMax/2026-05-26.%20MiniMax-M2%20Series/README.md)） · [MiMo-V2.6 (2026)](https://arxiv.org/abs/2610.11959v1)（[本地](../LLM/MiMo/2026-10-08.%20MiMo-V2.6/README.md)） · [Kimi K2.5 (2026)](https://arxiv.org/abs/2602.02276v2)（[本地](../LLM/Kimi/2026-02-02.%20Kimi%20K2.5/README.md)） · [Gemini 2.5 (2025)](https://arxiv.org/abs/2507.06261v6)（[本地](../LLM/Gemini/2025-07-07.%20Gemini%202.5/README.md)）

**本篇产出**：一张多模态 Agent 端到端失败归因清单：面对一次真实任务失败，能通过逐步替换感知转写、工具调用、环境返回与评分器，精确定位锅在哪个环节。

<a id="part-09"></a>
### 第 09 篇　推理加速与部署优化（第 40–42 章）

**[阅读第 09 篇导读 →](part-09.html)**

> 模型训得再聪明，如果首字等 10 秒、每秒只吐 5 个词、或者每次调用贵到用不起，照样没法落地。这一篇把线上推理引擎最核心的三板斧——显存与调度、低比特量化、投机解码——彻底讲透。

<a id="ch-40"></a>
#### 40　推理引擎与缓存调度：PagedAttention、Prefix Caching 与 PD 分离

**[阅读第 40 章正文 →](chapter-40.html)**

**核心问题**：为什么用 vLLM / SGLang 跑同一个模型，吞吐量能比原生 HuggingFace 快十几倍？

**章节导读**：原生推理代码就像给每个客人按“最大饭量”提前包下一整张大圆桌，哪怕客人只喝一杯水，别人也坐不了。现代推理引擎借鉴了操作系统的虚拟内存与调度哲学，把 GPU 的每一 MB 显存和每一次矩阵乘都榨干。

- **40.1　核心指标：TTFT、TPOT 与 Throughput**：TTFT (Time to First Token，由 Prefill 主导)、TPOT (Time Per Output Token，由 Decode 显存带宽主导) 与系统总吞吐；为什么高并发下吞吐和单人延迟天然打架。
- **40.2　PagedAttention 与 Continuous Batching**：像操作系统分内存页一样把 KV Cache 切成固定大小的 Block，通过页表映射，几乎彻底消灭显存碎片；Continuous Batching（有人生成完立刻踢出、新人立刻插队）与 Chunked Prefill（防止一条超长 Prompt 卡死所有正在 Decode 的人）。
- **40.3　Prefix Caching 与 PD 分离**：SGLang 的 RadixAttention 用前缀树自动复用多轮对话和相同 System Prompt 的 KV Cache；Mooncake 提出的 Prefill-Decode 分离架构（把吃算力的 Prefill 和吃带宽的 Decode 分到不同 GPU 池，避免互相干扰）。
- **40.4　Agent 时代的分层缓存与断点恢复**：当并发 100 万上下文装不下 HBM 时，如何构建 HBM → Host RAM → SSD 分层缓存；DeepSeek-V4 的压缩块边界恢复，以及 V4.1-Flash 的 SWA Bounded Replay（把持久化 SSD/RAM 缓存再压到 V4-Flash 的约 1/8）。

- **动态交互设计**：【静态 vs 连续批处理 & 分页显存动画】展示 4 条长度不同的请求：对比 Static Batching 的大片空等气泡与 Continuous Batching 的无缝插队；点击查看逻辑 Token 如何映射到不连续的物理 KV Page。
- **核心参考**：[vLLM / PagedAttention (2023)](https://arxiv.org/abs/2309.06180) · [SGLang / RadixAttention (2023)](https://arxiv.org/abs/2312.07104) · [Mooncake (2024)](https://arxiv.org/abs/2407.00079) · [DeepSeek-V4 (2026)](https://arxiv.org/abs/2606.19348v1)（[本地](../LLM/DeepSeek/2026-04-26.%20DeepSeek-V4/README.md)） · [DeepSeek-V4.1-Flash (2026)](https://arxiv.org/abs/2609.19969v1)（[本地](../LLM/DeepSeek/2026-09-17.%20DeepSeek-V4.1-Flash/README.md)）

<a id="ch-41"></a>
#### 41　推理量化实战：INT8、INT4、FP4 与 QAT

**[阅读第 41 章正文 →](chapter-41.html)**

**核心问题**：把每个权重从 16 比特压到 4 比特，显存瞬间缩小 4 倍，为什么模型没有变傻？

**章节导读**：Decode 阶段最大的瓶颈是“搬运权重和 KV Cache”。如果你把每个参数从 2 字节（BF16）压成 0.5 字节（INT4 / FP4），不仅需要的 GPU 数量砍掉 3/4，单人生成速度也能直接快上几倍。关键在于：如何保住那 1% 最致命的离群通道。

- **41.1　量化基础与 PTQ vs QAT**：对称/非对称量化、Scale 与 Zero-point 的换算；PTQ (Post-Training Quantization，训完直接压，省事) vs QAT (Quantization-Aware Training，训练/后训练时就模拟舍入误差，精度更高)。
- **41.2　离群通道与权重量化：LLM.int8()、GPTQ 与 AWQ**：LLM.int8() 发现大模型里存在极少数固定通道数值大到离谱；GPTQ 利用二阶 Hessian 信息做逐层误差补偿；AWQ (Activation-aware Weight Quantization) 观察到“看权重大小不如看对应激活大小”，用等价缩放保护关键权重。
- **41.3　KV Cache 量化**：长上下文下 KV Cache 比权重还大；KVQuant 分析为什么 Key 往往按通道（Per-Channel）量化、Value 按 Token（Per-Token）量化效果更好。
- **41.4　前沿 4-bit 实战：MXFP4 与推理模型 INT4 QAT**：gpt-oss 的原生 MXFP4 MoE 权重、Gemma 4 的 QAT、以及 Kimi K2 Thinking 为何在后训练引入 INT4 QAT（避免超长思维链里微小的量化误差步步累积）。

- **动态交互设计**：【权重分布与量化台阶器】拖动 Bit 数（16 / 8 / 4 / 2-bit）并切换对称/非对称与组大小，实时查看连续权重曲线被“压扁成台阶”的过程与 MSE 误差。
- **核心参考**：[LLM.int8() (2022)](https://arxiv.org/abs/2208.07339) · [GPTQ (2022)](https://arxiv.org/abs/2210.17323) · [AWQ (2023)](https://arxiv.org/abs/2306.00978) · [KVQuant (2024)](https://arxiv.org/abs/2401.18079) · [gpt-oss-120b/20b (2025)](https://arxiv.org/abs/2508.10925v1)（[本地](../LLM/gpt-oss/2025-08-08.%20gpt-oss-120b%20and%20gpt-oss-20b/README.md)） · [Kimi K2 Thinking (2025)](https://www.kimi.com/en/blog/kimi-k2-thinking)（[本地](../LLM/Kimi/2025-11-06.%20Kimi%20K2%20Thinking/page.html)） · [Gemma 4 (2026)](https://arxiv.org/abs/2607.02770v2)（[本地](../LLM/Gemma/2026-07-02.%20Gemma%204/README.md)）

<a id="ch-42"></a>
#### 42　打破逐词串行：Speculative Decoding 与 MTP

**[阅读第 42 章正文 →](chapter-42.html)**

**核心问题**：有没有办法让大模型一次吐出 3–5 个 Token，而且数学上保证输出和原来一模一样？

**章节导读**：Decode 阶段 GPU 算 1 个 Token 和同时算 5 个 Token 的耗时几乎差不多（因为主要时间花在搬运权重，不在算！）。Speculative Decoding（投机解码）利用这个“免费额度”：先让便宜的小助手一口气猜 5 个词，再让大模型一次前向并行批改！

- **42.1　Draft-then-Verify：数学严格无损的秘密**：小模型（Draft）先快速生成 γ 个草稿 Token；大模型（Target）一次前向算出 γ+1 个位置的真实分布；如果 p_target(x) ≥ p_draft(x) 就直接收下，否则按概率拒收并从修正分布 norm(max(0, p_target - p_draft)) 重采样——证明它与直接从大模型采样分布完全等价！
- **42.2　草稿模型从哪来？**：早期用一个同系列小模型（如 70B 配 1B），但额外维护两个模型太麻烦；EAGLE-3 改为利用大模型倒数几层的隐藏特征训练极轻量的特征级草稿头。
- **42.3　DeepSeek-V3 的串联 MTP 与 Gemma 4 Drafter**：把第 14 章预训练时顺手训好的 MTP (Multi-Token Prediction) 模块直接拿来做推理草稿！拆清串联 MTP 每个深度看到的真值 Embedding 与前一深度表示（对比早期并行 MTP），以及 Gemma 4 的轻量 MTP Drafter。
- **42.4　加速边界：接受率与 Batch Size**：推导期望接受长度公式；为什么在低并发（Batch=1）时投机解码能加速 2–3×，而在超高并发（Batch 很大，已经 Compute-Bound）时加速反而消失甚至变慢？

- **动态交互设计**：【草稿验收概率计算器】为 4 个候选词设定 Draft 与 Target 概率，单步模拟验收/拒收与修正分布；拖动平均接受率 α 与草稿长度 γ，画出真实期望加速比曲线。
- **核心参考**：[Speculative Decoding (2022)](https://arxiv.org/abs/2211.17192) · [Better & Faster LLMs via MTP (2024)](https://arxiv.org/abs/2404.19737) · [DeepSeek-V3 (2024)](https://arxiv.org/abs/2412.19437v2)（[本地](../LLM/DeepSeek/2024-12-27.%20DeepSeek-V3/README.md)） · [EAGLE-3 (2025)](https://arxiv.org/abs/2503.01840) · [Gemma 4 (2026)](https://arxiv.org/abs/2607.02770v2)（[本地](../LLM/Gemma/2026-07-02.%20Gemma%204/README.md)）

**本篇产出**：一份线上服务 SLA 核算表：给定模型配置、上下文长度与并发目标，能算出所需 GPU 显存、定位 TTFT 与 TPOT 的瓶颈，并给出量化与批处理调优组合。

<a id="part-10"></a>
### 第 10 篇　2026 前沿架构与科学评测（第 43–46 章）

**[阅读第 10 篇导读 →](part-10.html)**

> 经过前面九篇，你已经掌握了 Attention、MoE、并行、RLVR、多模态与推理的所有核心积木。最后一篇，我们站上 2026 年底的技术前沿：先看两个正在改写 Transformer 底层假设的新方向，再把三大开源旗舰架构拼在一起做全景拆解，最后学会用科学眼光拆读任何一份新模型报告。

<a id="ch-43"></a>
#### 43　重塑深度通路：mHC、AttnRes 与 Gated Residual

**[阅读第 43 章正文 →](chapter-43.html)**

**核心问题**：过去八年大家都在卷“序列方向”的 Attention，为什么 2026 年突然开始改最基础的 x + f(x)？

**章节导读**：从第 4 章起，我们把残差连接 x_{l+1} = x_l + f(x_l) 当成了天经地义的公理。但当网络叠到上百层时，所有早期层的输出被粗暴地等权加在一起，浅层细粒度特征早就被淹没了；而如果直接把残差改成任意可学习多路混合（Hyper-Connections），梯度又会像脱缰野马一样爆炸。2026 年给出了三条优雅的解法。

- **43.1　标准残差的瓶颈**：把 x_L 展开成 x_0 + Σ f_i(x_i)：固定权重 1 的等权累加既无法“按需回看第 3 层特征”，也限制了层间信息路由的带宽。
- **43.2　mHC (Manifold-Constrained Hyper-Connections)**：DeepSeek-V4 的核心武器之一：把单条残差流拓宽成 4 条并行流，并用 20 次 Sinkhorn-Knopp 迭代把混合矩阵投影到**双随机矩阵（行和、列和全为 1 且非负）**流形上——既拥有多路混合的表达力，又在数学上严格守恒信号尺度、不怕深层爆炸！
- **43.3　AttnRes (Attention Residuals)：沿深度做 Attention**：Kimi K3 的解法：把“沿序列读历史”的 Attention 旋转 90 度变成“沿深度读早期层”！为了让显存和通信可控，Block AttnRes 按块汇总历史层表示，让深层直接挑着读需要的浅层特征。
- **43.4　Gated Residual 与额外访存代价**：Qwen3.8-Flash-Next 的 4 路门控残差（GR）；以及冷静的工程算账：多路残差虽然 FLOPs 增加极少，但会把残差流的显存读写量（Memory Traffic）放大数倍，为什么 V4.1-Flash 进一步简化出了 Single-Pass mHC？

- **动态交互设计**：【Sinkhorn-Knopp 迭代可视化】随机生成一个 4×4 混合矩阵，点击“运行第 1..20 次迭代”，观察行和与列和如何飞速收敛到 1.000；并排对比普通残差、mHC 4 路与 Block AttnRes 的连线图。
- **核心参考**：[mHC (2025)](https://arxiv.org/abs/2512.24880) · [Attention Residuals / AttnRes (2026)](https://arxiv.org/abs/2603.15031) · [Gated Attention (2025)](https://arxiv.org/abs/2505.06708) · [DeepSeek-V4 (2026)](https://arxiv.org/abs/2606.19348v1)（[本地](../LLM/DeepSeek/2026-04-26.%20DeepSeek-V4/README.md)） · [Kimi K3 (2026)](https://arxiv.org/abs/2607.24653v2)（[本地](../LLM/Kimi/2026-07-27.%20Kimi%20K3/README.md)） · [Qwen3.8-Flash-Next (2026)](https://arxiv.org/abs/2608.30320v1)（[本地](../LLM/Qwen/2026-08-26.%20Qwen3.8-Flash-Next/README.md)）

<a id="ch-44"></a>
#### 44　把“死记硬背”搬出计算层：Engram 与 Conditional Memory

**[阅读第 44 章正文 →](chapter-44.html)**

**核心问题**：记住“亚历山大大帝”或固定成语，真的需要消耗珍贵的 GPU 算力去跑几百个专家矩阵乘吗？

**章节导读**：以前大模型只有一条扩容轴：加参数（Dense 或 MoE）。但大量知识其实是静态的、死记硬背的短语映射，用 GPU 昂贵的矩阵乘法每次重新“算”出来太浪费了。2026 年的 Engram 与 Qwen3.8-Flash-Next 提出了全新的“条件记忆（Conditional Memory）”思路：把静态知识放进一张挂在主机内存里的超大查表！

- **44.1　计算稀疏（MoE）vs 记忆稀疏（Lookup）**：MoE 解决的是“动态推理路径”的稀疏，查表解决的是“静态局部模式与实体记忆”的稀疏；两者互补而非替代。
- **44.2　Engram 与 N-gram Embedding 的机制**：对连续 2-gram / 3-gram 等短语做多头哈希，从几百亿参数的超大 Embedding 表里以 O(1) 时间查出向量，经过 Context Gating（上下文门控，根据当前语境决定信多少）注入主干早期层（如第 2 层）。
- **44.3　系统魔法：挂在 CPU 内存里却“零延迟”**：因为 N-gram 查表只依赖**原始输入 Token ID**，不依赖第 1 层的计算结果！GPU 刚开始算第 1 层时，就能提前异步通过 PCIe 从便宜的 Host RAM 里预取（Prefetch）第 2 层要用的向量——把 51B 甚至更大的参数表白嫖出 HBM！
- **44.4　容量分配消融：扩查表还是扩专家？**：解读 Qwen3.8-Flash-Next（125B 主干 + 51B 离卡 N-gram 表）的两组关键消融：固定总参数削减专家 vs 固定专家额外加表，看 Loss、通用任务与中文任务各自涨了多少。

- **动态交互设计**：【主机预取重叠时序图】展示 GPU 计算 Layer 0 与 PCIe 异步从 Host RAM 预取 N-gram 向量如何并行完成，拖动查表维度与 PCIe 带宽观察何时能完美隐藏延迟、何时会被卡住。
- **核心参考**：[Engram (2026)](https://arxiv.org/abs/2601.07372) · [Qwen3.8-Flash-Next (2026)](https://arxiv.org/abs/2608.30320v1)（[本地](../LLM/Qwen/2026-08-26.%20Qwen3.8-Flash-Next/README.md)） · [Scaling Embeddings vs Experts (2026)](https://arxiv.org/abs/2601.21204) · [DeepSeek-V4.1-Flash (2026)](https://arxiv.org/abs/2609.19969v1)（[本地](../LLM/DeepSeek/2026-09-17.%20DeepSeek-V4.1-Flash/README.md)）

<a id="ch-45"></a>
#### 45　2026 前沿架构全景拆解：Kimi K3、Qwen3.8-Flash-Next 与 DeepSeek-V4.1

**[阅读第 45 章正文 →](chapter-45.html)**

**核心问题**：把全书所有积木拼在一起，2026 年最顶尖的三家开源架构分别长什么样？

**章节导读**：读到这里，你已经不再是一个只看参数大小的门外汉了。这一章我们把 2026 年下半年的三份里程碑级开源技术报告并排摊开，用同一把四维尺子（Token Mixing / Depth Residual / Channel & Capacity / Prefill-Decode）做一次彻底的解剖。

- **45.1　Kimi K3：三维信息流的极致统一（2.8T / 104B 激活）**：沿序列：KDA + 周期 Gated MLA；沿深度：Block AttnRes；沿通道：共享路径 + Stable LatentMoE（896 选 16 + Quantile Balancing）；优化器：Per-Head Muon。整体 Scaling 效率相对 Kimi K2 提升约 2.5×。
- **45.2　Qwen3.8-Flash-Next：极致性价比的混合与离卡记忆（125B / 6B 激活 + 51B 查表）**：预训练 3:1 GDN + Full Attention，继续预训练将 Full 层替换为 QSA；4 路 Gated Residual；51B Host RAM N-gram 表；用约 1/3 激活参数与 ~1/9 训练 FLOPs 逼近并部分超越前代 397B-A17B。
- **45.3　DeepSeek-V4.1-Flash：专为重输入 Agent 打造的 CED（552B 主干）**：拆解 V4（Pro 1.6T/49B，Flash 284B/13B）到 V4.1-Flash 的演进：20 层因果编码器 + 20 层解码器的 CED (Causal Encoder-Decoder) 架构，**Prefill 只激活 8B、Decode 激活 16B**（完美适配 Agent 长输入短输出！）；叠加 CSA2 + FP4 KV (890 B/tok)、Single-Pass mHC、Engram 与 SWA Bounded Replay。
- **45.4　横向对比与收敛趋势**：为什么三家在“细粒度 MoE + 非标准残差 + 非纯全注意力 + 1M 上下文 + 新优化器/离线记忆”上殊途同归，又在“线性递推 vs 压缩稀疏 vs 因果编解码”上分道扬镳？顺带速览 MiMo-V2.6 与 Hy4 的选型取舍。

- **动态交互设计**：【三大前沿架构四维对照矩阵】点击切换 Kimi K3 / Qwen3.8-Flash-Next / DeepSeek-V4.1-Flash，交互式高亮各自的单 Token 计算路径图，并可直接点击任意模块跳回全书对应章节复习。
- **核心参考**：[Kimi K3 (2026)](https://arxiv.org/abs/2607.24653v2)（[本地](../LLM/Kimi/2026-07-27.%20Kimi%20K3/README.md)） · [Qwen3.8-Flash-Next (2026)](https://arxiv.org/abs/2608.30320v1)（[本地](../LLM/Qwen/2026-08-26.%20Qwen3.8-Flash-Next/README.md)） · [DeepSeek-V4 (2026)](https://arxiv.org/abs/2606.19348v1)（[本地](../LLM/DeepSeek/2026-04-26.%20DeepSeek-V4/README.md)） · [DeepSeek-V4.1-Flash (2026)](https://arxiv.org/abs/2609.19969v1)（[本地](../LLM/DeepSeek/2026-09-17.%20DeepSeek-V4.1-Flash/README.md)） · [MiMo-V2.6 (2026)](https://arxiv.org/abs/2610.11959v1)（[本地](../LLM/MiMo/2026-10-08.%20MiMo-V2.6/README.md)） · [Hunyuan Hy4 (2026)](https://github.com/Tencent-Hunyuan/Hy4)（[本地](../LLM/Hunyuan/2026-11-04.%20Hy4/page.html)）

<a id="ch-46"></a>
#### 46　科学评测与技术报告拆读：如何看穿跑分、辨别真创新？

**[阅读第 46 章正文 →](chapter-46.html)**

**核心问题**：每家发布新模型都说自己“SOTA”，怎么在一堆花哨柱状图里看出真实水平？

**章节导读**：全书的最后一章，教你一项能受用终身的能力：批判性地读论文和模型发布页。学会看懂 Benchmark 的统计陷阱、分清“模型真强”和“多给 10 倍推理预算”，以及在面对闭源系统卡时，知道哪些能信、哪些没披露、哪些可以自己复算。

- **46.1　指标与陷阱：pass@k、LLM-as-a-Judge 与污染**：HumanEval pass@k 的无偏估计；用强模型当裁判（MT-Bench）的位置偏差与长度偏差；为什么静态题库会失效，需要 LiveCodeBench 这类按日期切分的动态无污染评测。
- **46.2　控制变量：遮住分数先看测试条件**：对比两份报告（如 Muse Spark Open、Mistral Large 4）前必须核对的 5 列：模型版本、Reasoning Effort / 思考预算、Prompt 模板、可用工具与沙盒、重试次数；警惕“把自己的最高预算成绩去比别人的默认成绩”。
- **46.3　区分“技术报告”“系统卡”与“发布博客”**：并排翻读 Qwen4-Max、GPT-6.2、Gemini 4 Neon、Claude Opus 5.5、GLM-5.4 等不同透明度的材料：把**原文事实、可复算推论、未披露未知项**严格分栏，绝不脑补闭源架构。
- **46.4　面向未来的阅读框架**：当 2027 年的新模型发布时，套用五问法快速入库：① 它要解决的旧瓶颈是什么？② 具体改了哪一层/哪一行 Loss？③ 关键消融证据够不够？④ 付出的隐藏代价（显存/带宽/复杂度）是什么？⑤ 哪些细节没公开？

- **动态交互设计**：【跑分排雷清单】给出一份模拟的“新模型 SOTA 对比表”，勾选隐藏的测试条件差异（思考预算 64K vs 4K、开 Python 工具 vs 裸考、pass@8 vs pass@1），观察看似领先 15 分的榜单如何反转。
- **核心参考**：[HumanEval / pass@k (2021)](https://arxiv.org/abs/2107.03374) · [MT-Bench & Chatbot Arena (2023)](https://arxiv.org/abs/2306.05685) · [LiveCodeBench (2024)](https://arxiv.org/abs/2403.07974) · [Muse Spark Open (2026)](https://research.meta.ai/static/muse-spark-open-evaluation-methodology)（[本地](../LLM/Muse/2026-10-15.%20Muse%20Spark%20Open/paper.pdf)） · [Claude Opus 5.5 System Card (2026)](https://www.anthropic.com/claude-opus-5-5-system-card)（[本地](../LLM/Claude/2026-09-22.%20Claude%20Opus%205.5/paper.pdf)） · [GPT-6.2 System Card (2026)](https://deploymentsafety.openai.com/gpt-6-2-astra-sol/gpt-6-2-astra-sol.pdf)（[本地](../LLM/GPT/2026-11-17.%20GPT-6.2/paper.pdf)） · [Gemini 4 Neon Model Card (2026)](https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-4-Neon-Model-Card.pdf)（[本地](../LLM/Gemini/2026-11-18.%20Gemini%204%20Neon/paper.pdf)） · [Qwen4-Max (2026)](https://qwen.ai/blog?id=qwen4-max)（[本地](../LLM/Qwen/2026-11-16.%20Qwen4-Max/README.md)） · [GLM-5.4 (2026)](https://docs.z.ai/guides/llm/glm-5.4)（[本地](../LLM/GLM/2026-11-23.%20GLM-5.4/README.md)） · [Mistral Large 4 (2026)](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/main/assets/technical_report.pdf)（[本地](../LLM/Mistral/2026-10-06.%20Mistral%20Large%204/paper.pdf)） · [GPT-5 System Card (2025)](https://arxiv.org/abs/2601.03267)（[本地](../LLM/GPT/2025-08-07.%20GPT-5/README.md)） · [Muse Ember (2026)](https://research.meta.ai/static/muse-ember-evaluation-report)（[本地](../LLM/Muse/2026-11-09.%20Muse%20Ember/README.md)）

**本篇产出**：一份自主完成的“前沿架构评审卡”：任选两款新模型，独立画出前向计算图、核算资源开销，并设计一项只改一个模块的严谨消融实验。

## 附录 A：核心缩写术语表（Glossary）

| 缩写 / 术语 | 英文全称 | 一句话说明 | 首次精讲 |
| --- | --- | --- | --- |
| `LLM` | Large Language Model | 大语言模型 | [第 01 章](#ch-01) |
| `BPE` | Byte-Pair Encoding | 字节对编码分词算法 | [第 02 章](#ch-02) |
| `MHA / MQA / GQA` | Multi-Head / Multi-Query / Grouped-Query Attention | 多头 / 多查询 / 分组查询注意力 | [第 10 章](#ch-10) |
| `MLA` | Multi-Head Latent Attention | DeepSeek-V2 提出的低秩潜空间 KV 压缩注意力 | [第 10 章](#ch-10) |
| `RoPE` | Rotary Position Embedding | 旋转位置编码 | [第 08 章](#ch-08) |
| `FFN / SwiGLU` | Feed-Forward Network / Swish-Gated Linear Unit | 前馈网络 / 门控前馈变体 | [第 07 章](#ch-07) |
| `MoE` | Mixture-of-Experts | 稀疏混合专家架构 | [第 17 章](#ch-17) |
| `DP / TP / PP / CP / EP` | Data / Tensor / Pipeline / Context / Expert Parallelism | 五大分布式并行维度 | [第 19 章](#ch-19) |
| `SWA` | Sliding Window Attention | 滑动窗口注意力 | [第 22 章](#ch-22) |
| `SSM` | State Space Model | 状态空间模型（如 Mamba） | [第 23 章](#ch-23) |
| `GDN / KDA` | Gated DeltaNet / Kimi Delta Attention | 带门控与 Delta Rule 纠错写回的线性注意力 | [第 24 章](#ch-24) |
| `DSA / MSA / QSA` | DeepSeek / MiniMax / Qwen Sparse Attention | 两阶段动态稀疏注意力家族 | [第 25 章](#ch-25) |
| `CSA / HCA / CSA2` | Compressed / Heavily Compressed Sparse Attention | DeepSeek-V4/V4.1 的序列压缩与跨层复用注意力 | [第 26 章](#ch-26) |
| `SFT` | Supervised Fine-Tuning | 有监督指令微调 | [第 27 章](#ch-27) |
| `LoRA / QLoRA` | Low-Rank Adaptation / Quantized LoRA | 低秩参数高效微调 | [第 28 章](#ch-28) |
| `RLHF / PPO / DPO` | RL from Human Feedback / Proximal / Direct Policy Opt. | 人类偏好对齐三大经典方法 | [第 29 章](#ch-29) |
| `CoT` | Chain-of-Thought | 思维链（先打草稿再作答） | [第 31 章](#ch-31) |
| `RLVR` | RL with Verifiable Rewards | 基于客观可验证奖励的强化学习 | [第 32 章](#ch-32) |
| `GRPO / DAPO / CISPO / GSPO` | Group Relative / Decoupled / Clipped-IS / Sequence Policy Opt. | 无 Critic 的组相对 RL 算法演进线 | [第 33 章](#ch-33) |
| `OPD / MOPD` | On-Policy / Multi-Teacher On-Policy Distillation | 基于学生自采样前缀的在线知识蒸馏 | [第 35 章](#ch-35) |
| `RAG` | Retrieval-Augmented Generation | 检索增强生成 | [第 38 章](#ch-38) |
| `TTFT / TPOT` | Time to First Token / Time Per Output Token | 首字延迟 / 单 Token 生成延迟 | [第 40 章](#ch-40) |
| `PTQ / QAT` | Post-Training / Quantization-Aware Training | 训练后量化 / 量化感知训练 | [第 41 章](#ch-41) |
| `MTP` | Multi-Token Prediction | 多 Token 预测（训练辅助 & 推理草稿） | [第 42 章](#ch-42) |
| `mHC / AttnRes` | Manifold-Constrained Hyper-Connections / Attention Residuals | 2026 深度残差通路革新方案 | [第 43 章](#ch-43) |
| `CED` | Causal Encoder-Decoder | DeepSeek-V4.1-Flash 的非对称编解码架构 | [第 45 章](#ch-45) |

## 附录 B：快速选读路线与模型反查

### 选读路线

- **只想看懂模型架构演进**：适合关注 Transformer、RoPE、MLA、MoE、线性/稀疏 Attention 与 2026 新范式的读者。  
  [01](#ch-01) → [03](#ch-03) → [04](#ch-04) → [07](#ch-07) → [08](#ch-08) → [09](#ch-09) → [10](#ch-10) → [11](#ch-11) → [17](#ch-17) → [22](#ch-22) → [23](#ch-23) → [24](#ch-24) → [25](#ch-25) → [26](#ch-26) → [43](#ch-43) → [44](#ch-44) → [45](#ch-45)
- **只想攻克 Post-Training 与 RL**：假设已懂基础 Transformer，直奔 SFT、LoRA、PPO、DPO、GRPO、DAPO、异步 RL 与 OPD。  
  [27](#ch-27) → [28](#ch-28) → [29](#ch-29) → [30](#ch-30) → [31](#ch-31) → [32](#ch-32) → [33](#ch-33) → [34](#ch-34) → [35](#ch-35) → [39](#ch-39)
- **只想做推理加速与系统部署**：聚焦显存带宽、KV Cache、并行调度、vLLM/SGLang、量化、投机解码与分层缓存。  
  [06](#ch-06) → [10](#ch-10) → [11](#ch-11) → [19](#ch-19) → [20](#ch-20) → [21](#ch-21) → [26](#ch-26) → [40](#ch-40) → [41](#ch-41) → [42](#ch-42) → [44](#ch-44)
- **已有基础，速览 2025–2026 前沿**：已经熟悉 LLaMA / GPT-4 / DPO，想快速补齐最近两年的关键跃迁。  
  [16](#ch-16) → [18](#ch-18) → [24](#ch-24) → [25](#ch-25) → [26](#ch-26) → [32](#ch-32) → [33](#ch-33) → [34](#ch-34) → [35](#ch-35) → [37](#ch-37) → [39](#ch-39) → [43](#ch-43) → [44](#ch-44) → [45](#ch-45) → [46](#ch-46)

### 按模型系列反查（覆盖仓库全部 16 个系列）

| 系列 | 涉及的核心看点 | 对应章节 |
| --- | --- | --- |
| **GPT** | GPT-2 从零实现、GPT-3/4 Scaling、InstructGPT、GPT-4o、o1、o3/o4-mini、GPT-5/6.2 系统卡 | [01](#ch-01) · [02](#ch-02) · [03](#ch-03) · [04](#ch-04) · [05](#ch-05) · [06](#ch-06) · [12](#ch-12) · [27](#ch-27) · [29](#ch-29) · [31](#ch-31) · [36](#ch-36) · [37](#ch-37) · [38](#ch-38) · [46](#ch-46) |
| **DeepSeek** | MLA、DeepSeekMoE、V3 (FP8/DualPipe/MTP)、R1 (GRPO)、V3.2-Exp/V3.2 (DSA)、V4/V4.1 (CSA2/CED/mHC) | [10](#ch-10) · [12](#ch-12) · [14](#ch-14) · [16](#ch-16) · [17](#ch-17) · [18](#ch-18) · [20](#ch-20) · [21](#ch-21) · [25](#ch-25) · [26](#ch-26) · [32](#ch-32) · [35](#ch-35) · [38](#ch-38) · [40](#ch-40) · [42](#ch-42) · [43](#ch-43) · [44](#ch-44) · [45](#ch-45) |
| **Qwen** | Qwen/Qwen1.5-MoE、Qwen2/2.5-1M、QwQ-32B、Qwen3 混合思考、Qwen3-Next、Qwen3.8-Flash-Next/Omni、Qwen4-Max | [09](#ch-09) · [13](#ch-13) · [17](#ch-17) · [24](#ch-24) · [25](#ch-25) · [30](#ch-30) · [32](#ch-32) · [34](#ch-34) · [37](#ch-37) · [43](#ch-43) · [44](#ch-44) · [45](#ch-45) · [46](#ch-46) |
| **Kimi** | k1.5、K2 (MuonClip/Agent)、Kimi Linear (KDA)、K2.5 (Agent Swarm)、K3 (LatentMoE/AttnRes) | [16](#ch-16) · [17](#ch-17) · [18](#ch-18) · [24](#ch-24) · [32](#ch-32) · [34](#ch-34) · [36](#ch-36) · [39](#ch-39) · [41](#ch-41) · [43](#ch-43) · [45](#ch-45) |
| **Llama** | LLaMA 现代 Block、Llama 2 (GQA/RLHF)、Llama 3 (数据/扩窗/对齐)、Llama 3.2 (端侧)、Llama 4 (早期融合) | [07](#ch-07) · [13](#ch-13) · [27](#ch-27) · [30](#ch-30) · [36](#ch-36) · [37](#ch-37) |
| **Gemma** | Gemma (GeGLU)、Gemma 2 (预训练蒸馏)、Gemma 3/3n (5:1 SWA/端侧)、Gemma 4 (Encoder-free/QAT/MTP) | [07](#ch-07) · [14](#ch-14) · [22](#ch-22) · [36](#ch-36) · [37](#ch-37) · [41](#ch-41) · [42](#ch-42) |
| **GLM** | GLM 空白填充、GLM-130B 稳定性、GLM-4 工具调用、GLM-4.5、GLM-5 (异步 RL slime)、GLM-5.4 | [14](#ch-14) · [15](#ch-15) · [34](#ch-34) · [35](#ch-35) · [38](#ch-38) · [46](#ch-46) |
| **MiniMax** | MiniMax-01 (Lightning Attention)、M1 (CISPO)、M2 (Forge/交错思考)、M3 (MSA) | [23](#ch-23) · [25](#ch-25) · [33](#ch-33) · [34](#ch-34) · [38](#ch-38) · [39](#ch-39) |
| **MiMo** | MiMo-7B (Mid-training)、MiMo-V2-Flash (5:1 SWA/MOPD)、MiMo-V2.6 (GRS/GAR/MOPD2) | [14](#ch-14) · [22](#ch-22) · [35](#ch-35) · [39](#ch-39) · [45](#ch-45) |
| **Mistral** | Mistral 7B (SWA)、Mistral NeMo (Tekken)、Mixtral 8×7B (MoE)、Mistral Large 4 | [13](#ch-13) · [17](#ch-17) · [22](#ch-22) · [46](#ch-46) |
| **Hunyuan** | Hunyuan-Large (专家 LR)、Hunyuan-A13B (MoE/双模)、TurboS (自适应推理)、Hy4 | [17](#ch-17) · [18](#ch-18) · [34](#ch-34) · [45](#ch-45) |
| **Gemini** | Gemini 1.0/1.5 (原生多模态/长文)、Gemini 2.5 / Deep Think、Gemini 4 Neon | [31](#ch-31) · [36](#ch-36) · [37](#ch-37) · [39](#ch-39) · [46](#ch-46) |
| **Claude** | Constitutional AI、Claude 3、Claude 3.7 Sonnet (混合思考)、Claude Opus 5.5 系统卡 | [09](#ch-09) · [29](#ch-29) · [34](#ch-34) · [36](#ch-36) · [46](#ch-46) |
| **gpt-oss** | Harmony 格式、Reasoning Effort、SWA 与原生 MXFP4 量化 | [34](#ch-34) · [41](#ch-41) |
| **Magistral** | 纯 RL 推理训练起点、长度与语言一致性奖励 | [33](#ch-33) · [34](#ch-34) |
| **Muse** | Muse Spark Open 与 Muse Ember 统一评测方法与跨模型可比性 | [46](#ch-46) |

## 附录 C：资料库范围与 HTML 交互规范

- **本地底本**：基于本仓库 [LLM/README.md](../LLM/README.md)（截至 2026-11-29，共 16 个系列、214 条主流模型资料，含 55 份 LaTeX 源码、70 份 PDF、89 份官方 HTML 快照）。本大纲已直接引用 **78 条本地条目**（覆盖全部 **55 / 55 份 LaTeX 源码**与 23 份关键 PDF / HTML 里程碑），搭配关键基础 arXiv 论文；另附两份中文译本 PDF（[deepseek-v2-zh.pdf](../output/pdf/deepseek-v2-zh.pdf)、[gpt-oss-120b-20b-model-card-zh.pdf](../output/pdf/gpt-oss-120b-20b-model-card-zh.pdf)）。[references.bib](references.bib) 中原有的 254 条完整 BibTeX 题录保持原样未改动。
- **正文已全部完成**：全书含 **1 篇[全书导读](preface.html)**（总览十篇的来龙去脉）、**10 篇分篇导读**（`part-01.html`–`part-10.html`，每篇开头用文字与插图慢慢串起前文与本篇各章）+ **46 章正文**（`chapter-01.html`–`chapter-46.html`），零外部 CDN 依赖、100% 离线可用。