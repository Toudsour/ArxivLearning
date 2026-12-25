# 从 GPT-2 到前沿 LLM：架构、训练与演进

> 面向工程师与学习者的 HTML 交互教程 · **10 篇 46 章** · 2019–2026 年的模型架构、训练方法与推理系统
> 
> **书籍首页**：[index.html](index.html) · **全书导读**：[preface.html](preface.html) · **交互版大纲**：[outline.html](outline.html) · **完整 BibTeX 题录**：[references.bib](references.bib) · **本地论文库**：[LLM/README.md](../LLM/README.md)

## 编写理念与阅读说明

- **按问题组织章节。** 每章先说明已有方法的适用范围，再分析新问题与解决方案。例如，先理解 KV Cache 的用途，再比较 GQA 和 MLA 如何减少缓存。
- **从例子推导原理。** 先用具体输入说明计算过程，再对照公式和张量形状。例子包括 SwiGLU 的中间宽度、MLA 的矩阵吸收、Online Softmax 的修正因子、DPO 的概率反例和 GRPO 的归一化偏差。
- **保留常用英文术语。** 正文使用 `Token`、`Embedding`、`KV Cache`、`Prefill`、`Decode` 等论文和源码中的常用表达，并在引入重要缩写时说明其含义，例如 Rotary Position Embedding（RoPE）。
- **通过交互示例检查理解。** 各章提供滑块、矩阵、甘特图或计算器，可以改变参数并观察输出、显存占用和调度时间的变化。
- **阅读基础与学习目标。** 建议具备 Python、微积分与线性代数基础。第 01 篇从头实现一个小型 GPT-2。后续各篇结合技术报告，练习还原计算步骤、估算资源需求和检查实验条件。

## 全书总览（10 篇 46 章）

| 阶段 | 篇目 | 主题 | 章节 | 解决的核心问题 |
| --- | --- | --- | --- | --- |
| 架构基础 | 第 01 篇 | [从零实现 GPT-2](#part-01) | 01–06 | 如何从预测下一个 Token 出发，实现一个可以训练和生成文本的 GPT-2？ |
| 架构基础 | 第 02 篇 | [现代 Transformer 架构升级](#part-02) | 07–11 | 模型规模与上下文长度增加时，如何兼顾训练稳定性、显存占用和计算效率？ |
| 规模扩展 | 第 03 篇 | [Scaling Laws 与预训练方法](#part-03) | 12–16 | 给定算力预算，如何选择模型规模、语料、训练阶段和优化器？ |
| 规模扩展 | 第 04 篇 | [MoE 与超大规模训练系统](#part-04) | 17–21 | 如何控制每个 Token 的计算量，并把训练任务分配给多张 GPU？ |
| 规模扩展 | 第 05 篇 | [长序列建模：线性、稀疏与混合 Attention](#part-05) | 22–26 | 怎样在长序列中减少注意力计算与缓存，同时保留检索能力？ |
| 模型应用 | 第 06 篇 | [Post-Training 与偏好对齐](#part-06) | 27–30 | 如何训练基础模型遵循指令，并利用偏好反馈改进回答？ |
| 模型应用 | 第 07 篇 | [深度推理、RLVR 与现代蒸馏](#part-07) | 31–35 | 如何利用可验证奖励训练推理模型，并把能力迁移给较小的模型？ |
| 模型应用 | 第 08 篇 | [多模态、Tool Use 与 Agent](#part-08) | 36–39 | 模型如何处理音视频、访问外部信息、使用工具和完成多步任务？ |
| 部署与评测 | 第 09 篇 | [推理加速与部署优化](#part-09) | 40–42 | 怎样在给定并发、延迟和成本要求下选择推理方案？ |
| 部署与评测 | 第 10 篇 | [2026 前沿架构与科学评测](#part-10) | 43–46 | 如何比较不同模型的设计，判断评测数据支持哪些结论？ |

## 详细大纲

<a id="part-01"></a>
### 第 01 篇　从零实现 GPT-2（第 01–06 章）

**[阅读第 01 篇导读 →](part-01.html)**

> 给定一段文字，模型如何计算下一个 Token 的概率？本篇用六章实现一个可以训练和生成文本的小型 GPT-2。

<a id="ch-01"></a>
#### 01　自回归语言模型与 Cross-Entropy Loss

**[阅读第 01 章正文 →](chapter-01.html)**

**核心问题**　模型如何预测下一个 Token？怎样衡量它给出的概率分布是否合理？

**章节导读**　翻译合同、补全 Python 代码或回答问题时，自回归大语言模型（Large Language Model，LLM）都要根据上文预测下一个 Token。本章从条件概率和对数出发，推导训练时使用的 Cross-Entropy Loss，并说明如何在一次前向传播中计算整段文本的损失。

- **01.1　Autoregressive 与条件概率**　用概率链式法则分解联合概率，用对数将连乘变为求和，避免长序列的数值下溢。
- **01.2　Token 是什么**　比较整词、字符和子词切分对词表大小与序列长度的影响。
- **01.3　Cross-Entropy Loss 与 Perplexity**　用两个 Top-1 预测相同的模型比较真实标签概率、负对数似然和困惑度。
- **01.4　输入与标签的错位对齐（Teacher Forcing）**　用长度为 T+1 的序列构造相差一个位置的输入与标签，解释一次前向传播如何并行计算各位置的损失。

- **交互演示**　【概率与损失】调整四个候选词的概率，比较损失曲线，再逐步查看每个位置能看到的输入和对应的标签。
- **核心参考**：[GPT-2 (2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)（[本地](../LLM/GPT/2019-02-14.%20GPT-2/paper.pdf)）

<a id="ch-02"></a>
#### 02　Tokenizer 与 Embedding：从文本到向量

**[阅读第 02 章正文 →](chapter-02.html)**

**核心问题**　中英文、空格、Emoji 和代码如何切分成 Token，再转换成向量？

**章节导读**　上一章把“小猫”“天气”当作给定的 Token。实际文本还包含英文缩写、生僻字、缩进空格、数字和 Emoji。本章介绍 GPT-2 如何用字节级 BPE 将文本编码为整数序列，再用 Embedding 和位置编码得到可供 Transformer 处理的向量。

- **02.1　Byte-level BPE 的合并过程**　从 256 种 UTF-8 字节开始，以 banana bandana 为例逐轮合并高频相邻对，区分训练与编码时的选择规则。
- **02.2　Pre-tokenization 与特殊 Token**　分析标点、空格、数字、中文和缩进的切分，并区分 SentencePiece、BPE 与 Unigram。
- **02.3　Token Embedding 查表**　推导按行查表与 One-Hot 矩阵乘法的等价性，计算 Embedding 的参数量。
- **02.4　Learned Positional Embedding**　以词序变化为例，说明 GPT-2 的绝对位置向量如何参与输入计算以及位置表的长度限制。

- **交互演示**　【BPE 合并】输入短句，查看 UTF-8 字节和每轮合并的相邻对，比较不同词表下的 Token 数。
- **核心参考**：[GPT-2 (2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)（[本地](../LLM/GPT/2019-02-14.%20GPT-2/paper.pdf)） · [BPE (Sennrich et al., 2015)](https://arxiv.org/abs/1508.07909) · [SentencePiece (2018)](https://arxiv.org/abs/1808.06226)

<a id="ch-03"></a>
#### 03　Self-Attention 与 Multi-Head Attention

**[阅读第 03 章正文 →](chapter-03.html)**

**核心问题**　模型如何利用上文，判断代词“它”可能指代哪个词？

**章节导读**　在“吃苹果”和“买苹果手机”中，相同 Token 的初始词向量相同，含义却取决于上下文。Self-Attention 用当前位置的 Query 与可见位置的 Key 计算匹配分数，再根据分数对 Value 加权求和。本章从三个 Token 的例子出发，推导缩放点积、因果掩码和多头注意力。

- **03.1　Q、K、V 的作用与矩阵计算**　分别投影 Q、K、V，以三个 Token 为例计算匹配分数和加权输出。
- **03.2　Scaled Dot-Product 与 Softmax**　从点积方差推导缩放系数，分析分数过大或过小时 Softmax 的表现。
- **03.3　Causal Mask 与未来信息泄漏**　对比 GPT-2 的因果注意力和 BERT 的双向注意力，说明掩码在归一化前生效的原因。
- **03.4　Multi-Head Attention (MHA)**　跟踪拆分多头、独立计算、拼接和输出投影各步的张量形状。

- **交互演示**　【Attention 热力图】选择 Query，切换注意力头和缩放规则，观察关闭 Causal Mask 后的权重变化。
- **核心参考**：[Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762) · [GPT-2 (2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)（[本地](../LLM/GPT/2019-02-14.%20GPT-2/paper.pdf)） · [BERT (2018)](https://arxiv.org/abs/1810.04805)

<a id="ch-04"></a>
#### 04　Transformer Block 的组成与计算顺序

**[阅读第 04 章正文 →](chapter-04.html)**

**核心问题**　Attention、FFN、残差连接与归一化如何配合，使信息和梯度能在多层网络中传递？

**章节导读**　第 03 章的 Multi-Head Attention（MHA）让每个位置都能汇总上文信息。接下来，模型还需要逐位置变换这些特征，并在多层网络中稳定传递信号和梯度。本章把 MHA、前馈网络（FFN）、残差连接和 LayerNorm 组合成 Decoder Block，最后接上输出头，计算 GPT-2 的参数量。

- **04.1　Residual Connection 与梯度传递**　从链式法则分析残差连接如何为梯度提供直接路径。
- **04.2　Pre-LN 与 Post-LN 的归一化位置**　对同一个四维向量计算 LayerNorm，再比较归一化位置对梯度尺度的影响。
- **04.3　FFN 与 GELU 激活函数**　推导两层投影与 GELU 的计算，解释 FFN 的键值记忆视角。
- **04.4　输出头、Weight Tying 与 GPT-2 参数手算**　按模块计算 GPT-2 Small 的参数量，比较共享与独立输出权重，说明残差投影的初始化。

- **交互演示**　【Decoder Block 数据流】点击子层查看张量形状，调整深度、宽度和权重绑定设置，比较各模块的参数占比。
- **核心参考**：[GPT-2 (2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)（[本地](../LLM/GPT/2019-02-14.%20GPT-2/paper.pdf)） · [Layer Normalization (2016)](https://arxiv.org/abs/1607.06450) · [Pre-LN vs Post-LN (2020)](https://arxiv.org/abs/2002.04745) · [GELU (2016)](https://arxiv.org/abs/1606.08415) · [Weight Tying (2016)](https://arxiv.org/abs/1608.05859)

<a id="ch-05"></a>
#### 05　反向传播、AdamW 与学习率调度

**[阅读第 05 章正文 →](chapter-05.html)**

**核心问题**　怎样根据预测误差计算梯度，更新随机初始化的模型参数？

**章节导读**　初始化后的 GPT-2 还没有学到文本规律。本章以一次参数更新为例，介绍如何计算 Cross-Entropy Loss、通过反向传播求梯度，并用 AdamW 更新权重。随后估算显存开销，讨论学习率调度、梯度裁剪与验证集评估。

- **05.1　从有限差分到反向传播**　通过有限差分核对局部梯度，再说明反向传播和梯度累积如何工作。
- **05.2　Adam 与 AdamW：一阶矩、二阶矩与 Decoupled Weight Decay**　比较 Adam 与 AdamW 的更新公式，并估算权重、梯度和优化器状态占用的显存。
- **05.3　Learning Rate Schedule 与 Gradient Clipping**　分析线性预热、余弦衰减和全局梯度范数裁剪的作用。
- **05.4　训练、验证、Overfitting 与完整训练循环**　通过初始损失、单批次过拟合和验证集损失检查训练流程，说明如何保存与恢复 Checkpoint。

- **交互演示**　【更新轨迹与学习率】在同一损失函数上比较三种优化器，再调整预热步数、峰值学习率和衰减比例。
- **核心参考**：[GPT-2 (2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)（[本地](../LLM/GPT/2019-02-14.%20GPT-2/paper.pdf)） · [Adam (2014)](https://arxiv.org/abs/1412.6980) · [AdamW (2017)](https://arxiv.org/abs/1711.05101)

<a id="ch-06"></a>
#### 06　文本生成中的 Sampling 策略与 KV Cache

**[阅读第 06 章正文 →](chapter-06.html)**

**核心问题**　模型如何逐步选择下一个 Token，并复用已经计算过的历史信息？

**章节导读**　训练时，目标序列是已知的，模型可以并行计算各位置的损失。生成时，模型需要先处理 Prompt，再把每次选出的 Token 追加到序列末尾。本章比较几种采样策略，分析 Prefill 和 Decode 的计算特点，并说明 KV Cache 如何减少重复计算。

- **06.1　解码与采样策略**　比较贪心解码、Temperature、Top-k 和 Top-p 对候选分布的影响。
- **06.2　Prefill 与 Decode 的计算特点**　分析处理整段输入和逐步生成时权重复用程度的差异，区分 TTFT 与 TPOT。
- **06.3　KV Cache：为什么不用重算历史？**　从因果掩码推导缓存可复用的条件，估算计算量和显存占用，再检查位置偏移和掩码形状。
- **06.4　GPT-2 的 Zero-shot 任务表现**　比较 GPT-2 的零样本评测，使用两项测试检查模型的因果性和缓存等价性。

- **交互演示**　【采样与缓存】调整温度和截断阈值，观察候选概率，再比较有无 KV Cache 时各步的计算量。
- **核心参考**：[GPT-2 (2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)（[本地](../LLM/GPT/2019-02-14.%20GPT-2/paper.pdf)） · [Top-p / Nucleus Sampling (2019)](https://arxiv.org/abs/1904.09751)

**本篇产出**　一个用 PyTorch 实现的小型 GPT-2（4 层、4 个头、隐藏维度 128），包含分词、训练、生成流程和两项单元测试，分别检查因果掩码与 KV Cache 的等价性。

<a id="part-02"></a>
### 第 02 篇　现代 Transformer 架构升级（第 07–11 章）

**[阅读第 02 篇导读 →](part-02.html)**

> GPT-2、LLaMA、Qwen 和 DeepSeek 的 Decoder Block 有相似的基本结构。当模型规模增至数百亿参数、上下文扩展到数万 Token 时，哪些设计需要调整？

<a id="ch-07"></a>
#### 07　升级 Decoder Block：RMSNorm、SwiGLU 与 QK-Norm

**[阅读第 07 章正文 →](chapter-07.html)**

**核心问题**　LLaMA 为什么用 RMSNorm 和 SwiGLU 替换 GPT-2 中的 LayerNorm 和 GELU？

**章节导读**　GPT-2 和 LLaMA 都在每层依次执行 Self-Attention 与 FFN。本章比较两者在归一化、门控和偏置项上的选择，推导参数量和计算量，再分析 QK-Norm 与 Logit Soft-Capping 如何控制 Attention 分数。

- **07.1　从 LayerNorm 到 RMSNorm**　比较中心化与均方根缩放的作用，分析 RMSNorm 如何减少归约和访存开销，以及混合精度下使用 FP32 的原因。
- **07.2　从 GELU 到 SwiGLU**　分析 GLU 的三矩阵投影结构。为保持与 GELU FFN 相近的参数量和矩阵乘法 FLOPs，推导中间宽度如何从 4d 调整为约 8d/3，并解释 LLaMA 为何向上对齐到 256 的倍数。
- **07.3　偏置项的取舍与残差分支的组织方式**　比较线性层是否保留 bias 对训练的影响，以及 PaLM 的并行分支与串行结构在通信次数和层内依赖上的差异。
- **07.4　QK-Norm 与 Logit Soft-Capping**　对比 Qwen3、Gemma 3 在点积前归一化 Q 和 K 的做法，以及 Gemma 2 在 Softmax 前用 tanh 限制分数的做法。

- **交互演示**　【Decoder Block 对比】切换 RMSNorm、SwiGLU、No-Bias、QK-Norm 和 Logit Soft-Capping，查看代码差异、参数量和矩阵乘法 FLOPs。
- **核心参考**：[RMSNorm (2019)](https://arxiv.org/abs/1910.07467) · [GLU Variants / SwiGLU (2020)](https://arxiv.org/abs/2002.05202) · [LLaMA (2023)](https://arxiv.org/abs/2302.13971v1)（[本地](../LLM/Llama/2023-02-27.%20LLaMA/README.md)） · [PaLM (2022)](https://arxiv.org/abs/2204.02311) · [Gemma (2024)](https://arxiv.org/abs/2403.08295)（[本地](../LLM/Gemma/2024-03-13.%20Gemma/README.md)） · [Gemma 2 (2024)](https://arxiv.org/abs/2408.00118v3)（[本地](../LLM/Gemma/2024-07-31.%20Gemma%202/README.md)）

<a id="ch-08"></a>
#### 08　旋转位置编码 RoPE：用二维旋转表达相对距离

**[阅读第 08 章正文 →](chapter-08.html)**

**核心问题**　如何让 Q 和 K 的点积反映两个 Token 的相对位置，又无需固定长度的位置表？

**章节导读**　GPT-2 的绝对位置表只有 1024 行。RoPE（Rotary Position Embedding）按绝对位置旋转 Q 和 K 的各对分量。点积中的位置项取决于相对位移，因此无需为每个位置单独学习一个向量。

- **08.1　绝对位置与相对位置**　将“昨天我买了苹果”整体移动若干位置，观察词语之间的相对位置。比较可学习位置表、正余弦位置编码和 ALiBi 的处理方式。
- **08.2　RoPE 的二维旋转推导**　将位置 m 的 Q 旋转 mθ，位置 n 的 K 旋转 nθ，推导两个向量的点积如何通过角度差表示相对位置。
- **08.3　不同频率如何表示不同尺度的距离？**　比较高频通道的局部分辨率和低频通道表示长距离的能力。分析将 RoPE base 从 10,000 增至 500,000 或更大时，各通道波长如何变化。
- **08.4　为什么 RoPE 仍有长度外推的限制？**　分析低频通道的分布外角度、多频率叠加和候选 Key 数量对 Attention 分数与权重的影响，并与 ALiBi 比较。

- **交互演示**　【二维旋转演示】调整 m、n 和频率通道，再同时平移两个位置。观察夹角、点积和多通道平均点积曲线。
- **核心参考**：[RoFormer / RoPE (2021)](https://arxiv.org/abs/2104.09864) · [ALiBi (2021)](https://arxiv.org/abs/2108.12409)

<a id="ch-09"></a>
#### 09　Context Window 的扩展与评估

**[阅读第 09 章正文 →](chapter-09.html)**

**核心问题**　在 4K 或 8K 序列上预训练的模型，如何扩展到 128K 甚至 1M？怎样判断它能有效利用多长的上下文？

**章节导读**　直接用 128K 序列从头预训练成本较高。常见做法是先用短序列预训练，再调整 RoPE 频率并用长文继续训练。扩展窗口后，还要检验模型能否检索和整合分散在文档各处的信息。

- **09.1　用 Position Interpolation (PI) 线性缩放位置**　以从 4K 扩展到 8K 为例，将 0 到 8192 的位置线性映射到 0 到 4096 的区间。分析内插为何更容易适应，以及统一缩放对局部分辨率的影响。
- **09.2　ABF、NTK-Aware 与 YaRN**　比较调整 RoPE base 和按频段内插（NTK-by-parts）的作用，解释 YaRN 如何用温度缩放缓解注意力权重分散的问题。
- **09.3　长文继续预训练与数据配比**　比较 Llama 3.1 和 Qwen2.5-1M 的训练阶段、ABF（Adjusted Base Frequency）设置和长短序列配比，区分训练时扩展和推理时外推。
- **09.4　名义长度与有效长度**　结合 Lost in the Middle 的 U 型准确率曲线与单针检索（NIAH）结果，分析如何用 RULER 的多针检索、多跳变量追踪和聚合任务评估有效长度。

- **交互演示**　【RoPE 波长对比】将扩展倍数从 1× 调到 32×，对比直接外推、PI、NTK-Aware 和 YaRN 在不同通道上的波长变化。
- **核心参考**：[Position Interpolation (2023)](https://arxiv.org/abs/2306.15595) · [YaRN (2023)](https://arxiv.org/abs/2309.00071) · [Lost in the Middle (2023)](https://arxiv.org/abs/2307.03172) · [RULER (2024)](https://arxiv.org/abs/2404.06654) · [Qwen2.5-1M (2025)](https://arxiv.org/abs/2501.15383v1)（[本地](../LLM/Qwen/2025-01-26.%20Qwen2.5-1M/README.md)） · [Qwen Technical Report (2023)](https://arxiv.org/abs/2309.16609)（[本地](../LLM/Qwen/2023-09-28.%20Qwen/README.md)） · [Claude 3 Model Card (2024)](https://www.anthropic.com/news/claude-3-family)（[本地](../LLM/Claude/2024-03-04.%20Claude%203/README.md)）

<a id="ch-10"></a>
#### 10　MQA、GQA 与 MLA 如何减少 KV Cache 占用？

**[阅读第 10 章正文 →](chapter-10.html)** · [KV Cache 计算器](chapter-10.html#calculator) · [矩阵吸收单步推演](chapter-10.html#steps)

**核心问题**　上下文越长、并发请求越多，为什么 GPU 的计算单元还有余量，生成速度却可能下降？

**章节导读**　模型处理完一份 32K Token 的合同后，仍需读取历史 K 和 V 才能继续生成。本章从第 06 章的 KV Cache 出发，估算单步 Decode 的读取量，再比较 MHA、MQA、GQA 和 MLA 分别缓存哪些数据。

- **10.1　用 Roofline 模型分析 Decode 的带宽限制**　计算每读写 1 字节数据能执行多少次浮点运算（Arithmetic Intensity），解释长 Prompt 的 Prefill 和逐 Token 的 Decode 为什么常受不同因素限制。
- **10.2　MQA 与 GQA 如何共享 K 和 V？**　MQA（Multi-Query Attention）让所有 Query 头共享一组 KV，GQA（Grouped-Query Attention）在组内共享。以 Llama 3 8B 的 32 个 Query 头和 8 组 KV 为例，再讨论如何用 Mean Pooling 和 Uptraining 转换 MHA 权重。
- **10.3　MLA (Multi-Head Latent Attention) 的核心思想**　DeepSeek-V2 为各头保留独立的投影矩阵。分析 512 维内容向量和 64 维位置键如何供 128 个头复用。
- **10.4　Matrix Absorption 与 Decoupled RoPE**　利用矩阵乘法结合律，将 W_UK 的计算移到 Q 侧、W_UV 的计算移到输出侧。解释随位置变化的旋转矩阵为什么会影响合并，以及独立的 64 维位置分支如何解决这一问题。

- **交互演示**　【KV Cache 计算器与矩阵吸收推演】调节序列长度、Batch Size 和 GQA 组数，比较四种机制的显存占用。逐步查看 MLA 如何调整矩阵相乘的顺序。
- **核心参考**：[MQA (Shazeer, 2019)](https://arxiv.org/abs/1911.02150) · [GQA (2023)](https://arxiv.org/abs/2305.13245) · [DeepSeek-V2 (2024)](https://arxiv.org/abs/2405.04434v5)（[本地](../LLM/DeepSeek/2024-05-07.%20DeepSeek-V2/README.md)）

<a id="ch-11"></a>
#### 11　FlashAttention 如何减少显存读写？

**[阅读第 11 章正文 →](chapter-11.html)**

**核心问题**　如何在保持 Attention 数学定义不变的前提下，把中间结果的显存占用从 O(N²) 降到 O(N)，同时提高计算效率？

**章节导读**　常规 Attention 实现需要在显存（HBM）中反复读写 N×N 的分数和权重矩阵。FlashAttention 根据存储层级安排计算顺序，在片上 SRAM 中分块计算，用 Online Softmax 更新结果，反向传播时再重算所需的权重。

- **11.1　GPU 存储层级中的 HBM 与 SRAM**　比较 HBM 和片上 SRAM 的容量与带宽，计算分数矩阵 S 和权重矩阵 P = Softmax(S) 带来的显存读写量。
- **11.2　Online Softmax 如何逐块更新结果？**　维护当前最大值 m，遇到更大的分数时，用同一修正因子更新此前的分母和未归一化加权和。
- **11.3　Tiling（分块）与前向融合**　将 Q、K、V 分块，在片上完成矩阵乘法、Mask、Online Softmax 和加权求和。比较 FA-1 与 FA-2 的循环顺序和读写量。
- **11.4　反向传播中的重计算与 FlashAttention-3 的优化**　前向保存每行的 logsumexp，反向按需重算注意力权重。分析 FlashAttention-3 在 Hopper 架构上如何利用异步执行、流水线和 FP8 量化提高吞吐量。

- **交互演示**　【Online Softmax 分步计算】将 6 个分数分成 3 块，全局最大值放在最后一块。观察修正因子如何作用于此前的累加结果，并和标准 Softmax 的加权求和结果比较。
- **核心参考**：[FlashAttention (2022)](https://arxiv.org/abs/2205.14135) · [Online Softmax (2018)](https://arxiv.org/abs/1805.02867) · [FlashAttention-3 (2024)](https://arxiv.org/abs/2407.08608)

**本篇产出**　一张 GPT-2、Llama 3 与 DeepSeek-V2 的架构对照表，列出组件差异、权重复用条件和对显存与速度的影响。

<a id="part-03"></a>
### 第 03 篇　Scaling Laws 与预训练方法（第 12–16 章）

**[阅读第 03 篇导读 →](part-03.html)**

> 给定一笔 GPU 预算，模型应该有多少参数、使用多少训练数据？规模确定后，还要安排训练阶段，选择优化器，并监测训练是否稳定。

<a id="ch-12"></a>
#### 12　Scaling Laws 与预训练算力分配

**[阅读第 12 章正文 →](chapter-12.html)**

**核心问题**　GPT-3 用约 300B Token 训练了 175B 参数。为什么一些 8B 模型的训练数据量却超过 15T Token？

**章节导读**　训练一个更大的模型和让较小的模型学习更多 Token，都需要算力。两者怎样分配才能降低验证集损失？本章从 Dense Transformer 的计算量出发，比较 Kaplan 与 Chinchilla 的估算方法，再把数据质量和上线后的推理需求纳入分析。

- **12.1　Kaplan Scaling Laws 与 GPT-3**　推导 Dense 模型的 6ND 估算式，用 GPT-3 的参数量与数据量分析适用范围。
- **12.2　Chinchilla Compute-Optimal 定律**　在固定预算下推导模型规模与训练 Token 数的配比，分析数据质量和实验设置对指数的影响。
- **12.3　Inference-Optimal 与 Over-training**　比较仅计训练和计入后续推理时的成本，说明较小模型使用更多数据的条件。
- **12.4　模型规模、上下文学习与 Induction Heads**　从 GPT-3 的上下文示例实验和 Induction Heads 分析模型如何利用提示中的规律。

- **交互演示**　【算力试算器】调整参数量和训练数据量，比较 6ND、每参数 Token 数、Chinchilla 参考值和预估 GPU 天数。
- **核心参考**：[Scaling Laws (Kaplan et al., 2020)](https://arxiv.org/abs/2001.08361) · [GPT-3 (2020)](https://arxiv.org/abs/2005.14165v4)（[本地](../LLM/GPT/2020-05-28.%20GPT-3/README.md)） · [Chinchilla (2022)](https://arxiv.org/abs/2203.15556) · [DeepSeek LLM (2024)](https://arxiv.org/abs/2401.02954v1)（[本地](../LLM/DeepSeek/2024-01-05.%20DeepSeek%20LLM/README.md)） · [Induction Heads (Olsson et al., 2022)](https://arxiv.org/abs/2209.11895) · [GPT-4 Technical Report (2023)](https://arxiv.org/abs/2303.08774)（[本地](../LLM/GPT/2023-03-15.%20GPT-4/README.md)）

<a id="ch-13"></a>
#### 13　预训练数据的筛选、去重与配比

**[阅读第 13 章正文 →](chapter-13.html)**

**核心问题**　同样使用 10 万亿 Token 预训练，语料质量和配比会怎样影响模型表现？

**章节导读**　上一章讨论了训练需要多少 Token。本章考察这些 Token 来自哪里。以公开网页为例，我们依次分析正文提取、质量过滤、去重和领域配比，再用 Bits-Per-Byte 比较采用不同词表的模型。

- **13.1　网页抓取、提取与过滤（FineWeb / DCLM）**　比较 FineWeb 与 DCLM 的正文提取、语言识别、规则过滤和质量分类。
- **13.2　多层级去重与数据重复的代价**　区分精确、近似和语义去重，分析重复数据与评测污染的影响。
- **13.3　Domain Mixing 与领域采样权重**　对比 GPT-3 和 Llama 3 的采样比例，了解 DoReMi 如何通过代理模型调整领域权重。
- **13.4　Tokenizer 压缩率与多语公平性**　计算同一文本的 PPL 与 BPB，解释分词粒度如何影响跨模型评估。

- **交互演示**　【语料筛选与 BPB 换算】查看样本被保留或剔除的原因，再调整 Token 数和损失，比较 PPL 与 BPB。
- **核心参考**：[FineWeb (2024)](https://arxiv.org/abs/2406.17557) · [DataComp-LM / DCLM (2024)](https://arxiv.org/abs/2406.11794) · [DoReMi (2023)](https://arxiv.org/abs/2305.10429) · [Qwen2 (2024)](https://arxiv.org/abs/2407.10671v4)（[本地](../LLM/Qwen/2024-07-15.%20Qwen2/README.md)） · [Llama 3 / 3.1 (2024)](https://arxiv.org/abs/2407.21783v3)（[本地](../LLM/Llama/2024-07-31.%20Llama%203%20and%203.1/README.md)） · [Qwen Technical Report (2023)](https://arxiv.org/abs/2309.16609)（[本地](../LLM/Qwen/2023-09-28.%20Qwen/README.md)） · [Mistral NeMo (2024)](https://mistral.ai/news/mistral-nemo/)（[本地](../LLM/Mistral/2024-07-18.%20Mistral%20NeMo/README.md)）

<a id="ch-14"></a>
#### 14　分阶段预训练与 Mid-training

**[阅读第 14 章正文 →](chapter-14.html)**

**核心问题**　为什么在预训练的不同阶段调整数据配比、序列长度和学习率？

**章节导读**　确定训练预算和语料来源后，还要决定预测目标、数据顺序和学习率如何随训练进度变化。本章从下一 Token 预测出发，比较代码补全、多 Token 预测、分阶段训练和预训练蒸馏的设计。

- **14.1　训练目标的变体：NTP、GLM 与 FIM**　比较 GLM 的二维位置编码与 FIM 的样本重排，分析 PSM 和 SPM 对缓存复用的影响。
- **14.2　MTP (Multi-Token Prediction) 作为预训练信号**　比较并行输出头与 DeepSeek-V3 的串行预测，计算附加模块的张量形状。
- **14.3　WSD 与 Mid-training（中期训练 / 退火）**　分析 Multi-Step、WSD 与 Cosine 的适用条件，并对照不同训练阶段的语料和序列长度。
- **14.4　预训练阶段的小模型蒸馏**　以 Gemma 2 为例，解释教师分布提供的监督信息，以及在线计算和离线保存的成本。

- **交互演示**　【补全与训练阶段】模拟光标处新增代码，比较 PSM 和 SPM 的缓存复用，再切换训练方案查看各阶段的学习率与数据配比。
- **核心参考**：[GLM (2021)](https://arxiv.org/abs/2103.10360v2)（[本地](../LLM/GLM/2021-03-18.%20GLM/README.md)） · [MiniCPM / WSD (2024)](https://arxiv.org/abs/2404.06395) · [Gemma 2 (2024)](https://arxiv.org/abs/2408.00118v3)（[本地](../LLM/Gemma/2024-07-31.%20Gemma%202/README.md)） · [MiMo-7B (2025)](https://arxiv.org/abs/2505.07608v2)（[本地](../LLM/MiMo/2025-05-12.%20MiMo-7B/README.md)） · [GLM-4.5 (2025)](https://arxiv.org/abs/2508.06471v1)（[本地](../LLM/GLM/2025-08-08.%20GLM-4.5/README.md)） · [DeepSeek-V3 (2024)](https://arxiv.org/abs/2412.19437v2)（[本地](../LLM/DeepSeek/2024-12-27.%20DeepSeek-V3/README.md)）

<a id="ch-15"></a>
#### 15　训练稳定性、Loss Spike 与超参数迁移

**[阅读第 15 章正文 →](chapter-15.html)**

**核心问题**　小规模实验中表现稳定的配置，为什么在扩大模型后可能出现 Loss Spike 或梯度异常？

**章节导读**　一次大规模预训练可能持续数周。若损失突然升高（Loss Spike），应如何区分数值误差、数据问题和硬件异常？本章以 OPT-175B 和 GLM-130B 等模型的记录为例，分析监控与恢复方法，再介绍如何用 μP 将小模型上的超参数迁移到大模型。

- **15.1　FP16 与 BF16 的精度和动态范围**　比较指数和尾数位宽，计算 Softmax 上溢和微小权重更新被舍入的条件。
- **15.2　Loss Spike 的成因与恢复方法**　结合 OPT、GLM 与 DeepSeek 的训练记录，比较梯度缩放、路由调整和 z-loss。
- **15.3　监控面板与排查思路**　根据梯度、激活、注意力分数和优化器状态定位异常，区分算法与硬件因素。
- **15.4　μP (Maximal Update Parametrization) 超参数迁移**　分析宽度变化对单步更新的影响，用 μP 和 Coordinate Check 验证跨规模迁移。

- **交互演示**　【精度与超参数】输入边界值查看不同格式的舍入结果，再调节网络宽度，比较 SP 和 μP 的更新尺度。
- **核心参考**：[BF16 Study (2019)](https://arxiv.org/abs/1905.12322) · [GLM-130B (2022)](https://arxiv.org/abs/2210.02414v2)（[本地](../LLM/GLM/2022-10-05.%20GLM-130B/README.md)） · [OPT (2022)](https://arxiv.org/abs/2205.01068) · [ST-MoE (2022)](https://arxiv.org/abs/2202.08906) · [μP (Yang et al., 2022)](https://arxiv.org/abs/2203.03466)

<a id="ch-16"></a>
#### 16　矩阵级优化器 Muon 与 MuonClip

**[阅读第 16 章正文 →](chapter-16.html)**

**核心问题**　Muon 如何利用梯度矩阵的结构更新权重？它与 AdamW 在计算和稳定性上有何差异？

**章节导读**　AdamW 为权重矩阵中的每个元素分别调整步长。如果把矩阵看作整体的线性变换，能否根据不同方向上的更新幅度来调整它？本章从奇异值分解出发，介绍 Muon、Newton-Schulz 迭代和 MuonClip，并结合 Moonlight、Kimi K2、DeepSeek-V4 和 Kimi K3 的训练配置分析实现成本。

- **16.1　AdamW 的逐元素更新与 Muon 的矩阵更新**　比较逐元素更新和谱范数约束下的矩阵更新，分析动量和优化器状态。
- **16.2　用 Newton-Schulz 迭代近似正交化**　用多项式迭代近似半正交化，比较五步迭代与混合迭代的条件数和计算成本。
- **16.3　MuonClip 与 QK-Clip 如何限制注意力分数？**　分析 Kimi K2 如何按头限制过大的注意力分数，并处理 MLA 的共享位置键。
- **16.4　工程细节：形状缩放、Per-Head Muon 与切换**　比较 RMS 匹配、按头正交化和分布式矩阵布局，讨论在预训练和后训练之间切换优化器的条件。

- **交互演示**　【奇异值与裁剪】逐步比较不同多项式对奇异值谱的影响，再调节 QK-Clip 阈值查看各头的缩放系数。
- **核心参考**：[Muon / Moonlight (2025)](https://arxiv.org/abs/2502.16982) · [Kimi K2 (2025)](https://arxiv.org/abs/2507.20534v2)（[本地](../LLM/Kimi/2025-07-28.%20Kimi%20K2/README.md)） · [The Polar Express (2025)](https://arxiv.org/abs/2505.16932) · [DeepSeek-V4 (2026)](https://arxiv.org/abs/2606.19348v1)（[本地](../LLM/DeepSeek/2026-04-26.%20DeepSeek-V4/README.md)） · [Kimi K3 (2026)](https://arxiv.org/abs/2607.24653v2)（[本地](../LLM/Kimi/2026-07-27.%20Kimi%20K3/README.md)） · [Adam to Muon Switching (2026)](https://arxiv.org/abs/2605.10468)

**本篇产出**　一份固定预算的预训练方案，涵盖 6ND 计算量估算、数据配比、WSD 学习率调度和 Loss Spike 监测。

<a id="part-04"></a>
### 第 04 篇　MoE 与超大规模训练系统（第 17–21 章）

**[阅读第 04 篇导读 →](part-04.html)**

> 模型总参数量达到数千亿甚至万亿级时，如何控制每个 Token 的计算量？本篇从 MoE 的专家路由出发，分析大规模训练中的显存、通信和数值精度。

<a id="ch-17"></a>
#### 17　MoE 的稀疏激活与专家路由

**[阅读第 17 章正文 →](chapter-17.html)**

**核心问题**　一个总参数量达到万亿级的模型，为什么每个 Token 只需激活其中数百亿个参数？

**章节导读**　Dense Transformer 的 FFN 对每个 Token 使用同一组权重。增加 FFN 参数量通常会增加每个 Token 的计算量。混合专家模型（Mixture-of-Experts，MoE）把 FFN 划分为多个专家，由 Router 为每个 Token 选择其中一部分。这样，模型总参数量与单次计算涉及的参数量就可以分别调整。

- **17.1　稀疏门控 MoE 的基本结构**　根据 Router 分数选择专家并汇总输出，区分总参数、激活参数和实际读取的权重。
- **17.2　从 Switch Transformer 到 Mixtral**　比较 Top-1 与 Top-2 路由，逐项计算 Mixtral 8×7B 的参数量。
- **17.3　DeepSeekMoE 的细粒度拆分与共享专家**　分析细粒度拆分如何改变专家组合数，以及共享专家怎样减少冗余。
- **17.4　LatentMoE 的低维专家计算**　以 Kimi K3 为例，估算低维路由对通信和访存的影响，并介绍两种控制激活幅度的机制。

- **交互演示**　【专家路由】切换 MoE 配置，查看各 Token 的路由权重、专家负载和总参数量。
- **核心参考**：[Switch Transformer (2021)](https://arxiv.org/abs/2101.03961) · [Mixtral 8x7B (2024)](https://arxiv.org/abs/2401.04088v1)（[本地](../LLM/Mistral/2024-01-08.%20Mixtral%208x7B/README.md)） · [DeepSeekMoE (2024)](https://arxiv.org/abs/2401.06066v1)（[本地](../LLM/DeepSeek/2024-01-11.%20DeepSeekMoE/README.md)） · [DeepSeek-V2 (2024)](https://arxiv.org/abs/2405.04434v5)（[本地](../LLM/DeepSeek/2024-05-07.%20DeepSeek-V2/README.md)） · [LatentMoE (2026)](https://arxiv.org/abs/2601.18089) · [Kimi K3 (2026)](https://arxiv.org/abs/2607.24653v2)（[本地](../LLM/Kimi/2026-07-27.%20Kimi%20K3/README.md)） · [Qwen1.5-MoE (2024)](https://qwenlm.github.io/blog/qwen-moe/)（[本地](../LLM/Qwen/2024-03-28.%20Qwen1.5-MoE/README.md)） · [Hunyuan-A13B (2025)](https://arxiv.org/abs/2609.27284)（[本地](../LLM/Hunyuan/2025-06-26.%20Hunyuan-A13B/README.md)）

<a id="ch-18"></a>
#### 18　MoE 的负载均衡与路由塌缩

**[阅读第 18 章正文 →](chapter-18.html)**

**核心问题**　当大部分 Token 被分配给少数专家时，如何平衡负载并保留专家分工？

**章节导读**　如果少数专家在训练初期获得更多 Token，它们就有更多机会更新，Router 随后可能更频繁地选择这些专家。这种反馈可能导致路由塌缩（Routing Collapse）。本章分析如何平衡各专家的负载，同时保留 Router 根据输入选择专家的能力。

- **18.1　Capacity Factor 与 Token Dropping**　计算固定容量下的 Token 丢弃和空位开销，比较 Dropless 与 Recycle Routing。
- **18.2　Auxiliary Loss 的代价**　分析负载比例和可微路由概率如何组成辅助损失，以及均衡目标与任务目标之间的梯度冲突。
- **18.3　DeepSeek-V3 的 Auxiliary-Loss-Free 策略**　区分带偏置的专家筛选和无偏置的输出加权，说明全局负载与序列内均衡的关系。
- **18.4　Kimi K3 的 Quantile Balancing 与专家学习率**　根据入选阈值和分数分布调整偏置，比较共享专家与路由专家的有效批大小。

- **交互演示**　【负载模拟】改变 Token 偏斜程度，逐步比较动态偏置和辅助损失对路由与负载的影响。
- **核心参考**：[ST-MoE (2022)](https://arxiv.org/abs/2202.08906) · [Auxiliary-Loss-Free Balancing (2024)](https://arxiv.org/abs/2408.15664) · [MegaBlocks (2022)](https://arxiv.org/abs/2211.15841) · [DeepSeek-V3 (2024)](https://arxiv.org/abs/2412.19437v2)（[本地](../LLM/DeepSeek/2024-12-27.%20DeepSeek-V3/README.md)） · [Hunyuan-Large (2024)](https://arxiv.org/abs/2411.02265v3)（[本地](../LLM/Hunyuan/2024-11-04.%20Hunyuan-Large/README.md)） · [Kimi K3 (2026)](https://arxiv.org/abs/2607.24653v2)（[本地](../LLM/Kimi/2026-07-27.%20Kimi%20K3/README.md)）

<a id="ch-19"></a>
#### 19　大模型训练中的分布式并行

**[阅读第 19 章正文 →](chapter-19.html)**

**核心问题**　一个 70B 模型的 FP32 权重、梯度和 AdamW 状态合计超过 1 TB。如何用显存为 80 GB 的 GPU 组成训练集群？

**章节导读**　训练一个 70B 模型时，单卡显存可能连完整的优化器状态都放不下。哪些数据可以分片，哪些必须在用到时汇总？本章先估算显存需求，再用四张 GPU 上的数据分布说明集合通信，最后比较数据、张量、流水线、上下文和专家并行。

- **19.1　权重、梯度、优化器和激活的显存占用**　估算模型状态和激活占用，比较完整重算与选择性重算。
- **19.2　四种通信原语与 DP / ZeRO / FSDP**　以四张 GPU 为例解释集合通信，对比 DDP、ZeRO 不同阶段和 FSDP。
- **19.3　TP（Tensor Parallelism）与 PP（Pipeline Parallelism）**　推导列切分与行切分如何配合，并计算流水线并行的空闲比例。
- **19.4　上下文并行、专家并行与五维并行配置**　比较长序列和稀疏专家训练中的 CP、EP 与数据并行配置。

- **交互演示**　【显存计算器】切换模型配置、并行度与 ZeRO 阶段，估算单卡的静态状态和可用于激活的显存。
- **核心参考**：[ZeRO (2019)](https://arxiv.org/abs/1910.02054) · [Megatron-LM (2019)](https://arxiv.org/abs/1909.08053) · [Megatron-LM 3D Parallelism (2021)](https://arxiv.org/abs/2104.04473) · [Ring Attention (2023)](https://arxiv.org/abs/2310.01889) · [Selective Activation Recomputation (2022)](https://arxiv.org/abs/2205.05198)

<a id="ch-20"></a>
#### 20　DualPipe 与计算、通信重叠

**[阅读第 20 章正文 →](chapter-20.html)**

**核心问题**　MoE 的专家并行需要跨节点通信。如何安排计算和数据传输，减少 GPU 的等待时间？

**章节导读**　第 19 章介绍了 DeepSeek-V3 的 64 路专家并行。它减少了层内张量并行的同步需求，却增加了跨节点 All-to-All 通信。本章分别讨论如何通过节点受限路由减少传输量、拆分反向计算减少流水线空闲，以及用 DualPipe 使计算与通信重叠。

- **20.1　MoE 的 All-to-All 通信瓶颈与 Node-Limited Routing**　比较节点内与节点间带宽，计算限制目标节点数和分层转发对通信量的影响。
- **20.2　把反向传播拆成 Bx 和 Bw（Zero Bubble）**　分析输入梯度与权重梯度的依赖，说明如何利用空闲时段计算权重梯度。
- **20.3　DualPipe 双向流水线**　比较双向调度的计算与通信重叠、峰值激活和权重副本成本。
- **20.4　系统与算子协同：SM 划分、Warp Specialization 与 2026 演进**　以 H800 的 SM 分工与 Warp Specialization 为例，分析通信内核和矩阵计算的资源竞争。

- **交互演示**　【调度甘特图】改变微批次数和通信成本，对比 GPipe、1F1B、Zero Bubble 与 DualPipe 的等待时间。
- **核心参考**：[GPipe (2018)](https://arxiv.org/abs/1811.06965) · [Zero Bubble Pipeline Parallelism (2024)](https://arxiv.org/abs/2401.10241) · [DeepSeek-V3 (2024)](https://arxiv.org/abs/2412.19437v2)（[本地](../LLM/DeepSeek/2024-12-27.%20DeepSeek-V3/README.md)） · [DeepSeek-V4 (2026)](https://arxiv.org/abs/2606.19348v1)（[本地](../LLM/DeepSeek/2026-04-26.%20DeepSeek-V4/README.md)） · [UltraEP (2026)](https://arxiv.org/abs/2606.04101)

<a id="ch-21"></a>
#### 21　FP8 混合精度训练与数值稳定性

**[阅读第 21 章正文 →](chapter-21.html)**

**核心问题**　FP8 的表示范围和精度有限。训练 671B 参数的模型时，如何控制量化误差？

**章节导读**　在 Hopper GPU 上，FP8 矩阵乘法的理论峰值是 BF16 的两倍，低精度存储也能减少激活和通信数据量。训练能否从中受益，取决于量化与累加误差。本章以 DeepSeek-V3 为例，分析哪些运算适合 FP8，哪些环节需要更高精度。

- **21.1　FP8 的两种格式 E4M3 和 E5M2**　比较 E4M3 和 E5M2 的指数、尾数与特殊值表示，说明 DeepSeek-V3 的格式选择。
- **21.2　细粒度量化如何限制离群值的影响？**　从一个离群值的重构误差推导激活和权重使用不同分组粒度的原因。
- **21.3　高精度累加与混合精度分工**　分析每 128 个元素进行一次 FP32 累加的作用，列出保留较高精度的计算。
- **21.4　低精度通信与数值确定性**　对比 Dispatch 和 Combine 的精度选择，说明运算顺序如何影响可复现性，并汇总 DeepSeek-V3 的训练流程。

- **交互演示**　【FP8 分组实验】调整离群值的幅度和位置，对比逐张量与分组缩放后的重构误差。
- **核心参考**：[DeepSeek-V3 (2024)](https://arxiv.org/abs/2412.19437v2)（[本地](../LLM/DeepSeek/2024-12-27.%20DeepSeek-V3/README.md)） · [FP8-LM / Trillion-Token FP8 (2024)](https://arxiv.org/abs/2409.12517) · [DeepSeek-V4 (2026)](https://arxiv.org/abs/2606.19348v1)（[本地](../LLM/DeepSeek/2026-04-26.%20DeepSeek-V4/README.md)）

**本篇产出**　一张以 DeepSeek-V3 为例的训练流程图，标明各设备的显存分配、并行组的通信范围，以及 DualPipe 和 FP8 的作用。

<a id="part-05"></a>
### 第 05 篇　长序列建模：线性、稀疏与混合 Attention（第 22–26 章）

**[阅读第 05 篇导读 →](part-05.html)**

> 处理百万 Token 的上下文时，模型要保留哪些历史信息？每一步又需要访问其中多少？本篇从状态压缩和按需检索两个角度，比较长序列建模方案。

<a id="ch-22"></a>
#### 22　Sliding Window 与 Attention Sink

**[阅读第 22 章正文 →](chapter-22.html)**

**核心问题**　如果每层只能访问最近的 4096 个 Token，更早的信息还能影响当前输出吗？

**章节导读**　FlashAttention 减少了中间矩阵的读写，MLA 减少了单个 Token 的缓存量。全量 Self-Attention 的计算量仍随序列长度平方增长。若把每层的访问范围限制在最近的 W 个 Token 内，计算和存储分别能减少多少？哪些信息可能因此丢失？

- **22.1　Sliding Window Attention (SWA) 与感受野叠加**　分析窗口宽度和层数如何决定理论感受野，计算环形缓冲区的显存占用。
- **22.2　Attention Sink 与序列开头的权重**　解释移除初始位置如何影响归一化，比较保留初始 Token 和使用可学习 Sink 的做法。
- **22.3　Hybrid SWA：局部层与全局层交替**　结合 Gemma 3 与 MiMo-V2-Flash 的消融实验，比较窗口大小、全局层比例与检索效果。

- **交互演示**　【滑动窗口】改变窗口宽度、层数和初始位置的保留策略，观察感受野、权重分布及缓存需求。
- **核心参考**：[Mistral 7B (2023)](https://arxiv.org/abs/2310.06825v1)（[本地](../LLM/Mistral/2023-10-10.%20Mistral%207B/README.md)） · [StreamingLLM (2023)](https://arxiv.org/abs/2309.17453) · [Gemma 3 (2025)](https://arxiv.org/abs/2503.19786v1)（[本地](../LLM/Gemma/2025-03-25.%20Gemma%203/README.md)） · [MiMo-V2-Flash (2026)](https://arxiv.org/abs/2601.02780v2)（[本地](../LLM/MiMo/2026-01-06.%20MiMo-V2-Flash/README.md)）

<a id="ch-23"></a>
#### 23　SSM 与 Linear Attention 的状态表示

**[阅读第 23 章正文 →](chapter-23.html)**

**核心问题**　如何用大小固定的状态记录历史信息，使推理时的状态占用不随序列长度增长？

**章节导读**　全量注意力保留每个历史位置的 Key 和 Value。循环神经网络（RNN）则把已读信息汇总到固定大小的状态中，生成时只更新状态。怎样同时保留递推的存储优势和矩阵计算的并行性？本章从 Linear Attention 和状态空间模型（SSM）两种方法入手。

- **23.1　Linear Attention 与矩阵乘法结合律**　比较两种矩阵相乘顺序的计算量，推导固定大小状态的递推式。
- **23.2　Lightning Attention 与 Chunkwise 并行**　分离块内的因果计算和块间的递推更新，分析 MiniMax-01 的混合层配置。
- **23.3　Mamba：Selective SSM 的选择性遗忘**　从 SSM 的离散化开始，解释输入相关的读写与衰减，再推导 Mamba-2 的 SSD 表示。
- **23.4　固定大小状态的容量限制**　用联想召回说明状态容量和数值精度的限制，比较混合架构与更新规则的改进。

- **交互演示**　【矩阵与状态】调节序列长度和状态精度，观察中间张量形状、理论 FLOPs 与缓存大小。
- **核心参考**：[Transformers are RNNs (2020)](https://arxiv.org/abs/2006.16236) · [Lightning Attention-2 (2024)](https://arxiv.org/abs/2401.04658) · [MiniMax-01 (2025)](https://arxiv.org/abs/2501.08313v1)（[本地](../LLM/MiniMax/2025-01-14.%20MiniMax-01/README.md)） · [Mamba (2023)](https://arxiv.org/abs/2312.00752) · [Mamba-2 / SSD (2024)](https://arxiv.org/abs/2405.21060)

<a id="ch-24"></a>
#### 24　Gated DeltaNet 与 KDA 的状态更新

**[阅读第 24 章正文 →](chapter-24.html)**

**核心问题**　教室从 201 改为 302 后，怎样更新状态，减少旧信息对新答案的干扰？

**章节导读**　固定大小的状态矩阵可以汇总历史信息，但同一个键对应的值发生变化时，简单累加会保留旧值。Gated DeltaNet（GDN）和 Kimi Delta Attention（KDA）使用 Delta Rule。每次更新前先读出旧值，再根据目标值与旧值的差异修正状态。

- **24.1　累加更新与 Delta Rule**　用教室变更的例子计算旧值与目标值的差异，并解释 Delta Rule 与在线梯度下降的关系。
- **24.2　Gated DeltaNet 的标量遗忘门**　比较标量衰减和按键更新的作用，说明如何同时调整不同记录的保留程度。
- **24.3　Kimi Delta Attention (KDA)：更细粒度的通道门控**　用通道级衰减和短卷积区分不同时间尺度，分析 KDA 的分块计算。
- **24.4　线性层与全局注意力层的组合**　比较 GDN、KDA 与全局层的组合，讨论 NoPE 和层间混合的适用条件。

- **交互演示**　【状态更新】依次写入教室与日期，切换相关键和遗忘率，比较四种规则的读出误差。
- **核心参考**：[Parallelizing Linear Transformers / DeltaNet (2024)](https://arxiv.org/abs/2406.06484) · [Gated DeltaNet (2024)](https://arxiv.org/abs/2412.06464) · [Qwen3-Next (2025)](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct)（[本地](../LLM/Qwen/2025-09-11.%20Qwen3-Next/README.md)） · [Kimi Linear / KDA (2025)](https://arxiv.org/abs/2510.26692v2)（[本地](../LLM/Kimi/2025-10-30.%20Kimi%20Linear/README.md)）

<a id="ch-25"></a>
#### 25　Sparse Attention 的候选检索与计算

**[阅读第 25 章正文 →](chapter-25.html)**

**核心问题**　保留历史信息时，如何只对与当前 Query 相关的一部分位置计算 Attention？

**章节导读**　Linear Attention 将历史信息压缩到固定大小的状态中。Sparse Attention 则保留历史位置的表示，按查询选择参与计算的候选。以 DeepSeek、MiniMax 和 Qwen 的方案为例，轻量索引器先选出 Top-k 候选，主 Attention 再对这些位置计算权重。

- **25.1　两阶段稀疏的共同范式**　区分索引器打分和主注意力的计算量，用关键证据的召回率评估候选质量。
- **25.2　NSA、MoBA 与硬件友好的块级选择**　分析连续访存、分块矩阵乘法和 GQA 组内复用对实际速度的影响。
- **25.3　DeepSeek-V3.2 的 DSA (DeepSeek Sparse Attention)**　结合 MLA 的缓存复用，解释 Token 级选择、稠密预热与稀疏训练。
- **25.4　MiniMax-M3 的 MSA 与 Qwen3.8 的 QSA**　比较 MSA 的分组块选择、梯度隔离与 QSA 的索引微块压缩。

- **交互演示**　【两阶段检索】调整候选数和索引器质量，比较关键证据的召回率、最终权重与读取量。
- **核心参考**：[Native Sparse Attention (2025)](https://arxiv.org/abs/2502.11089) · [MoBA (2025)](https://arxiv.org/abs/2502.13189) · [DeepSeek-V3.2-Exp (2025)](https://raw.githubusercontent.com/deepseek-ai/DeepSeek-V3.2-Exp/main/DeepSeek_V3_2.pdf)（[本地](../LLM/DeepSeek/2025-09-29.%20DeepSeek-V3.2-Exp/README.md)） · [DeepSeek-V3.2 / DSA (2025)](https://arxiv.org/abs/2512.02556v1)（[本地](../LLM/DeepSeek/2025-12-02.%20DeepSeek-V3.2/README.md)） · [MiniMax-M3 MSA (2026)](https://arxiv.org/abs/2606.13392v2)（[本地](../LLM/MiniMax/2026-06-11.%20MiniMax-M3%20-%20MSA%20Architecture%20Report/README.md)） · [Qwen3.8-Flash-Next (2026)](https://arxiv.org/abs/2608.30320v1)（[本地](../LLM/Qwen/2026-08-26.%20Qwen3.8-Flash-Next/README.md)）

<a id="ch-26"></a>
#### 26　KV Cache 压缩与跨层复用：CSA 和 HCA

**[阅读第 26 章正文 →](chapter-26.html)**

**核心问题**　Top-k 检索减少了参与计算的位置。面对百万 Token 的上下文，如何进一步减少缓存占用？

**章节导读**　稀疏注意力减少了每个 Query 访问的位置，但索引器仍可能需要保留全部历史 KV。本章从单条记录的字节数、序列中的记录数和独立缓存的层数三个方面，分析 DeepSeek-V4 与 V4.1-Flash 如何组合序列压缩、跨层复用和 FP4 量化。

- **26.1　DeepSeek-V4：CSA 与 HCA 的混合压缩**　比较重叠门控压缩、重压缩全读与局部窗口，分析反向 RoPE 的作用。
- **26.2　跨层复用 KV 与索引**　区分共享 KV 与共享 Top-k 索引分别减少的成本。
- **26.3　DeepSeek-V4.1-Flash 的 CSA2：Full / Reindex / Reuse**　按网络层次分析 Full、Reindex 和 Reuse 如何配合，并说明分层稀疏索引器对候选数的限制。
- **26.4　FP4 KV Cache 与 SWA Bounded Replay**　推导每个 Token 890 字节的全局 KV 开销，区分运行时与持久化缓存并比较有界重放的取舍。

- **交互演示**　【跨层复用】选择具体层查看 KV 和索引的来源，再比较四代模型在百万 Token 下的缓存需求。
- **核心参考**：[DeepSeek-V4 (2026)](https://arxiv.org/abs/2606.19348v1)（[本地](../LLM/DeepSeek/2026-04-26.%20DeepSeek-V4/README.md)） · [Cross-Layer Attention (2024)](https://arxiv.org/abs/2405.12981) · [IndexCache (2026)](https://arxiv.org/abs/2603.12201) · [DeepSeek-V4.1-Flash (2026)](https://arxiv.org/abs/2609.19969v1)（[本地](../LLM/DeepSeek/2026-09-17.%20DeepSeek-V4.1-Flash/README.md)）

**本篇产出**　一张长上下文方案对照表，比较 SWA、SSM、Linear Attention、Delta Rule、稀疏检索与 CSA2 的计算量、状态大小、检索表现和实现要求。

<a id="part-06"></a>
### 第 06 篇　Post-Training 与偏好对齐（第 27–30 章）

**[阅读第 06 篇导读 →](part-06.html)**

> 基础模型学会了根据上文续写文本。要让它在对话中遵循指令、回答问题并适时结束，还需要哪些训练信号？

<a id="ch-27"></a>
#### 27　指令微调 SFT 与对话格式

**[阅读第 27 章正文 →](chapter-27.html)**

**核心问题**　预训练模型如何通过指令和回答示例学习何时作答、如何遵循指令？

**章节导读**　预训练模型看到“1. 法国的首都是哪里？”时，可能回答“巴黎”，也可能继续生成下一道题。本章介绍监督微调（Supervised Fine-Tuning，SFT）如何用示范回答调整这种行为，重点分析对话格式、损失计算范围和样本选择。

- **27.1　Chat Template 与 Special Tokens**　比较角色标记、消息边界和回答结束符的编码方式。
- **27.2　Response-Only Loss Mask**　按角色区分可见的输入和需要预测的标签，计算回答部分的平均损失。
- **27.3　FLAN 与 LIMA 的指令泛化实验**　比较 FLAN、InstructGPT、LIMA 和 Llama 2 的训练数据及泛化实验。
- **27.4　用 Rejection Sampling 筛选 SFT 数据**　说明如何从多次生成中筛选示范回答，并比较拒绝采样和偏好训练的信号。

- **交互演示**　【多轮对话掩码】在三种策略之间切换，查看每个位置的编号、标签和是否计入损失。
- **核心参考**：[InstructGPT (2022)](https://arxiv.org/abs/2203.02155v1)（[本地](../LLM/GPT/2022-03-04.%20InstructGPT/README.md)） · [FLAN (2021)](https://arxiv.org/abs/2109.01652) · [LIMA (2023)](https://arxiv.org/abs/2305.11206) · [Llama 2 (2023)](https://arxiv.org/abs/2307.09288v2)（[本地](../LLM/Llama/2023-07-18.%20Llama%202/README.md)） · [Llama 3 / 3.1 (2024)](https://arxiv.org/abs/2407.21783v3)（[本地](../LLM/Llama/2024-07-31.%20Llama%203%20and%203.1/README.md)）

<a id="ch-28"></a>
#### 28　参数高效微调：LoRA 与 QLoRA 的原理与取舍

**[阅读第 28 章正文 →](chapter-28.html)**

**核心问题**　全量微调 70B 模型需要数百 GB 显存。只训练少量新增参数能节省多少显存？

**章节导读**　用 AdamW 全量微调 70B 模型时，静态模型状态就可能超过 1 TiB。参数高效微调（Parameter-Efficient Fine-Tuning，PEFT）只更新部分参数。本章推导低秩适配（LoRA）如何减少梯度和优化器状态，再分析 QLoRA 如何通过 4 位存储降低冻结权重的显存需求。

- **28.1　LoRA 原理：W0 + (α / r) · BA**　从低秩假设推导更新式，分析非对称初始化和权重合并的条件。
- **28.2　秩 r、缩放系数 α 与目标层**　以 Llama 2 7B 为例，比较不同秩、缩放系数和目标层配置的参数量。
- **28.3　QLoRA 的 4 位基座与低秩更新**　计算 NF4、双重量化与分页优化器对存储和训练速度的影响。
- **28.4　LoRA 与全量微调的适用条件**　从任务适配、已有能力保留和部署方式三个角度比较低秩与全量微调。

- **交互演示**　【微调成本估算】调整秩、缩放和目标层，对比全量微调、LoRA 与 QLoRA 的可训练参数和静态显存。
- **核心参考**：[LoRA (2021)](https://arxiv.org/abs/2106.09685) · [QLoRA (2023)](https://arxiv.org/abs/2305.14314)

<a id="ch-29"></a>
#### 29　人类偏好对齐：RLHF、Reward Model 与 PPO

**[阅读第 29 章正文 →](chapter-29.html)**

**核心问题**　当两份回答在语法上都正确时，如何把人类对回答质量的判断转化为训练信号？

**章节导读**　SFT 用示范回答训练模型。若同一个问题有多份通顺的回答，怎样让模型利用人类对它们的排序？本章以 InstructGPT 为例，推导基于人类反馈的强化学习（RLHF）如何把偏好转化为奖励，再用 PPO 更新语言模型。

- **29.1　Reward Model 与 Bradley-Terry 损失**　用 Bradley-Terry 模型将成对偏好转为奖励分差，分析批次组织与分数校准。
- **29.2　PPO 中四个模型的职责与显存需求**　说明 Actor、Critic、Reference 和 Reward 的输入、输出、训练状态及显存需求。
- **29.3　Clipped Surrogate Objective 与 KL Penalty**　对正负优势分别计算 PPO 裁剪后的梯度，区分旧策略与参考策略。
- **29.4　Reward Hacking、Goodhart 定律与 Constitutional AI**　分析过度优化的表现，讨论更新偏好数据和使用显式原则提供反馈。

- **交互演示**　【PPO 裁剪曲线】改变优势、概率比、裁剪阈值和 KL 系数，观察零梯度区间。
- **核心参考**：[InstructGPT (2022)](https://arxiv.org/abs/2203.02155v1)（[本地](../LLM/GPT/2022-03-04.%20InstructGPT/README.md)） · [PPO (2017)](https://arxiv.org/abs/1707.06347) · [Reward Model Overoptimization (2022)](https://arxiv.org/abs/2210.10760) · [Constitutional AI (2022)](https://arxiv.org/abs/2212.08073)

<a id="ch-30"></a>
#### 30　DPO、在线偏好优化与分布偏移

**[阅读第 30 章正文 →](chapter-30.html)**

**核心问题**　如何直接用成对的偏好数据训练模型？当模型生成的回答与训练样本差异增大时会怎样？

**章节导读**　上一章的 RLHF-PPO 先训练奖励模型，再通过在线采样更新策略。直接偏好优化（Direct Preference Optimization，DPO）把偏好对中两份回答的对数概率写进一个监督式目标。本章推导这个目标，再用三个候选回答说明为什么损失下降时，受偏好回答的概率也可能下降。

- **30.1　从 KL 正则化目标推导 DPO**　由带 KL 约束的目标反解奖励，将策略概率比代入 Bradley-Terry 模型。
- **30.2　为什么两份回答的概率可能同时下降？**　用三个候选构造反例，观察偏好损失与受偏好回答的绝对概率为何可能同时下降。
- **30.3　离线（Off-Policy）的分布偏移**　比较在线采样与静态数据的覆盖范围，说明如何评估新策略。
- **30.4　Iterative DPO 与分阶段偏好优化**　对比 Llama 3 的六轮迭代与 Qwen2.5 的离线 DPO 和在线 GRPO。

- **交互演示**　【三候选反例】调整两份回答的概率与 β，对比纯 DPO 损失和附加 NLL 正则后的结果。
- **核心参考**：[DPO (2023)](https://arxiv.org/abs/2305.18290) · [Llama 2 (2023)](https://arxiv.org/abs/2307.09288v2)（[本地](../LLM/Llama/2023-07-18.%20Llama%202/README.md)） · [Llama 3 / 3.1 (2024)](https://arxiv.org/abs/2407.21783v3)（[本地](../LLM/Llama/2024-07-31.%20Llama%203%20and%203.1/README.md)） · [Qwen2.5 (2024)](https://arxiv.org/abs/2412.15115v2)（[本地](../LLM/Qwen/2024-12-19.%20Qwen2.5/README.md)）

**本篇产出**　用同一组问题与回答，比较 SFT、奖励模型、PPO、DPO 和在线偏好训练中的样本形式、梯度来源及常见局限。

<a id="part-07"></a>
### 第 07 篇　深度推理、RLVR 与现代蒸馏（第 31–35 章）

**[阅读第 07 篇导读 →](part-07.html)**

> 数学题可以核对答案，程序可以运行测试。利用这些反馈，能否让模型在没有逐步示范的情况下学习检查和修正解答？本篇讨论推理训练、系统效率和知识蒸馏。

<a id="ch-31"></a>
#### 31　CoT 与 Test-Time Compute

**[阅读第 31 章正文 →](chapter-31.html)**

**核心问题**　在模型权重不变的情况下，增加中间推理步骤或候选答案数量，何时能提高准确率？

**章节导读**　推理时，即使权重保持不变，模型也可以通过生成中间步骤、采样多个候选或检查已有解答来提高准确率。这些方法都需要额外计算。本章比较怎样在一条较长的推理路径与多条并行候选之间分配预算。

- **31.1　CoT 如何增加串行计算深度？**　以多步乘法为例，计算中间 Token 对串行深度和 KV Cache 的影响。
- **31.2　Self-Consistency（多数投票）与相关错误**　比较 pass@k 和 cons@k，分析系统性错误对多数投票的影响。
- **31.3　PRM vs ORM 与 Verifier 重排**　区分结果与过程奖励，比较候选重排、加权投票与逐步剪枝。
- **31.4　如何分配推理计算预算？**　结合问题难度和验证器质量，选择并行采样、串行修订或改变模型规模。

- **交互演示**　【推理预算】固定输出 Token 总量，调整难度与相关错误系数，比较采样和验证策略。
- **核心参考**：[Chain-of-Thought (2022)](https://arxiv.org/abs/2201.11903) · [Self-Consistency (2022)](https://arxiv.org/abs/2203.11171) · [Let's Verify Step by Step (2023)](https://arxiv.org/abs/2305.20050) · [Scaling Test-Time Compute (Snell et al., 2024)](https://arxiv.org/abs/2408.03314) · [OpenAI o1 (2024)](https://arxiv.org/abs/2412.16720v2)（[本地](../LLM/GPT/2024-12-21.%20OpenAI%20o1/README.md)） · [Gemini 2.5 Deep Think (2025)](https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-2-5-Deep-Think-Model-Card.pdf)（[本地](../LLM/Gemini/2025-08-01.%20Gemini%202.5%20Deep%20Think/README.md)）

<a id="ch-32"></a>
#### 32　DeepSeek-R1 的训练方法：RLVR 与 GRPO

**[阅读第 32 章正文 →](chapter-32.html)**

**核心问题**　没有人工标注的完整推理过程，如何用可验证的结果奖励训练模型检查和修正答案？

**章节导读**　OpenAI 于 2024 年 9 月发布 o1-preview，展示了推理预算与模型表现的关系。2025 年 1 月，DeepSeek-R1 和 Kimi k1.5 的技术报告进一步讨论了推理模型的训练。本章以 DeepSeek-R1 为例，分别分析如何从可验证结果获得奖励，以及如何用同一问题的多份回答估计策略更新所需的基线。

- **32.1　RLVR 的奖励来源与验证范围**　以数学等价检查和代码单元测试为例，讨论结果奖励的成本与覆盖范围。
- **32.2　GRPO 如何用组内奖励估计优势？**　计算组内相对优势、带裁剪的策略目标及 KL 项，比较 GRPO 与 PPO 的静态显存需求。
- **32.3　DeepSeek-R1-Zero 与 DeepSeek-R1 的四阶段训练**　对比 R1-Zero、冷启动微调、推理 RL、拒绝采样与通用 RL 的各阶段结果。
- **32.4　如何评估 RLVR 对推理能力的影响？**　用 pass@1 和大 k 下的 pass@k 区分单次成功率与可解题目的覆盖率。

- **交互演示**　【组内优势】切换六条回答的奖励，比较组均值、标准差和各条回答的优势，观察全对和全错两种情况。
- **核心参考**：[DeepSeekMath / GRPO (2024)](https://arxiv.org/abs/2402.03300) · [DeepSeek-R1 (2025)](https://arxiv.org/abs/2501.12948v2)（[本地](../LLM/DeepSeek/2025-01-22.%20DeepSeek-R1/README.md)） · [Kimi k1.5 (2025)](https://arxiv.org/abs/2501.12599v4)（[本地](../LLM/Kimi/2025-01-22.%20Kimi%20k1.5/README.md)） · [QwQ-32B (2025)](https://qwenlm.github.io/blog/qwq-32b/)（[本地](../LLM/Qwen/2025-03-06.%20QwQ-32B/README.md)） · [Does RLVR Truly Incentivize Reasoning? (2025)](https://arxiv.org/abs/2504.13837)

<a id="ch-33"></a>
#### 33　长链强化学习中的 DAPO、CISPO 与 GSPO

**[阅读第 33 章正文 →](chapter-33.html)**

**核心问题**　用 GRPO 训练长达 32K Token 的推理序列时，为什么可能出现回答冗长或策略熵过低的问题？

**章节导读**　将 GRPO 用于长推理序列时，回答长度、题目难度和采样策略都会影响梯度。使用 MoE 时，训练与推理引擎的数值差异还可能改变专家选择。本章逐项比较 Dr. GRPO、DAPO、CISPO 和 GSPO 对这些问题的处理。

- **33.1　Dr. GRPO 对长度偏差和难度偏差的分析**　以不同长度的错答和不同通过率的题目为例，分析归一化对梯度权重的影响。
- **33.2　DAPO 对采样、裁剪和损失的调整**　比较非对称裁剪、动态采样、逐 Token 汇总和超长奖励调整。
- **33.3　CISPO 与 GSPO：改变裁剪与重要性采样的粒度**　区分逐 Token 的代理目标、裁剪后的重要性权重与序列级几何平均比率。
- **33.4　MoE 与混合架构的训练和推理一致性**　分析精度、离散路由与概率比偏差的关系，比较路由重放和关键层精度调整。

- **交互演示**　【长度与裁剪】改变回答长度、奖励组合和裁剪阈值，对比各方法的单 Token 权重与探索范围。
- **核心参考**：[DAPO (2025)](https://arxiv.org/abs/2503.14476) · [Dr. GRPO (2025)](https://arxiv.org/abs/2503.20783) · [MiniMax-M1 / CISPO (2025)](https://arxiv.org/abs/2506.13585v1)（[本地](../LLM/MiniMax/2025-06-16.%20MiniMax-M1/README.md)） · [GSPO (2025)](https://arxiv.org/abs/2507.18071) · [Entropy Mechanism of RL (2025)](https://arxiv.org/abs/2505.22617) · [Aligning MoE Training & Inference Routers (2025)](https://arxiv.org/abs/2510.11370)

<a id="ch-34"></a>
#### 34　异步强化学习与混合推理

**[阅读第 34 章正文 →](chapter-34.html)**

**核心问题**　同一批样本的生成长度差异很大时，如何减少同步等待？推理时如何按问题难度分配计算预算？

**章节导读**　同一批推理任务中，有的回答只需几百个 Token，有的可能超过 64K。同步训练要等最慢的轨迹完成，线上服务还要控制用户等待的时间。本章分别讨论异步强化学习如何安排采样与更新，以及混合推理如何按任务分配生成预算。

- **34.1　同步 RL 的长尾阻塞问题**　比较在线采样的尾延迟与平均吞吐，计算同步屏障的等待时间。
- **34.2　异步 RL 与 Policy Lag（策略滞后）**　分析异步采样中的策略版本差、Token 对齐、队列选择和前缀复用。
- **34.3　Thinking 与 Non-Thinking 模式**　比较直接回答与长推理共用参数时的训练流程、模板和预算控制。
- **34.4　自适应推理与长度控制**　讨论按难度分配推理长度，以及长度奖励、正确性和语言一致性的关系。

- **交互演示**　【异步时间线】调节最长轨迹与策略滞后上限，对比同步和异步模式的有效利用率、样本丢弃与单卡吞吐。
- **核心参考**：[AReaL (2025)](https://arxiv.org/abs/2505.24298) · [GLM-5 (2026)](https://arxiv.org/abs/2602.15763v2)（[本地](../LLM/GLM/2026-02-17.%20GLM-5/README.md)） · [MiniMax-M2 Series (2026)](https://arxiv.org/abs/2605.26494v2)（[本地](../LLM/MiniMax/2026-05-26.%20MiniMax-M2%20Series/README.md)） · [Qwen3 (2025)](https://arxiv.org/abs/2505.09388v1)（[本地](../LLM/Qwen/2025-05-14.%20Qwen3/README.md)） · [Hunyuan-TurboS (2025)](https://arxiv.org/abs/2505.15431v3)（[本地](../LLM/Hunyuan/2025-05-21.%20Hunyuan-TurboS/README.md)） · [gpt-oss-120b/20b (2025)](https://arxiv.org/abs/2508.10925v1)（[本地](../LLM/gpt-oss/2025-08-08.%20gpt-oss-120b%20and%20gpt-oss-20b/README.md)） · [Magistral (2025)](https://arxiv.org/abs/2506.10910v1)（[本地](../LLM/Magistral/2025-06-12.%20Magistral/README.md)） · [Claude 3.7 Sonnet (2025)](https://www-cdn.anthropic.com/9ff93dfa8f445c932415d335c88852ef47f1201e.pdf)（[本地](../LLM/Claude/2025-02-24.%20Claude%203.7%20Sonnet/README.md)） · [Hunyuan-A13B (2025)](https://arxiv.org/abs/2609.27284)（[本地](../LLM/Hunyuan/2025-06-26.%20Hunyuan-A13B/README.md)）

<a id="ch-35"></a>
#### 35　知识蒸馏：从 R1 蒸馏到 On-Policy Distillation

**[阅读第 35 章正文 →](chapter-35.html)**

**核心问题**　同样是 32B 模型，为什么从 R1 蒸馏和直接进行强化学习会得到不同的结果？

**章节导读**　DeepSeek-R1 报告了一组 32B 模型的对照实验。在 AIME 2024 上，直接进行强化学习的模型得分为 47.0，使用 R1 推理轨迹蒸馏的模型为 72.6。本章分析两种训练方式的监督信号与成本，再讨论如何在学生自己生成的前缀上进行在线蒸馏（OPD），以及怎样结合多位教师的反馈。

- **35.1　离线轨迹蒸馏的效果与成本**　比较 R1 蒸馏与直接强化学习的结果，分别估算学生训练和教师采样成本。
- **35.2　离线蒸馏中的暴露偏差（Exposure Bias）**　用解方程时的符号错误说明训练与推理的前缀分布差异。
- **35.3　在学生生成的前缀上进行 On-Policy Distillation**　计算教师与学生对数概率之差，比较 Forward KL 和 Reverse KL 的更新方向。
- **35.4　多教师能力融合：MOPD 与跨阶段蒸馏**　分析专精教师、前缀条件化和跨阶段 Checkpoint 的使用方式。

- **交互演示**　【蒸馏路径】模拟推导中的符号错误，对比离线 SFT 与 OPD 的监督范围，观察不同 KL 方向下的更新。
- **核心参考**：[DeepSeek-R1 (2025)](https://arxiv.org/abs/2501.12948v2)（[本地](../LLM/DeepSeek/2025-01-22.%20DeepSeek-R1/README.md)） · [On-Policy Distillation / GKD (2023)](https://arxiv.org/abs/2306.13649) · [MiMo-V2-Flash (2026)](https://arxiv.org/abs/2601.02780v2)（[本地](../LLM/MiMo/2026-01-06.%20MiMo-V2-Flash/README.md)） · [MOPD (2026)](https://arxiv.org/abs/2606.30406) · [MiMo-V2.6 (2026)](https://arxiv.org/abs/2610.11959v1)（[本地](../LLM/MiMo/2026-10-08.%20MiMo-V2.6/README.md)） · [GLM-5 (2026)](https://arxiv.org/abs/2602.15763v2)（[本地](../LLM/GLM/2026-02-17.%20GLM-5/README.md)）

**本篇产出**　一份推理模型训练和预算对照表，结合 GRPO 和 DAPO 的权重计算、训练与推理时的算力分配，以及在线蒸馏的数据流。

<a id="part-08"></a>
### 第 08 篇　多模态、Tool Use 与 Agent（第 36–39 章）

**[阅读第 08 篇导读 →](part-08.html)**

> 如果输入是一张报错截图，目标是修复代码并通过单元测试，模型需要读懂图像、检索相关文件、调用工具，并根据执行结果继续操作。本篇按这一顺序介绍多模态模型和 Agent。

<a id="ch-36"></a>
#### 36　视觉编码与原生多模态架构

**[阅读第 36 章正文 →](chapter-36.html)**

**核心问题**　一张 1080p 图片如何转换成视觉 Token，并与文本一起输入 Transformer？

**章节导读**　一张图片进入语言模型之前，要先转换成一组向量。本章围绕两个设计选择展开。如何根据分辨率与任务需求分配视觉 Token？在训练的哪个阶段、以什么方式让视觉表示与文本表示共同参与计算？

- **36.1　LLaVA 的视觉编码器与投影层**　从 RGB 图像到视觉 Token，追踪切块、ViT 编码和投影后的张量形状。
- **36.2　动态分辨率与 Token 预算**　比较动态切图与原生分辨率方案，估算空间合并前后的 Token 数。
- **36.3　Native Multimodal（原生早期融合）**　结合 Gemini、Llama 4 和 Kimi K2.5 的实验分析融合时机与训练调度。
- **36.4　Encoder-Free 探索**　以 Gemma 4 12B 为例，对比直接投影和独立视觉编码器对部署与文字识别的影响。

- **交互演示**　【图像切分】调整图片尺寸、Patch 大小和池化倍数，查看 Token 数、上下文占比和注意力计算量。
- **核心参考**：[ViT (2020)](https://arxiv.org/abs/2010.11929) · [LLaVA (2023)](https://arxiv.org/abs/2304.08485) · [Gemini 1.0 (2023)](https://arxiv.org/abs/2312.11805v5)（[本地](../LLM/Gemini/2023-12-19.%20Gemini%201.0/README.md)） · [GPT-4 Technical Report (2023)](https://arxiv.org/abs/2303.08774)（[本地](../LLM/GPT/2023-03-15.%20GPT-4/README.md)） · [Claude 3 Model Card (2024)](https://www.anthropic.com/news/claude-3-family)（[本地](../LLM/Claude/2024-03-04.%20Claude%203/README.md)） · [Llama 4 Model Card (2025)](https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md)（[本地](../LLM/Llama/2025-04-05.%20Llama%204/page.html)） · [Kimi K2.5 (2026)](https://arxiv.org/abs/2602.02276v2)（[本地](../LLM/Kimi/2026-02-02.%20Kimi%20K2.5/README.md)） · [Gemma 4 (2026)](https://arxiv.org/abs/2607.02770v2)（[本地](../LLM/Gemma/2026-07-02.%20Gemma%204/README.md)）

<a id="ch-37"></a>
#### 37　Omni 与端侧模型的实时音视频处理

**[阅读第 37 章正文 →](chapter-37.html)**

**核心问题**　怎样在处理实时视频和语音的同时生成语音回复，并在用户插话时及时响应？

**章节导读**　静态图像需要保留空间关系，实时音视频还需要对齐时间。例如，用户一边展示画面一边提问，可能在回答中途插话。本章分析全模态模型如何对齐输入、流式生成语音和处理打断，再讨论手机与笔记本上的内存和带宽约束。

- **37.1　音频与视频的时间建模**　根据采样率与帧数计算音视频的 Token 预算，并说明如何对齐不同模态的时间索引。
- **37.2　Thinker-Talker 解耦架构（Qwen3.8-Omni）**　分析 Thinker 与 Talker 之间的数据传递、流式声学生成和多语言训练。
- **37.3　全双工（Full-Duplex）与打断机制**　区分首个文本与音频的延迟、实时率和用户打断时的历史截断。
- **37.4　端侧轻量多模态设计（Gemma 4）**　对照 Gemma 4 的主干、编码器和缓存，估算端侧运行需要的内存与带宽。

- **交互演示**　【音视频时间线】调整帧率、视觉 Token 数和缓冲大小，观察首包延迟与用户插话时的状态变化。
- **核心参考**：[GPT-4o System Card (2024)](https://arxiv.org/abs/2410.21276v1)（[本地](../LLM/GPT/2024-10-25.%20GPT-4o/README.md)） · [Qwen3.8-Omni (2026)](https://arxiv.org/abs/2609.25611v1)（[本地](../LLM/Qwen/2026-09-18.%20Qwen3.8-Omni/README.md)） · [Gemma 4 (2026)](https://arxiv.org/abs/2607.02770v2)（[本地](../LLM/Gemma/2026-07-02.%20Gemma%204/README.md)） · [Gemini 1.5 (2024)](https://arxiv.org/abs/2403.05530v5)（[本地](../LLM/Gemini/2024-03-08.%20Gemini%201.5/README.md)） · [Llama 3.2 (2024)](https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/MODEL_CARD.md)（[本地](../LLM/Llama/2024-09-25.%20Llama%203.2/README.md)） · [Gemma 3n (2025)](https://ai.google.dev/gemma/docs/gemma-3n/model_card)（[本地](../LLM/Gemma/2025-06-26.%20Gemma%203n/README.md)）

<a id="ch-38"></a>
#### 38　用 RAG 和 Tool Use 访问外部知识与工具

**[阅读第 38 章正文 →](chapter-38.html)**

**核心问题**　模型如何获取最新信息、调用计算工具并根据执行结果作答？

**章节导读**　能读懂报表的模型仍然需要访问最新数据，才能回答“这笔订单什么时候送到”。本章介绍 RAG 如何检索外部证据，Function Calling 如何在模型与宿主程序之间传递请求和结果，以及训练时如何区分模型输出和环境返回。

- **38.1　RAG 的检索流程与常见误差**　跟踪文档切块、混合检索、RRF、重排与生成，区分证据缺失和使用错误。
- **38.2　ReAct 与 Function Calling 协议**　按一次函数调用的生命周期说明模型、推理引擎与宿主各自负责的步骤。
- **38.3　工具调用的训练细节：Observation Masking**　区分由模型生成的工具请求和由环境提供的结果，说明如何构造损失掩码。
- **38.4　Interleaved Thinking（交错思考）与推理态管理**　比较轮内保留与跨轮清理推理记录对连贯性和前缀缓存复用的影响。

- **交互演示**　【订单查询】单步查看控制权、损失掩码与缓存命中率，比较保留和删除中间记录的差异。
- **核心参考**：[RAG (2020)](https://arxiv.org/abs/2005.11401) · [ReAct (2022)](https://arxiv.org/abs/2210.03629) · [ChatGLM & GLM-4 (2024)](https://arxiv.org/abs/2406.12793v2)（[本地](../LLM/GLM/2024-06-18.%20ChatGLM%20and%20GLM-4/README.md)） · [OpenAI o3 & o4-mini (2025)](https://cdn.openai.com/pdf/2221c875-02dc-4789-800b-e7758f3722c1/o3-and-o4-mini-system-card.pdf)（[本地](../LLM/GPT/2025-04-16.%20OpenAI%20o3%20and%20o4-mini/README.md)） · [DeepSeek-V3.2 / DSA (2025)](https://arxiv.org/abs/2512.02556v1)（[本地](../LLM/DeepSeek/2025-12-02.%20DeepSeek-V3.2/README.md)） · [MiniMax-M2 Series (2026)](https://arxiv.org/abs/2605.26494v2)（[本地](../LLM/MiniMax/2026-05-26.%20MiniMax-M2%20Series/README.md)）

<a id="ch-39"></a>
#### 39　Agentic RL 与多智能体协作

**[阅读第 39 章正文 →](chapter-39.html)**

**核心问题**　从调用单个工具到修复代码仓库中的一个 Bug，如何训练和评估多步决策能力？

**章节导读**　修复一个 Bug 可能需要阅读日志、定位代码、修改实现并运行测试。每一步都会改变下一步可用的信息。本章讨论如何构建可重置的任务环境，怎样区分都能通过测试的不同方案，以及何时将任务分给多个 Agent 可以缩短完成时间。

- **39.1　可重置、可执行环境与终态验证**　从状态、动作、观察和奖励出发，说明可执行、隔离与终态验证的作用。
- **39.2　大规模任务与轨迹合成**　比较工具模拟、代码仓库复用、通用环境合成和交付物评分。
- **39.3　通过测试后，如何比较解法质量？**　分析二元测试分的局限，用 GRS 与 GAR 比较多条通过轨迹的质量。
- **39.4　Multi-Agent 并行协作（Agent Swarm）**　根据关键路径估算并行收益，讨论拆分、汇总和重复上下文的额外开销。

- **交互演示**　【并行调度与故障定位】比较四个子任务的串并行耗时，再逐项替换感知、工具、环境和评分器的输出。
- **核心参考**：[OSWorld (2024)](https://arxiv.org/abs/2404.07972) · [τ-bench (2024)](https://arxiv.org/abs/2406.12045) · [SWE-smith (2025)](https://arxiv.org/abs/2504.21798) · [Kimi K2 (2025)](https://arxiv.org/abs/2507.20534v2)（[本地](../LLM/Kimi/2025-07-28.%20Kimi%20K2/README.md)） · [MiniMax-M2 Series (2026)](https://arxiv.org/abs/2605.26494v2)（[本地](../LLM/MiniMax/2026-05-26.%20MiniMax-M2%20Series/README.md)） · [MiMo-V2.6 (2026)](https://arxiv.org/abs/2610.11959v1)（[本地](../LLM/MiMo/2026-10-08.%20MiMo-V2.6/README.md)） · [Kimi K2.5 (2026)](https://arxiv.org/abs/2602.02276v2)（[本地](../LLM/Kimi/2026-02-02.%20Kimi%20K2.5/README.md)） · [Gemini 2.5 (2025)](https://arxiv.org/abs/2507.06261v6)（[本地](../LLM/Gemini/2025-07-07.%20Gemini%202.5/README.md)）

**本篇产出**　一份多模态 Agent 故障排查清单，通过逐项替换感知与转写、工具请求、环境返回和评分结果，区分不同环节的影响。

<a id="part-09"></a>
### 第 09 篇　推理加速与部署优化（第 40–42 章）

**[阅读第 09 篇导读 →](part-09.html)**

> 同一个模型处理不同请求时，响应时间和资源开销可能相差很大。本篇从请求调度、低比特量化和投机解码三个角度分析在线推理的成本。

<a id="ch-40"></a>
#### 40　推理引擎与缓存调度：PagedAttention、Prefix Caching 与 PD 分离

**[阅读第 40 章正文 →](chapter-40.html)**

**核心问题**　面对同一个模型和一组并发请求，vLLM、SGLang 等引擎如何通过调度和缓存管理提高吞吐量？

**章节导读**　同一张 GPU 处理一条短请求和一批长短不一的请求时，如何分配显存和计算时间？本章以首个 Token 的等待时间、后续生成速度和总吞吐量为指标，分析推理引擎如何管理 KV Cache、调度请求并恢复中断的任务。

- **40.1　核心指标：TTFT、TPOT 与 Throughput**　区分首个 Token 延迟、后续生成间隔与总吞吐，用 Roofline 估算批大小的影响。
- **40.2　PagedAttention 与 Continuous Batching**　跟踪逻辑块到物理块的映射，比较静态、连续批处理和分块 Prefill。
- **40.3　Prefix Caching 与 PD 分离**　分析公共前缀复用和 Prefill、Decode 分离的收益与传输成本。
- **40.4　Agent 时代的分层缓存与断点恢复**　对照 HBM、主机内存和 SSD 的缓存策略，分析局部窗口重放与请求恢复。

- **交互演示**　【调度与分页】切换六条请求的调度方式，查看等待时间、块分配与写时复制。
- **核心参考**：[vLLM / PagedAttention (2023)](https://arxiv.org/abs/2309.06180) · [SGLang / RadixAttention (2023)](https://arxiv.org/abs/2312.07104) · [Mooncake (2024)](https://arxiv.org/abs/2407.00079) · [DeepSeek-V4 (2026)](https://arxiv.org/abs/2606.19348v1)（[本地](../LLM/DeepSeek/2026-04-26.%20DeepSeek-V4/README.md)） · [DeepSeek-V4.1-Flash (2026)](https://arxiv.org/abs/2609.19969v1)（[本地](../LLM/DeepSeek/2026-09-17.%20DeepSeek-V4.1-Flash/README.md)）

<a id="ch-41"></a>
#### 41　推理量化中的 INT8、INT4、FP4 与 QAT

**[阅读第 41 章正文 →](chapter-41.html)**

**核心问题**　把权重从 16 位量化到 4 位时，能节省多少显存？哪些因素决定精度损失？

**章节导读**　小批量 Decode 的速度经常受显存带宽限制。若将 BF16 权重改为 INT4 或 FP4，每个权重的存储量就从 2 字节降至 0.5 字节。实际显存和速度还取决于缩放因子、保留高精度的模块及反量化开销。本章用具体数值比较这些成本和量化误差。

- **41.1　量化基础、PTQ 与 QAT**　用四个数计算对称与非对称 INT4 的重构误差，比较训练后量化与量化感知训练。
- **41.2　离群通道与权重量化：LLM.int8()、GPTQ 与 AWQ**　对比混合精度拆分、二阶误差补偿和激活感知缩放。
- **41.3　KV Cache 量化**　根据离群值分布选择 Key 和 Value 的量化维度，说明量化与 RoPE 的先后关系。
- **41.4　MXFP4 与 INT4 量化感知训练**　结合 gpt-oss、Kimi K2 Thinking 和 Gemma 4 比较低比特格式与训练策略。

- **交互演示**　【量化误差】调整位宽、对称性、分组和离群值，比较重构误差、信噪比和权重显存。
- **核心参考**：[LLM.int8() (2022)](https://arxiv.org/abs/2208.07339) · [GPTQ (2022)](https://arxiv.org/abs/2210.17323) · [AWQ (2023)](https://arxiv.org/abs/2306.00978) · [KVQuant (2024)](https://arxiv.org/abs/2401.18079) · [gpt-oss-120b/20b (2025)](https://arxiv.org/abs/2508.10925v1)（[本地](../LLM/gpt-oss/2025-08-08.%20gpt-oss-120b%20and%20gpt-oss-20b/README.md)） · [Kimi K2 Thinking (2025)](https://www.kimi.com/en/blog/kimi-k2-thinking)（[本地](../LLM/Kimi/2025-11-06.%20Kimi%20K2%20Thinking/page.html)） · [Gemma 4 (2026)](https://arxiv.org/abs/2607.02770v2)（[本地](../LLM/Gemma/2026-07-02.%20Gemma%204/README.md)）

<a id="ch-42"></a>
#### 42　Speculative Decoding 与多 Token 预测（MTP）

**[阅读第 42 章正文 →](chapter-42.html)**

**核心问题**　如何并行验证多个候选 Token，同时保持目标模型的采样分布？

**章节导读**　批处理和量化可以提高吞吐、减少权重读取，但单条请求仍需逐步生成。投机解码（Speculative Decoding）先用计算成本较低的模型提出多个候选 Token，再由目标模型并行验证。本章推导接受与重采样规则，分析什么时候能减少总耗时。

- **42.1　生成草稿与并行验证如何保持目标分布？**　推导单步接受概率与拒绝后的修正分布，说明 KV Cache 的回滚时机。
- **42.2　怎样选择草稿模型？**　比较独立草稿模型、Medusa 与 EAGLE-3 在训练成本和候选依赖上的差异。
- **42.3　DeepSeek-V3 的串联 MTP 与 Gemma 4 Drafter**　分析 DeepSeek-V3、MiMo-V2-Flash 与 Gemma 4 的草稿模块和缓存复用。
- **42.4　加速边界：接受率与 Batch Size**　从接受率、草稿长度、相对耗时与批大小推导加速边界，结合 SLA 估算部署成本。

- **交互演示**　【投机解码】修改草稿和目标分布，比较实际抽样频率与目标概率，再计算不同长度的期望加速比。
- **核心参考**：[Speculative Decoding (2022)](https://arxiv.org/abs/2211.17192) · [Better & Faster LLMs via MTP (2024)](https://arxiv.org/abs/2404.19737) · [DeepSeek-V3 (2024)](https://arxiv.org/abs/2412.19437v2)（[本地](../LLM/DeepSeek/2024-12-27.%20DeepSeek-V3/README.md)） · [EAGLE-3 (2025)](https://arxiv.org/abs/2503.01840) · [Gemma 4 (2026)](https://arxiv.org/abs/2607.02770v2)（[本地](../LLM/Gemma/2026-07-02.%20Gemma%204/README.md)）

**本篇产出**　一份在线服务 SLA 核算表，根据模型配置、上下文和并发目标估算显存、TTFT 和 TPOT，比较量化与批处理方案。

<a id="part-10"></a>
### 第 10 篇　2026 前沿架构与科学评测（第 43–46 章）

**[阅读第 10 篇导读 →](part-10.html)**

> 前九篇讨论了模型从预训练到部署的主要环节。本篇再考察两个问题。深层网络怎样利用较早的特征？反复出现的固定模式是否都需要通过矩阵计算来表示？

<a id="ch-43"></a>
#### 43　层间信息传递：mHC、AttnRes 与 Gated Residual

**[阅读第 43 章正文 →](chapter-43.html)**

**核心问题**　在标准残差连接 x + f(x) 的基础上，如何调整不同深度之间的信息传递？

**章节导读**　第 04 章的标准残差连接把每层的增量加到同一条残差流中。网络加深后，后续层怎样有选择地利用早期特征？引入多条残差流后，怎样控制混合矩阵的尺度和显存读写量？本章比较 DeepSeek 的 mHC、Kimi 的 AttnRes 和 Qwen 的 Gated Residual。

- **43.1　标准残差的瓶颈**　展开残差连接，分析固定累加如何影响浅层特征的保留。
- **43.2　mHC 的双随机矩阵约束**　从非扩张性、乘法封闭性和均值守恒理解双随机约束，并观察 Sinkhorn-Knopp 的收敛。
- **43.3　AttnRes 沿深度选择历史层输出**　比较逐层和按块检索历史表示的计算、显存与通信成本。
- **43.4　Gated Residual 与残差分支的访存开销**　对照 Qwen 的门控消融与 DeepSeek 的 Single-Pass mHC，计算多路残差的访存开销。

- **交互演示**　【双随机矩阵】逐步交替归一化行列，观察误差与多层连乘后的尺度变化。
- **核心参考**：[mHC (2025)](https://arxiv.org/abs/2512.24880) · [Attention Residuals / AttnRes (2026)](https://arxiv.org/abs/2603.15031) · [Gated Attention (2025)](https://arxiv.org/abs/2505.06708) · [DeepSeek-V4 (2026)](https://arxiv.org/abs/2606.19348v1)（[本地](../LLM/DeepSeek/2026-04-26.%20DeepSeek-V4/README.md)） · [Kimi K3 (2026)](https://arxiv.org/abs/2607.24653v2)（[本地](../LLM/Kimi/2026-07-27.%20Kimi%20K3/README.md)） · [Qwen3.8-Flash-Next (2026)](https://arxiv.org/abs/2608.30320v1)（[本地](../LLM/Qwen/2026-08-26.%20Qwen3.8-Flash-Next/README.md)）

<a id="ch-44"></a>
#### 44　Engram 与 Conditional Memory 的条件检索

**[阅读第 44 章正文 →](chapter-44.html)**

**核心问题**　对于人名和固定短语这类重复出现的模式，能否通过查表减少重复计算？

**章节导读**　专有名词、固定短语和 API 名称常以相同的局部模式出现。除了增加 Dense 层或 MoE 专家，还可以为这些模式训练一张查询表。本章以 Engram 和 Qwen3.8-Flash-Next 为例，分析表项如何选择、上下文怎样参与消歧，以及什么时候可以用前几层的计算覆盖主机内存预取。

- **44.1　MoE 的计算稀疏与查表的记忆稀疏**　从寻址依赖和参数驻留位置比较稀疏专家与条件查表。
- **44.2　Engram 与 N-gram Embedding 的机制**　以多头哈希和语境门控处理 N-gram 组合数与歧义，估算 Engram 的参数量。
- **44.3　主机内存预取与 GPU 计算重叠**　分别计算 Decode 与 Prefill 的传输时间，判断主机内存预取何时会增加等待。
- **44.4　参数预算如何分配给条件记忆与专家？**　区分固定总参数和固定主干的两类消融，比较查表扩容对不同任务的影响。

- **交互演示**　【查表与预取】切换语境查看行号和门控，再调整带宽、精度与注入层，观察预取能否被计算覆盖。
- **核心参考**：[Engram (2026)](https://arxiv.org/abs/2601.07372) · [Qwen3.8-Flash-Next (2026)](https://arxiv.org/abs/2608.30320v1)（[本地](../LLM/Qwen/2026-08-26.%20Qwen3.8-Flash-Next/README.md)） · [Scaling Embeddings vs Experts (2026)](https://arxiv.org/abs/2601.21204) · [DeepSeek-V4.1-Flash (2026)](https://arxiv.org/abs/2609.19969v1)（[本地](../LLM/DeepSeek/2026-09-17.%20DeepSeek-V4.1-Flash/README.md)）

<a id="ch-45"></a>
#### 45　2026 年模型架构对比：Kimi K3、Qwen3.8-Flash-Next 与 DeepSeek-V4.1

**[阅读第 45 章正文 →](chapter-45.html)**

**核心问题**　这三种模型如何组合 Attention、MoE 和缓存机制？哪些设计相近，哪些取舍不同？

**章节导读**　总参数量相近的模型，在长文检索、单步生成和多轮 Agent 任务中的成本可能相差很大。本章按四个维度比较三份 2026 年的技术报告，分别考察序列中的信息交换、层间残差连接、FFN 与模型容量，以及 Prefill、Decode 和 KV Cache 的开销。

- **45.1　Kimi K3 的序列、深度与宽度设计**　比较 KDA 与 Gated MLA 的层间组合、Block AttnRes、低维专家和按头优化器。
- **45.2　Qwen3.8-Flash-Next 的混合注意力与离卡记忆**　分析 GDN、QSA、门控残差与离卡 N-gram 表的搭配，区分模型效果与算子加速。
- **45.3　DeepSeek-V4.1-Flash 面向长输入的 CED 架构**　按长输入、短输出的工作负载，估算 CED、CSA2、FP4 KV 和有界重放的影响。
- **45.4　架构对比与扩展案例（MiMo-V2.6、Hy4）**　用相同的序列、深度、容量与缓存指标比较三种模型，再考察 MiMo-V2.6 与 Hy4。

- **交互演示**　【架构对比】切换模型和分析维度，查看相应的计算路径、参数量和章节链接。
- **核心参考**：[Kimi K3 (2026)](https://arxiv.org/abs/2607.24653v2)（[本地](../LLM/Kimi/2026-07-27.%20Kimi%20K3/README.md)） · [Qwen3.8-Flash-Next (2026)](https://arxiv.org/abs/2608.30320v1)（[本地](../LLM/Qwen/2026-08-26.%20Qwen3.8-Flash-Next/README.md)） · [DeepSeek-V4 (2026)](https://arxiv.org/abs/2606.19348v1)（[本地](../LLM/DeepSeek/2026-04-26.%20DeepSeek-V4/README.md)） · [DeepSeek-V4.1-Flash (2026)](https://arxiv.org/abs/2609.19969v1)（[本地](../LLM/DeepSeek/2026-09-17.%20DeepSeek-V4.1-Flash/README.md)） · [MiMo-V2.6 (2026)](https://arxiv.org/abs/2610.11959v1)（[本地](../LLM/MiMo/2026-10-08.%20MiMo-V2.6/README.md)） · [Hunyuan Hy4 (2026)](https://github.com/Tencent-Hunyuan/Hy4)（[本地](../LLM/Hunyuan/2026-11-04.%20Hy4/page.html)）

<a id="ch-46"></a>
#### 46　模型评测与技术报告分析

**[阅读第 46 章正文 →](chapter-46.html)**

**核心问题**　如何区分架构变化、训练数据和评测条件对基准分数的影响？

**章节导读**　第 45 章比较了不同模型的架构。要判断某个设计是否有效，还需核对它在什么条件下接受评测。本章以代码生成、偏好评估和技术报告为例，说明如何比较采样预算、工具权限与测试集，并区分原文事实、可复算的推论和未披露的信息。

- **46.1　采样指标、评审偏差与数据污染**　计算 pass@k 的无偏估计，识别模型评审、众包排名与测试数据污染带来的偏差。
- **46.2　比较分数前应核对哪些条件？**　检查推理预算、样本子集、工具与重试设置，判断分数是否可以直接比较。
- **46.3　技术报告、系统卡与发布博客的证据范围**　区分报告、系统卡和发布说明的用途，按事实、推论和未披露信息记录证据。
- **46.4　评审新模型时的五个问题**　根据问题、改动、消融、代价和证据缺口完成一份架构评审。

- **交互演示**　【评测条件对比】逐项切换预算、工具、采样方式和数据范围，观察假设条件下的分差如何变化。
- **核心参考**：[HumanEval / pass@k (2021)](https://arxiv.org/abs/2107.03374) · [MT-Bench & Chatbot Arena (2023)](https://arxiv.org/abs/2306.05685) · [LiveCodeBench (2024)](https://arxiv.org/abs/2403.07974) · [Muse Spark Open (2026)](https://research.meta.ai/static/muse-spark-open-evaluation-methodology)（[本地](../LLM/Muse/2026-10-15.%20Muse%20Spark%20Open/paper.pdf)） · [Claude Opus 5.5 System Card (2026)](https://www.anthropic.com/claude-opus-5-5-system-card)（[本地](../LLM/Claude/2026-09-22.%20Claude%20Opus%205.5/paper.pdf)） · [GPT-6.2 System Card (2026)](https://deploymentsafety.openai.com/gpt-6-2-astra-sol/gpt-6-2-astra-sol.pdf)（[本地](../LLM/GPT/2026-11-17.%20GPT-6.2/paper.pdf)） · [Gemini 4 Neon Model Card (2026)](https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-4-Neon-Model-Card.pdf)（[本地](../LLM/Gemini/2026-11-18.%20Gemini%204%20Neon/paper.pdf)） · [Qwen4-Max (2026)](https://qwen.ai/blog?id=qwen4-max)（[本地](../LLM/Qwen/2026-11-16.%20Qwen4-Max/README.md)） · [GLM-5.4 (2026)](https://docs.z.ai/guides/llm/glm-5.4)（[本地](../LLM/GLM/2026-11-23.%20GLM-5.4/README.md)） · [Mistral Large 4 (2026)](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/main/assets/technical_report.pdf)（[本地](../LLM/Mistral/2026-10-06.%20Mistral%20Large%204/paper.pdf)） · [GPT-5 System Card (2025)](https://arxiv.org/abs/2601.03267)（[本地](../LLM/GPT/2025-08-07.%20GPT-5/README.md)） · [Muse Ember (2026)](https://research.meta.ai/static/muse-ember-evaluation-report)（[本地](../LLM/Muse/2026-11-09.%20Muse%20Ember/README.md)）

**本篇产出**　一份架构评审表，用于对照两种模型的前向计算、资源开销与评测条件，并设计一次控制变量的消融实验。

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

- **模型架构演进**　从 Transformer、RoPE 和 MLA 进入 MoE、线性与稀疏注意力，再比较 2026 年的层间连接与记忆模块。<br>
  [01](#ch-01) → [03](#ch-03) → [04](#ch-04) → [07](#ch-07) → [08](#ch-08) → [09](#ch-09) → [10](#ch-10) → [11](#ch-11) → [17](#ch-17) → [22](#ch-22) → [23](#ch-23) → [24](#ch-24) → [25](#ch-25) → [26](#ch-26) → [43](#ch-43) → [44](#ch-44) → [45](#ch-45)
- **后训练与强化学习**　适合已了解 Transformer 的读者，依次讨论 SFT、LoRA、PPO、DPO、GRPO、异步训练和在线蒸馏。<br>
  [27](#ch-27) → [28](#ch-28) → [29](#ch-29) → [30](#ch-30) → [31](#ch-31) → [32](#ch-32) → [33](#ch-33) → [34](#ch-34) → [35](#ch-35) → [39](#ch-39)
- **推理优化与部署**　围绕显存带宽、KV Cache、并行调度、推理引擎、量化与投机解码，分析服务成本。<br>
  [06](#ch-06) → [10](#ch-10) → [11](#ch-11) → [19](#ch-19) → [20](#ch-20) → [21](#ch-21) → [26](#ch-26) → [40](#ch-40) → [41](#ch-41) → [42](#ch-42) → [44](#ch-44)
- **2025–2026 年的新设计**　适合已熟悉 LLaMA、GPT-4 与 DPO 的读者，重点比较最近两年的架构、训练和评测方法。<br>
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

- **参考资料。** 截至 2026-11-29，本仓库的 [LLM/README.md](../LLM/README.md) 涵盖 16 个系列的 214 条模型资料，包括 55 份 LaTeX 源码、70 份 PDF 和 89 份官方 HTML 快照。本大纲直接引用其中的 **78 条本地条目**（包括 **55 份 LaTeX 源码**和 23 份 PDF 或 HTML 资料），并引用相关方法的 arXiv 论文。另有两份中文译本 [deepseek-v2-zh.pdf](../output/pdf/deepseek-v2-zh.pdf)、[gpt-oss-120b-20b-model-card-zh.pdf](../output/pdf/gpt-oss-120b-20b-model-card-zh.pdf)。这两个链接仅在本地 `output/pdf/` 目录中有对应文件时可用。[references.bib](references.bib) 收录 254 条 BibTeX 题录。
- **阅读与离线使用。** 全书包含 [全书导读](preface.html)、**10 篇分篇导读**（`part-01.html`–`part-10.html`）和 **46 章正文**（`chapter-01.html`–`chapter-46.html`）。正文与交互组件无需外部 CDN，论文原文链接可能需要联网。