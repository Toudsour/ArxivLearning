# MiniMax-M4

MiniMax-M4: Scaling Model Intelligence Under Compute Constraints

- 系列：MiniMax
- 日期：2026-12-03（MiniMax 官方发布记录与技术报告首次提交日期）
- 状态：LaTeX 源码
- 修订版：2612.11484v1
- 抓取时间：2026-12-25T04:44:31.173129+00:00
- 覆盖模型：MiniMax-M4

已获取官方 LaTeX 源码及完整包内资源；不额外下载论文 PDF。

日期说明：MiniMax 于 2026-12-03 在[官方仓库](https://github.com/MiniMax-AI/MiniMax-M4/commit/834ee3a9b3e95d3412c7429e762e7474cf3809ee)提交了技术报告。发布博客标注 12 月 4 日，arXiv v1 提交于 12 月 7 日。

报告范围：从 [LaTeX 主文件](source/main.tex) 开始阅读。[MSA2](source/sections/architecture.tex) 介绍如何筛选 KV 块，[MFlashKV](source/sections/infrastructure.tex) 解释如何在 SSD 和 HBM 之间调度 KV cache，[MOPD](source/sections/posttraining.tex) 说明如何把多个教师模型的能力蒸馏到同一个模型。

## 来源

- https://platform.minimax.io/docs/release-notes/models
- https://www.minimax.io/blog/m4
- https://arxiv.org/abs/2612.11484


文件完整性与原始 URL 见 `metadata.json`。资料版权与许可归原作者；本目录不另行授权原始资料。
