# ArxivLearning

[进入 LLM 系统资料库](LLM/README.md) · [按时间阅读](LLM/TIMELINE.md) · [待补清单](LLM/MISSING.md)

范围和统计口径见 [筛选说明](LLM/_sources/selection.md)。下载及校验命令见资料库首页。

## Git 上传范围

保留解压后的 LaTeX 源码、图表、参考文献、官方 PDF/HTML、来源记录、清单和索引。原始资料包里的图片、PDF 图表、字体、样式及参考文献文件均属于资料，不按扩展名全局忽略。

不上传重复的原始源码压缩包、检索时下载的网站 JavaScript、Python 缓存、虚拟环境、本地凭据和临时文件；这些文件仍保留在本地。当前可减少约 185 MiB 未压缩文件体积，其中源码压缩包约 182 MiB。

LLM/_sources 下的 HTML、PDF、XML 和 JSON 暂保留：其中包含下载清单直接引用的缓存、论文元数据和筛选证据，不能将整个目录忽略。

新克隆的仓库已有可阅读的源码和报告，但不包含原始源码压缩包。完整校验包含这些包的哈希，需先补回压缩包：

```bash
python3 scripts/llm_library.py download
python3 scripts/llm_library.py verify
```
