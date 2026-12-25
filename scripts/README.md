# 获取与校验工具

从仓库根目录执行，运行环境为 Python 3.12 和 curl；核心下载程序只使用 Python 标准库。

- python3 scripts/llm_library.py download：按 LLM/catalog.json 下载。文件完整且定义未变化时跳过；失败项自动重试。支持 --key、--family、--kind paper/page。
- python3 scripts/llm_library.py verify：校验 SHA-256、内容、目录、截止日期、重复论文及清单覆盖；缺失或失败时返回非零状态。
- python3 scripts/llm_library.py index：重建中文系列索引、时间线和待补清单。
- python3 scripts/llm_library.py refresh：应用人工审核后的日期、名称和模型映射，不重新联网。下载地址改变的条目仍需 download。
- python3 -m unittest discover -s tests -v：运行测试。

维护清单时，在 `llm_library.py` 中设置 `CUTOFF`。`build_catalog.py` 定义初始条目，`LLM/catalog.extra.json` 保存补充，`LLM/catalog.patches.json` 保存纠正。修改后运行 `build_catalog.py`，再运行 `download` 或 `refresh`，最后运行 `index` 和 `verify`。

清单使用 UTF-8 和 `/` 分隔的相对路径。Windows 上若 Git 将文本换行转为 CRLF，校验程序在内存中还原 LF，并核对原始字节数和 SHA-256。磁盘上的文件保持原样。

检索程序 discover_llm.py 和 expand_discovery.py 保存官方候选和发布目录。输出只是候选，不自动决定收录；不能仅凭标题把第三方材料认定为模型作者报告。

metadata.json 记录日期依据、修订号、获取记录和逐文件哈希。HTML 可能是官方介绍、系统卡或官方技术文档替代页，具体在条目 README 中说明。无源码的报告按约定保留 PDF。

自动 PDF 识别只匹配明确阅读按钮，其他链接人工核对后加入清单，避免误取引用论文。下载按域名限速并有重试上限。源码包只安全解压，不执行其中脚本或编译 TeX。
