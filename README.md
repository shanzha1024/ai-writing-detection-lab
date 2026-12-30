# 文本AI检测与透明编辑实验室

面向课程作业的可复现实验仓库：开源检测器调研、中文来源检测基线、固定编辑对照、逐样本数据、图表、写作辅助工具和教师端综合研判方案。

**先读[研究报告](reports/研究报告.md)或下载后打开[图文HTML报告](reports/研究报告.html)。** 实测方法是字符TF-IDF逻辑回归、文体特征逻辑回归及长度诊断基线；DetectGPT、Fast-DetectGPT、Binoculars与HC3预训练分类器仅作原理调研，不冒充已复现。水印实验未执行，详见 reports/水印实验状态.json。

## 已有结果

- 849个独立问题、1698篇HC3中文文本；测试集342篇，训练/验证/测试按问题分组且精确去重。
- 人类和AI两类原文均施加相同的四类固定编辑，对比原文；双向跨领域测试和长度分箱匹配分析。
- 7182条预测、27组汇总、6幅PNG/SVG图表；阈值仅由原始验证集确定。
- 本地规则写作工具，保留原文和改动记录，不按检测分数自动优化。
- 教师端文本、创作过程和经同意的口头/演示证据综合研判设计，不能由检测结果直接认定作弊。

## 安装与复现

推荐Python 3.12，在本目录执行。requirements-lock.txt记录本次实测版本；requirements.txt为较宽依赖范围。无需GPU或API密钥。

~~~powershell
py -3 -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements-lock.txt
./.venv/Scripts/python.exe scripts/fetch_data.py
# 原站无法连接时可用相同固定版本的公开镜像，脚本仍校验文件标识：
# ./.venv/Scripts/python.exe scripts/fetch_data.py --endpoint https://hf-mirror.com
./.venv/Scripts/python.exe scripts/run_experiments.py
./.venv/Scripts/python.exe scripts/plot_results.py
./.venv/Scripts/python.exe scripts/build_report.py
./.venv/Scripts/python.exe scripts/validate_artifacts.py
./.venv/Scripts/python.exe -m unittest discover -s tests -v
~~~

Linux/macOS改用python3建立虚拟环境，解释器路径为.venv/bin/python。缺少中文字体时可安装Noto Sans CJK后绘图。

## 本地写作辅助工具

~~~powershell
./.venv/Scripts/python.exe -m writinglab.app --port 8765
~~~

在浏览器访问本机127.0.0.1的8765端口。选择来源声明与固定规则，查看原文/结果和改动日志，可导出JSON记录。工具不保存输入、不请求外部模型服务；日志中的自报来源不是作者身份认证。数字和引用片段检查不通过即回退原文，但仍须人工审核语义。

## 目录

| 目录/文件 | 内容 |
| --- | --- |
| config.json | 固定种子、样本筛选、划分、编辑与评估条件 |
| scripts/ | 数据获取、实验、绘图、报告、结果复核和打包脚本 |
| writinglab/ | 检测基线、指标、固定编辑规则和本地网页服务 |
| data/ | 版本与许可来源、样本定位及内容摘要；不发布原始全文 |
| results/ | 逐样本预测、阈值、汇总、质量代理与运行环境 |
| figures/ | 六类结果/流程图，PNG与SVG |
| reports/ | 研究报告、风险伦理分析、教师模板、水印未执行声明 |
| web/ | 不依赖外部资源的本地界面 |
| tests/ | 指标、编辑保护和HTTP接口测试 |
| references.bib | 原始论文与开源项目文献 |
| DATA_NOTICE.md | 数据来源与许可边界 |

## 方法和数据解释

标签继承HC3字段，不独立认证作者。分数是未校准的分类决策值，不是AI创作概率，更不是作弊概率。ASR只在原文已检出的AI样本中计算；同时报告人类误报和区间。高AUROC不保证阈值跨领域有效，本项目保留所有对照条件，不只选择“成功规避”样本。

原始语料、下载缓存、训练模型及私人输入不进入Git或发布包；获取数据仍需遵守HC3与更严格上游许可。自动保护字段不等于语义等价；未进行人工语义审查或真人多模态试验。

## 使用边界

仅限合法授权的研究与透明写作辅助。禁止作弊、伪造来源或创作记录、消除版权溯源标记。不提供带密钥水印的规避、移除、密钥推断、伪造或其可规避性实验。未执行的水印识别值为null，不用普通文本分类结果替代。

代码与报告由AI辅助完成；使用者应理解复核并按课程要求披露协助。代码为MIT许可，第三方数据和依赖保留各自许可。

## 开源托管

目标仓库：[shanzha1024/ai-writing-detection-lab](https://github.com/shanzha1024/ai-writing-detection-lab)。发布状态见 PUBLICATION_STATUS.json，仅在实际推送并核验后标记已发布。results/run_manifest.json 保留实验运行当时的历史状态，不随发布改写。公开日志已隐去本机用户目录，原始数据与数值结果未改动。
