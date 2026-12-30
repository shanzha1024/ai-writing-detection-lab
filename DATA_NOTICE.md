# 数据来源、许可与再分发说明

实验数据来自 Hello-SimpleAI 的 HC3-Chinese，固定版本与下载内容标识见 data/source_manifest.json。human_answers 标为0，chatgpt_answers 标为1；本项目不独立认证原始作者身份。选取完整回答，不以另一模型的判断充当来源真值。

HC3 官方仓库的 Dataset Copyright 声明：上游存在更严格许可时从其规定，否则遵循 CC-BY-SA。其表格将中文 finance 的上游 FinanceZhidao 列为 CC BY 4.0，将 open_qa 的 WebTextQA/BaikeQA 来源列为 MIT。此处为来源仓库的许可说明摘要，不代表对全部底层材料权利的独立确认。

本项目避免公开再分发原文：.cache/raw、data/samples.jsonl、data/variants.jsonl 均被忽略，发布包仅含样本行号、回答索引、匿名问题标识、内容摘要、检测结果和复现脚本。重现者应访问原始来源、保留归属并遵循适用的上游许可，不得将数据或代码许可当作消除来源标记或处理私人材料的授权。

出处：How Close is ChatGPT to Human Experts? Comparison Corpus, Evaluation, and Detection，Guo等，2023；HC3项目仓库与数据集地址见 references.bib 和 data/source_manifest.json。

代码采用MIT许可；第三方数据、字体和下载的依赖包不因此重新许可。原站说明的只读快照只存放于本地缓存，不随本项目再发布。
