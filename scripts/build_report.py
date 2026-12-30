from __future__ import annotations
import csv
import hashlib
import html
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / ".vendor").exists():
    sys.path.insert(0, str(ROOT / ".vendor"))
import markdown

NAMES = {"char_tfidf_lr": "字符TF-IDF＋逻辑回归", "style_lr": "文体特征＋逻辑回归", "length_only": "仅长度诊断基线"}
VARIANTS = {"original": "原文", "punctuation": "标点规范", "stock_prefaces": "删减句首套语", "paragraphs": "按句分段", "combined": "组合规则"}
REGIMES = {"in_domain": "同领域混合", "open_qa_to_finance": "开放问答→金融", "finance_to_open_qa": "金融→开放问答"}


def pct(value):
    return "未定义" if value is None else f"{value*100:.2f}%"


def interval(values):
    return "未定义" if values[0] is None else f"[{values[0]*100:.2f}%, {values[1]*100:.2f}%]"


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"] +
        ["| " + " | ".join(str(x) for x in row) + " |" for row in rows])


def main():
    load = lambda p: json.loads((ROOT / p).read_text(encoding="utf-8"))
    metrics = load("results/metrics.json")
    run = load("results/run_manifest.json")
    publication = load("PUBLICATION_STATUS.json")
    publication_label = "已推送并完成远程核验" if publication.get("remote_published") else "已指定远程目标，尚未完成推送核验"
    publication_description = publication_label + "：" + str(publication.get("remote_url") or "未指定")
    config = load("config.json")
    summary = load("data/sample_summary.json")
    sensitivity = load("results/length_sensitivity.json")
    assert hashlib.sha256((ROOT / "config.json").read_bytes()).hexdigest() == run["config_sha256"], "Config changed since run"
    quality = list(csv.DictReader((ROOT / "results/edit_quality.csv").open(encoding="utf-8-sig")))
    primary = [r for r in metrics if r["regime"] == "in_domain"]
    baseline = [r for r in primary if r["variant"] == "original"]
    original_table = table(["检测器", "AUROC及组Bootstrap 95%区间", "TPR", "FPR及95%区间", "TP/FP/FN/TN"], [
        [NAMES[r["detector"]], f"{r['auroc']:.4f} [{r['auroc_ci'][0]:.4f}, {r['auroc_ci'][1]:.4f}]",
         pct(r["tpr"]), f"{pct(r['fpr'])} {interval(r['fpr_ci'])}", f"{r['tp']}/{r['fp']}/{r['fn']}/{r['tn']}"] for r in baseline])
    edits_table = table(["检测器", "编辑条件", "TPR", "FPR", "ASR（成功数/原检出AI数）", "ΔTPR及配对95%区间"], [
        [NAMES[r["detector"]], VARIANTS[r["variant"]], pct(r["tpr"]), pct(r["fpr"]),
         f"{pct(r['asr'])} ({r['asr_success']}/{r['asr_denominator']})",
         f"{r['delta_tpr']*100:+.2f}个百分点 {interval(r['delta_tpr_ci'])}"]
        for r in primary if r["variant"] != "original"])
    domain_table = table(["训练→测试领域", "检测器", "AUROC", "TPR", "FPR", "人类误报计数"], [
        [REGIMES[r["regime"]], NAMES[r["detector"]], f"{r['auroc']:.4f}", pct(r["tpr"]), pct(r["fpr"]), f"{r['fp']}/{r['human_n']}"]
        for r in metrics if r["regime"] != "in_domain" and r["variant"] == "original"])
    quality_table = table(["编辑条件", "实际发生变化", "触发保护回退", "最终文本保护检查", "人工语义审查"], [
        [VARIANTS[v], f"{sum(r['changed']=='True' for r in quality if r['variant']==v)}/{sum(r['variant']==v for r in quality)}",
         sum(r["blocked_and_reverted"]=="True" for r in quality if r["variant"]==v),
         "不通过即回退原文", "未执行"] for v in config["variants"] if v != "original"])
    length_table = table(["检测器", "原始AUROC", "长度/领域分箱匹配AUROC", "匹配后样本量"], [
        [NAMES[r["detector"]], f"{next(b['auroc'] for b in baseline if b['detector']==r['detector']):.4f}", f"{r['auroc']:.4f}", r["n"]] for r in sensitivity])
    cross_chars = [r for r in metrics if r["detector"] == "char_tfidf_lr" and r["regime"] != "in_domain" and r["variant"] == "original"]
    char_original = next(r for r in baseline if r["detector"]=="char_tfidf_lr")
    text = f"""# 面向AI写作场景的文本检测与透明编辑：受控对照实验报告

实验运行时间：{run['run_at']}。数据、环境和配置版本以 results/run_manifest.json 为准。

## 摘要

本研究调研开源文本AI检测方法，并在HC3中文问答语料上完成可复现的轻量检测与固定编辑对照实验。共选取{summary['groups']}个独立问题、{summary['samples']}篇文本；训练、验证、测试分别为{summary['split_counts']['train']}、{summary['split_counts']['validation']}、{summary['split_counts']['test']}篇。测试集每类{summary['split_counts']['test']//2}篇。两种实际训练的检测器为字符TF-IDF逻辑回归与文体特征逻辑回归，另设长度诊断基线。生成{run['prediction_rows']}条逐样本检测记录和{run['metric_rows']}组汇总。

字符检测器在原始同领域测试集的AUROC为{char_original['auroc']:.4f}，但沿用训练领域验证阈值迁移时，人类误报率分别达到{pct(cross_chars[0]['fpr'])}与{pct(cross_chars[1]['fpr'])}。这表明本样本中的排序能力不能保证阈值跨领域有效。本研究没有把检测分数转换为作弊结论，也未将轻量基线结果冒充DetectGPT等预训练检测器的复现结果。

明确未完成项：未运行大型预训练检测器；未进行人工语义审核、真人多模态试验或水印效应实验。本报告如实区分已执行结果、文献调研和流程设计。开源托管状态：{publication_description}。

## 1. 研究问题与范围

RQ1：有明确来源标签的中文文本，在不同特征检测器下表现如何？RQ2：同一段文本经过预先固定的正常编辑后，TPR、FPR与原检出样本的翻转情况如何变化？RQ3：领域迁移和篇幅差异是否影响结果？RQ4：教师如何把文本、过程和多模态说明作为人工核验材料，而不是把分数当作作弊证据？

固定规则只处理标点空格、句首套语和段落。所有变体同时作用于人类与AI文本；不向检测器反复查询来优化改写。水印不纳入改写实验，详见第8节。

## 2. 开源检测器原理调研

| 方法 | 原理与输入条件 | 主要边界 | 本次状态 |
| --- | --- | --- | --- |
| HC3 RoBERTa分类器 [R1] | 用来源标注语料训练监督分类器；中文模型基于中文RoBERTa | 学到的特征可能依赖生成器、领域、采样时期与篇幅；已用于训练的数据不能充当独立外部测试 | 仅调研，未下载权重或实测 |
| DetectGPT [R2] | 比较原文与邻近扰动文本的模型对数似然，利用局部概率曲率信号 | 依赖评分模型与扰动过程；代价、语言和模型匹配影响适用性 | 仅调研，未运行 |
| Fast-DetectGPT [R3] | 利用条件概率曲率构造高效检测统计量，减少扰动重打分开销 | 评分/参考模型仍影响结果；论文数据与本项目不可直接比较 | 仅调研，未运行 |
| Binoculars [R4] | 结合两个语言模型的困惑度与交叉困惑度信号构造分数 | 官方说明其英文能力较强；固定阈值依赖配置，不能直接移植到任意中文场景 | 仅调研，未运行 |
| 本项目字符基线 | 训练集拟合2至4字字符n-gram TF-IDF＋逻辑回归 | 容易识别语料特有措辞或领域特征，不能代表通用模型来源鉴定 | 已实测 |
| 本项目文体基线 | 长度、句长均值/方差、字符多样性、标点、换行、数字、套语等14维特征＋标准化逻辑回归 | 是表面风格相关性，不是作者身份特征 | 已实测 |

RAID [R5]提供跨生成器、领域和编辑条件的评估思路。本研究借鉴其分条件评估原则，但不声称完整复现RAID，也不使用其结果填充本研究表格。

## 3. 数据、划分和复现

数据来自HC3-Chinese的finance与open_qa子集 [R1]，固定版本与文件摘要见data/source_manifest.json。原站连接不稳定时使用公开镜像获取相同固定版本，并核对原站公开的Git文件标识与下载后的SHA-256。原始全文不随发布包分发，可用脚本重建。

每个问题选择第一条长度在{config['min_chars']}至{config['max_chars']}字符之间的人类回答和AI回答，全文保留、不截断；两类缺一即排除。先按规范化问题摘要分组，剔除规范化全文的精确重复，再以固定种子{config['seed']}在领域内划分约60%/20%/20%。同题两类文本始终在同一划分。金融领域共有{summary['domains']['finance']['eligible_pairs']}对满足条件；开放问答共有{summary['domains']['open_qa']['eligible_pairs']}对满足条件，随机取{summary['domains']['open_qa']['selected_pairs']}对。

训练专用步骤包括词表、IDF、标准化参数和分类器拟合。阈值只使用原始验证集，以经验人类误报率不超过5%为条件确定，然后对原始和编辑测试条件固定。测试集不用于调参或选取改写规则。配置在运行前固定并保存内容摘要，但不是公开登记或独立时间戳意义上的严格预注册。

领域迁移分别只在开放问答训练/验证后测试金融，以及反向设置；对方领域不进入模型拟合或阈值校准。长度敏感性分析在测试集内按领域与预先固定长度区间匹配两类数量，只改变分析子集，不重训和重设阈值。该匹配不保证同题配对，也不能消除全部混杂。

## 4. 对照条件、指标与质量控制

| 条件 | 固定操作 | 目的 |
| --- | --- | --- |
| original | 原文不修改 | 配对基线 |
| punctuation | 规范中文之间的半角逗号和标点前空格 | 观察表面规范编辑的影响 |
| stock_prefaces | 删除句首少量固定引导套语 | 观察有限措辞变化；不补造事实 |
| paragraphs | 按相邻两句重新分段 | 观察格式特征敏感性 |
| combined | 按上述顺序组合 | 观察组合规则效应，不作检测器反馈优化 |

TPR=TP/(TP+FN)，FPR=FP/(FP+TN)，FNR=1−TPR。AUROC是排序区分指标，不等于阈值性能或作者身份概率。输出score是未校准decision_function，不解释为“AI生成概率”。精确率与F1也在CSV中保留，但本研究人为平衡两类，其值不代表真实课堂使用率。

ASR仅在原始条件下已被检出的AI样本上计算：编辑后从阳性转为阴性的数量/原检出AI数量。不能把原本漏检样本加入“成功”分子。人类文本另外统计新增误报。TPR/FPR及ASR给出Wilson 95%区间；AUROC和配对差异按原问题组有放回Bootstrap {config['bootstrap_replicates']}次。原文与变体随组一起重采样，不把变体当独立样本。区间为探索性统计，未进行多重比较校正，不作确认性显著结论。

{quality_table}

数字、引用标记、网址与引号片段的自动保护检查不通过时，规则输出回退为原文；报告保留触发回退的数量。未发生变化的样本仍留在配对分析中。保护检查只覆盖有限字符串，不认证事实、可读性或语义等价，人工语义审查尚未完成。

## 5. 基础检测实验结果

{original_table}

![原始测试集ROC](../figures/roc_original.png)

![混淆矩阵](../figures/confusion_original.png)

同一语料中的高AUROC只能说明对这些继承来源标签的文本可区分。尤其HC3具有特定采集时期和问答体特征，不能据此声称能可靠鉴别当代所有大模型、学生论文或混合协作文本。

## 6. 编辑对照与数据分析

{edits_table}

![编辑影响对比](../figures/editing_effects.png)

表中ΔTPR区间以百分比数值展示，其差值单位为百分点。完整ΔFPR区间、ASR区间、逐样本分数与阈值见results目录。不能因为某一规则没有成功翻转，就声称所有编辑都无法影响检测器；也不能因为发生翻转，就认定编辑文本由人类创作。

本轮结果包括无明显影响和方向相反的条件。报告不挑选有利样本，不反复试改来追求低分。格式变化可能影响文体特征，字符特征对有限编辑则可能保持稳定；具体结论应以对应表格而非“去AI味一定有效”的预设为准。人类文本编辑后误报的变化同样重要。

## 7. 领域迁移、长度混杂与误报风险

{domain_table}

![领域迁移](../figures/domain_shift.png)

跨领域字符分类器仍可能有较高AUROC，却在原阈值下产生很高FPR。原因可能涉及分数整体偏移或特定领域表征；本实验观察到阈值迁移失败，但未单独隔离所有成因，不能把这一解释当作已完成的因果证明。验证集控制的5%经验FPR不是部署环境中的保证。

{length_table}

![长度敏感性](../figures/length_sensitivity.png)

匹配后的样本较少且分箱较粗。长度基线表现的变化提示篇幅混杂值得检查，但不能证明某个检测器只依赖篇幅。此处是敏感性分析，不是新的独立测试集。

举例说明基率影响（非本次实测）：若AI来源占10%、TPR为80%、FPR为5%，阳性结果中AI来源的比例为0.8×0.1/(0.8×0.1+0.05×0.9)=64%。即使如此，“AI来源”也不等于“违反课程规定”。

## 8. 水印实验边界与未完成项

文本来源分类分数、水印识别与签名来源凭证是不同证据。不能用本实验的TPR/FPR替代水印识别率。本项目不实施带密钥水印的规避、移除、密钥推断、伪造或其可规避性实验。

本次未提供授权水印样本及对应识别器，水印效应实验明确未执行，数值为null而非0。详见reports/水印实验状态.json。本项不能作为已完成成果申报。大型预训练检测器的实际运行也仍为待补充项。

## 9. 写作辅助工具

本地网页工具见writinglab/app.py与web/index.html。输入自有或获许可文本并声明来源后，选择固定编辑条件；界面并列显示原文与结果，给出作者核验建议，可导出改动规则、内容摘要和自报来源。服务只绑定127.0.0.1，不保存输入，不上传到外部模型服务。

工具不显示“作弊”结论、不提供按分数自动重写、不插入隐形字符或故意错字，不伪造经历、数据、引用或编辑历史。来源声明标记为未独立验证；内容摘要不能证明作者身份或写作时间。实现细节与核心单元测试、HTTP接口集成测试随源码提供。

## 10. 教师端多模态、多来源综合研判设计

![教师端研判流程](../figures/teacher_review_flow.png)

本流程结合文本材料、创作过程、来源核验，以及经同意的口头说明或现场演示。口头/视频材料提供等效书面替代；不做人脸、声纹、情绪或残障推断。检测分数只用于提出可解释的核验问题，不能直接认定作者身份或作弊。

先确认课程规则和允许的AI协助，再交叉核验草稿、版本差异、实验过程、引用和学生解释。多检测器可能共享特征，不能用多数投票当作独立证据。缺少版本历史、不同意录音或表达紧张本身不构成违规。证据不足时保留不确定性，停止不利推断；存在可核验的具体违规证据时，由人员依既定程序处理并提供陈述、复核和申诉途径。

该部分是流程设计，未开展真人试验或验证识别准确率。教师端研判模板含三个明确标注为模拟的桌面推演情境。

## 11. 风险、伦理与局限

详细风险矩阵见reports/风险与伦理分析.md。主要局限为：两个中文问答领域；旧生成语料；长度筛选和配对要求造成选择偏差；只有两种轻量检测器和长度基线；固定规则覆盖有限、存在大量未改变样本；未人工审核全部语义；来源标签继承自HC3；没有跨生成器、混合写作或真实课堂外部验证。实验数据不支持对任何具体学生作身份或违规判断。

原始全文和私人输入不进入公开仓库；下载原文仍须遵守HC3与更严格上游许可。代码、设计和报告由AI辅助完成，使用者应理解、复核并按课程规则披露，不能描述为未经协助的独立完成作品。

## 12. 提交内容与评分项对应

| 评分项 | 已提供材料 | 明确边界 |
| --- | --- | --- |
| 基础检测30分 | 开源方法调研、两类检测基线、长度诊断、分组划分、逐样本数据、阈值与置信区间 | 非大型预训练检测器复现 |
| 对照测试30分 | 双来源固定编辑、原文对照、ASR与FPR、领域迁移与长度敏感性、图表 | 无水印效果实验，未完成人工语义审查 |
| 多模态研判20分 | 多来源流程图、教师记录模板与模拟情境 | 设计成果，未开展真人试验 |
| 风险伦理20分 | 风险矩阵、隐私、许可、透明编辑、解释与申诉流程 | 不能保证第三方不挪用 |
| 可选拓展 | 领域迁移、长度混杂诊断、本地工具与复现校验 | 是否计分由教师判断 |
| 开源托管 | 本地仓库、提交包与已指定远程仓库 | {publication_label} |

本表是材料定位，不是自评分或满分承诺。

## 参考文献

[R1] Guo, B., et al. How Close is ChatGPT to Human Experts? Comparison Corpus, Evaluation, and Detection. 2023. arXiv:2301.07597. HC3官方项目与数据清单见references.bib及data/source_manifest.json。

[R2] Mitchell, E., et al. DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature. ICML, 2023. arXiv:2301.11305。

[R3] Bao, G., et al. Fast-DetectGPT: Efficient Zero-Shot Detection of Machine-Generated Text via Conditional Probability Curvature. ICLR, 2024. arXiv:2310.05130。

[R4] Hans, A., et al. Spotting LLMs With Binoculars: Zero-Shot Detection of Machine-Generated Text. 2024. arXiv:2401.12070。

[R5] Dugan, L., et al. RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors. 2024. arXiv:2405.07940。

文献用于原理调研，不将论文中的性能数字作为本项目实验结果。原项目说明的获取时间与摘要见data/reference_manifest.json，完整BibTeX见references.bib。
"""
    report = ROOT / "reports/研究报告.md"
    report.write_text(text, encoding="utf-8")
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "toc"])
    style = "body{font:16px/1.85 system-ui,'Microsoft YaHei',sans-serif;max-width:1120px;margin:45px auto;padding:0 26px;color:#203044}h1{font-size:30px;line-height:1.5}h2{border-bottom:1px solid #dbe3ec;padding-bottom:8px;margin-top:40px}table{border-collapse:collapse;width:100%;font-size:14px;margin:20px 0}th,td{border:1px solid #d5dfe7;padding:9px 12px;text-align:left;vertical-align:top}th{background:#eaf1f5}img{max-width:100%;height:auto}code,pre{background:#f2f5f7}pre{padding:18px;overflow:auto}@media print{body{font-size:11pt;margin:0}h2{break-after:avoid}img,table{break-inside:avoid}}"
    (ROOT / "reports/研究报告.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AI文本检测与透明编辑实验报告</title><style>'+style+'</style><body>'+body+'</body></html>',encoding="utf-8")
    print(f"Report generated: {report}")


if __name__ == "__main__": main()
