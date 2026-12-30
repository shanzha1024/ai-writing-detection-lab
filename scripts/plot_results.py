from __future__ import annotations
import csv
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".vendor"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import roc_curve

NAMES = {"char_tfidf_lr": "字符 TF-IDF＋逻辑回归", "style_lr": "文体特征＋逻辑回归", "length_only": "仅长度（混杂诊断）"}
VARS = {"original": "原文", "punctuation": "标点规范", "stock_prefaces": "删减句首套语", "paragraphs": "分段", "combined": "组合规则"}
COLORS = ["#176B87", "#B65A3A", "#678A70"]


def setup():
    for candidate in (pathlib.Path("C:/Windows/Fonts/msyh.ttc"), pathlib.Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")):
        if candidate.exists():
            font_manager.fontManager.addfont(str(candidate))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(candidate)).get_name()
            break
    plt.rcParams.update({"font.size": 10, "axes.unicode_minus": False, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titleweight": "bold", "savefig.facecolor": "white"})


def save(fig, name):
    fig.savefig(ROOT / "figures" / f"{name}.png", dpi=170, bbox_inches="tight")
    fig.savefig(ROOT / "figures" / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def main():
    setup()
    metrics = json.loads((ROOT / "results/metrics.json").read_text(encoding="utf-8"))
    predictions = list(csv.DictReader((ROOT / "results/predictions.csv").open(encoding="utf-8-sig")))
    primary = [m for m in metrics if m["regime"] == "in_domain"]
    variants = list(VARS)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for ax, key, label in zip(axes, ("tpr", "fpr"), ("AI检出率 TPR", "人类文本误报率 FPR")):
        for i, detector in enumerate(NAMES):
            rows = [next(m for m in primary if m["detector"] == detector and m["variant"] == v) for v in variants]
            values = np.array([m[key] for m in rows])*100
            ci = np.array([m[f"{key}_ci"] for m in rows])*100
            ax.errorbar(np.arange(len(variants)), values, yerr=np.maximum(0, np.array([values-ci[:,0], ci[:,1]-values])),
                marker="o", capsize=3, color=COLORS[i], label=NAMES[detector], linewidth=1.7)
        ax.set_xticks(range(len(variants)), [VARS[v] for v in variants], rotation=15)
        ax.set_ylim(-1, 104 if key == "tpr" else 30)
        if key == "fpr":
            upper = max(m["fpr_ci"][1]*100 for m in primary)
            ax.set_ylim(-1, max(30, upper+3))
        ax.set_ylabel(label+"（%）")
        ax.grid(axis="y", alpha=.18)
        ax.set_title(label+"：阈值在原始验证集固定")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("固定编辑规则对检测结果的影响（误差线为95% Wilson区间）", fontsize=13)
    save(fig, "editing_effects")

    fig, ax = plt.subplots(figsize=(7.4, 5.5), layout="constrained")
    for i, detector in enumerate(NAMES):
        rows = [r for r in predictions if r["regime"] == "in_domain" and r["variant"] == "original" and r["detector"] == detector]
        x, y, _ = roc_curve([int(r["label"]) for r in rows], [float(r["score"]) for r in rows])
        m = next(m for m in primary if m["detector"] == detector and m["variant"] == "original")
        ax.plot(x, y, color=COLORS[i], label=f"{NAMES[detector]}  AUC={m['auroc']:.3f}")
    ax.plot([0,1],[0,1], color="#9ca3af", linestyle="--", linewidth=1)
    ax.set(xlabel="人类文本误报率 FPR", ylabel="AI文本检出率 TPR", title="原始测试集 ROC：仅表示本语料上的区分能力", xlim=(0,1), ylim=(0,1.02))
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=.15)
    save(fig, "roc_original")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for ax, detector in zip(axes, ("char_tfidf_lr", "style_lr")):
        m = next(m for m in primary if m["detector"] == detector and m["variant"] == "original")
        table = np.array([[m["tn"],m["fp"]],[m["fn"],m["tp"]]])
        ax.imshow(table, cmap="Blues", vmin=0)
        for i in range(2):
            for j in range(2):
                ax.text(j,i,str(table[i,j]),ha="center",va="center",fontsize=20,color="white" if table[i,j]>table.max()*.55 else "#172b42")
        ax.set_xticks([0,1],["预测人类","预测AI"])
        ax.set_yticks([0,1],["来源标签：人类","来源标签：AI"])
        ax.set_title(NAMES[detector])
    fig.suptitle("原始测试集混淆矩阵（计数，不是学生作弊证据）", fontsize=13)
    save(fig, "confusion_original")

    regimes = ["in_domain", "open_qa_to_finance", "finance_to_open_qa"]
    labels = ["同领域混合", "开放问答训练→金融测试", "金融训练→开放问答测试"]
    fig, axes = plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    for ax, key in zip(axes,("tpr","fpr")):
        for i, detector in enumerate(NAMES):
            vals=[next(m[key] for m in metrics if m["regime"]==r and m["detector"]==detector and m["variant"]=="original")*100 for r in regimes]
            ax.bar(np.arange(3)+(i-1)*.24, vals, width=.23, color=COLORS[i], label=NAMES[detector])
        ax.set_xticks(range(3),labels,rotation=12)
        ax.set_ylabel(("检出率 TPR" if key=="tpr" else "误报率 FPR")+"（%）")
        ax.set_ylim(0,100 if key=="tpr" else max(30,ax.get_ylim()[1]+3))
        ax.grid(axis="y",alpha=.15)
    axes[0].legend(fontsize=8)
    fig.suptitle("领域迁移：阈值仍来自训练领域的独立验证集",fontsize=13)
    save(fig,"domain_shift")

    matched=json.loads((ROOT/"results/length_sensitivity.json").read_text(encoding="utf-8"))
    fig,ax=plt.subplots(figsize=(9,4.7),layout="constrained")
    x=np.arange(3)
    originals=[next(m["auroc"] for m in primary if m["detector"]==d and m["variant"]=="original") for d in NAMES]
    adjusted=[next(m["auroc"] for m in matched if m["detector"]==d) for d in NAMES]
    ax.bar(x-.18,originals,.35,label="原始测试集",color=COLORS[0])
    ax.bar(x+.18,adjusted,.35,label="领域＋长度分箱匹配",color="#81ADB5")
    ax.set_xticks(x,list(NAMES.values()))
    ax.set_ylim(0,1.05)
    ax.set_ylabel("AUROC")
    ax.set_title("长度混杂敏感性分析（匹配后为较小子集，不能视为因果证明）")
    ax.legend()
    ax.grid(axis="y",alpha=.15)
    save(fig,"length_sensitivity")

    fig,ax=plt.subplots(figsize=(12,7.2),layout="constrained")
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis("off")
    def box(x,y,w,h,text,color="#e8f0f5"):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.012",facecolor=color,edgecolor="#9baec0",linewidth=1))
        ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=10,linespacing=1.7)
    def arrow(start,end):ax.annotate("",xy=end,xytext=start,arrowprops={"arrowstyle":"->","color":"#526c80","lw":1.3})
    box(.03,.77,.27,.16,"文本证据\n适用语言、长度、模型版本\n分数仅作线索")
    box(.365,.77,.27,.16,"过程与来源证据\n草稿、版本差异、实验记录\n来源与引用核验")
    box(.70,.77,.27,.16,"多模态解释证据\n经同意的口头解释／演示\n提供等效书面替代")
    box(.20,.48,.60,.17,"人工交叉核验与学生陈述\n区分授权AI协助、来源不足、规则理解差异\n缺失历史记录本身不能证明作弊", "#e4f0ea")
    for x in (.165,.5,.835):arrow((x,.76),(.5,.66))
    box(.05,.20,.39,.15,"证据不足或相互矛盾\n停止不利推断，补充核验／支持", "#fff2d9")
    box(.56,.20,.39,.15,"存在可核验的具体违规证据\n依课程规则与正式程序人工处理", "#f5e7e2")
    arrow((.40,.47),(.245,.36));arrow((.60,.47),(.755,.36))
    ax.text(.5,.055,"禁止：检测分数直接定性  ·  多检测器简单投票  ·  生物特征推断  ·  缺失证据自动扣分\n建议：最小化收集、明确保留期限、允许解释与申诉、记录教师判断理由",ha="center",va="center",fontsize=10,color="#52616f")
    ax.set_title("教师端多模态、多来源综合研判流程（设计方案，尚未开展真人试验）",fontsize=14,pad=16)
    save(fig,"teacher_review_flow")
    print("Generated 6 figures in PNG and SVG")


if __name__=="__main__":main()
