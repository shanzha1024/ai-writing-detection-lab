"""Fixed, transparent editing controls; no model feedback or watermark processing."""
from __future__ import annotations
import hashlib
import re
from collections import Counter

PREFACES = ("综上所述，", "总而言之，", "总的来说，", "值得注意的是，", "需要指出的是，", "从整体上看，")
VARIANTS = ("original", "punctuation", "stock_prefaces", "paragraphs", "combined")
PROTECTED = re.compile(r"https?://[^\s<>]+|\d+(?:[.,]\d+)*%?|\[\d+\]|“[^”]*”|「[^」]*」")


def protected_fragments(text: str) -> Counter:
    return Counter(PROTECTED.findall(text))


def transform(text: str, variant: str) -> tuple[str, dict]:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown editing condition: {variant}")
    result = text
    changes = []
    if variant in ("punctuation", "combined"):
        # Only punctuation between Chinese characters; never insert invisible characters.
        result, count = re.subn(r"(?<=[\u4e00-\u9fff]),(?=[\u4e00-\u9fff])", "，", result)
        result, count2 = re.subn(r"[ \t]+(?=[，。！？；])", "", result)
        if count + count2:
            changes.append({"rule": "punctuation_spacing", "count": count + count2})
    if variant in ("stock_prefaces", "combined"):
        for phrase in PREFACES:
            # Do not remove phrases inside quotations or mid-sentence.
            pattern = r"(^|[。！？\n])([ \t]*)" + re.escape(phrase)
            result, count = re.subn(pattern, r"\1\2", result)
            if count:
                changes.append({"rule": "remove_stock_preface", "phrase": phrase, "count": count})
    if variant in ("paragraphs", "combined"):
        sentences = re.findall(r"[^。！？]+[。！？]?|[。！？]", result)
        sentences = [s.replace("\r", "").replace("\n", "").strip() for s in sentences if s.strip()]
        if sentences:
            candidate = "\n\n".join("".join(sentences[i:i+2]) for i in range(0, len(sentences), 2))
            if candidate != result:
                result = candidate
                changes.append({"rule": "paragraph_every_two_sentences", "count": 1})
    preserved = protected_fragments(text) == protected_fragments(result)
    blocked = not preserved
    if blocked:
        # A rule must never silently alter the protected numbers, quotations, URLs or citations.
        result, changes = text, []
    original_chars = len(re.sub(r"\s", "", text))
    revised_chars = len(re.sub(r"\s", "", result))
    return result, {
        "variant": variant, "changed": result != text, "rules": changes,
        "protected_checks_passed": preserved, "blocked_and_reverted": blocked,
        "nonspace_length_ratio": revised_chars / max(1, original_chars),
        "original_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "edited_sha256": hashlib.sha256(result.encode()).hexdigest(),
        "semantic_review": "not_performed_by_human",
    }


def suggestions(text: str) -> list[str]:
    output = []
    if any(x in text for x in PREFACES):
        output.append("存在程式化开场或总结语；可由作者确认是否删去。")
    sentences = [s for s in re.split(r"[。！？!?]", text) if s.strip()]
    if any(len(s) > 100 for s in sentences):
        output.append("存在较长句子，建议作者按论点拆句，并核对逻辑关系。")
    if not re.search(r"\[\d+\]|https?://", text):
        output.append("未发现显式引用标记；涉及事实或数据的内容应由作者补充可核验来源。")
    output.append("具体事实、经历、实验数据与引用由作者核实补充；规则编辑不能证明文本为人写，也不认证语义等价。")
    return output
