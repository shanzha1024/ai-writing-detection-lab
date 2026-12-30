from __future__ import annotations
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path


def digest(text):
    return hashlib.sha256(re.sub(r"\s+", "", text).encode("utf-8")).hexdigest()


def prepare(root: Path, config: dict):
    cache = root / ".cache" / "raw"
    rng = random.Random(config["seed"])
    all_rows, seen_questions, seen_texts = [], set(), set()
    counts = {}
    for domain in config["domains"]:
        candidates = []
        source = cache / f"{domain}.jsonl"
        for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            record = json.loads(line)
            question_hash = digest(str(record.get("question", "")))
            if not str(record.get("question", "")).strip():
                question_hash = digest(f"{domain}:{line_number}")
            selected = []
            for field, label in (("human_answers", 0), ("chatgpt_answers", 1)):
                answers = record.get(field, [])
                eligible = [(i, t.strip()) for i, t in enumerate(answers)
                    if isinstance(t, str) and config["min_chars"] <= len(t.strip()) <= config["max_chars"]]
                if not eligible:
                    break
                i, text = eligible[0]
                selected.append(dict(label=label, text=text, answer_index=i))
            if len(selected) != 2:
                continue
            hashes = [digest(r["text"]) for r in selected]
            if hashes[0] == hashes[1] or question_hash in seen_questions or any(h in seen_texts for h in hashes):
                continue
            seen_questions.add(question_hash)
            seen_texts.update(hashes)
            group_id = question_hash[:20]
            pair = []
            for item, text_hash in zip(selected, hashes):
                pair.append(dict(**item, group_id=group_id, sample_id=f"{group_id}-{item['label']}",
                    domain=domain, source_row=line_number, source_id=str(record.get("id", "")),
                    text_sha256=text_hash, chars=len(item["text"])))
            candidates.append(pair)
        rng.shuffle(candidates)
        eligible_count = len(candidates)
        candidates = candidates[:config["pairs_per_domain"]]
        if len(candidates) < 50:
            raise ValueError(f"Too few eligible independent pairs for {domain}: {len(candidates)}")
        n_train = int(len(candidates)*config["train_fraction"])
        n_val = int(len(candidates)*config["validation_fraction"])
        for index, pair in enumerate(candidates):
            split = "train" if index < n_train else "validation" if index < n_train+n_val else "test"
            all_rows.extend(dict(**row, split=split) for row in pair)
        counts[domain] = dict(eligible_pairs=eligible_count, selected_pairs=len(candidates))
    sets = {split: {r["group_id"] for r in all_rows if r["split"] == split}
            for split in ("train", "validation", "test")}
    assert not sets["train"] & sets["validation"]
    assert not sets["train"] & sets["test"]
    assert not sets["validation"] & sets["test"]
    text_sets = {s: {r["text_sha256"] for r in all_rows if r["split"] == s} for s in sets}
    assert not text_sets["train"] & text_sets["test"]
    root.joinpath("data").mkdir(exist_ok=True)
    root.joinpath("data/samples.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows), encoding="utf-8")
    manifest = [{k: v for k, v in r.items() if k != "text"} for r in all_rows]
    root.joinpath("data/sample_manifest.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in manifest), encoding="utf-8")
    summary = dict(domains=counts, samples=len(all_rows), groups=len(set(r["group_id"] for r in all_rows)),
        split_counts=dict(Counter(r["split"] for r in all_rows)),
        inherited_labels="HC3 human_answers=0; chatgpt_answers=1. Not independently forensic-verified.",
        grouping="normalized question SHA-256; exact normalized answer duplicates removed globally",
        selection="first eligible human and AI answer in each retained question; no truncation")
    root.joinpath("data/sample_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return all_rows, summary
