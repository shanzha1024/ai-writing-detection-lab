"""Run all declared experiments offline after downloading HC3."""
from __future__ import annotations
import csv
import hashlib
import importlib.metadata
import json
import os
import pathlib
import platform
import sys
import time
from collections import Counter
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if (ROOT / ".vendor").exists():
    sys.path.insert(0, str(ROOT / ".vendor"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))

import joblib
import numpy as np
from writinglab.data import prepare
from writinglab.detectors import make_detector
from writinglab.edits import transform
from writinglab.metrics import choose_threshold, paired_effect, summarize


def save_csv(path, rows):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    started = time.perf_counter()
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    config_sha = hashlib.sha256((ROOT / "config.json").read_bytes()).hexdigest()
    rows, dataset_summary = prepare(ROOT, config)
    for folder in ("results", "models", "figures", "reports"):
        (ROOT / folder).mkdir(exist_ok=True)
    (ROOT / "results/registered_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dataset_summary, ensure_ascii=False), flush=True)
    transformed, quality = {}, []
    for row in rows:
        if row["split"] != "test":
            continue
        for variant in config["variants"]:
            text, detail = transform(row["text"], variant)
            transformed[row["sample_id"], variant] = text
            quality.append(dict(sample_id=row["sample_id"], group_id=row["group_id"],
                domain=row["domain"], label=row["label"], variant=variant, changed=detail["changed"],
                protected_checks_passed=detail["protected_checks_passed"],
                blocked_and_reverted=detail["blocked_and_reverted"],
                nonspace_length_ratio=detail["nonspace_length_ratio"],
                edited_sha256=detail["edited_sha256"], semantic_review="not_performed_by_human"))
    save_csv(ROOT / "results/edit_quality.csv", quality)

    regimes = {
        "in_domain": (lambda r: True, lambda r: True),
        "open_qa_to_finance": (lambda r: r["domain"] == "open_qa", lambda r: r["domain"] == "finance"),
        "finance_to_open_qa": (lambda r: r["domain"] == "finance", lambda r: r["domain"] == "open_qa"),
    }
    metrics, predictions, calibrations = [], [], []
    for regime, (training_domain, testing_domain) in regimes.items():
        train = [r for r in rows if r["split"] == "train" and training_domain(r)]
        validation = [r for r in rows if r["split"] == "validation" and training_domain(r)]
        test = [r for r in rows if r["split"] == "test" and testing_domain(r)]
        assert not {r["group_id"] for r in train} & {r["group_id"] for r in test}
        y_train, y_val, y_test = [np.array([r["label"] for r in partition])
                                for partition in (train, validation, test)]
        variants = config["variants"] if regime == "in_domain" else ["original", "combined"]
        for name in config["detectors"]:
            fit_started = time.perf_counter()
            detector = make_detector(name, config["seed"])
            detector.fit([r["text"] for r in train], y_train)
            fit_seconds = time.perf_counter() - fit_started
            validation_scores = detector.decision_function([r["text"] for r in validation])
            threshold = choose_threshold(y_val, validation_scores, config["validation_fpr_cap"])
            val_metrics = summarize(y_val, validation_scores, threshold)
            calibrations.append(dict(regime=regime, detector=name, threshold=threshold,
                validation_human_n=val_metrics["human_n"], validation_ai_n=val_metrics["ai_n"],
                validation_fpr=val_metrics["fpr"], validation_tpr=val_metrics["tpr"], fit_seconds=fit_seconds,
                threshold_rule="empirical_validation_human_fpr_at_most_5_percent"))
            joblib.dump({"model": detector, "threshold": threshold, "config_sha256": config_sha},
                        ROOT / "models" / f"{regime}__{name}.joblib")
            original_scores = detector.decision_function([r["text"] for r in test])
            for variant in variants:
                texts = [transformed[r["sample_id"], variant] for r in test]
                score_started = time.perf_counter()
                scores = detector.decision_function(texts)
                score_seconds = time.perf_counter() - score_started
                entry = dict(regime=regime, detector=name, variant=variant, threshold=threshold,
                    score_type="uncalibrated_decision_function_not_probability", fit_seconds=fit_seconds,
                    score_seconds=score_seconds, **summarize(y_test, scores, threshold),
                    **paired_effect(y_test, original_scores, scores, threshold,
                                    [r["group_id"] for r in test], config["bootstrap_replicates"], config["seed"]))
                metrics.append(entry)
                for row, score, text in zip(test, scores, texts):
                    predictions.append(dict(regime=regime, detector=name, variant=variant,
                        sample_id=row["sample_id"], group_id=row["group_id"], domain=row["domain"],
                        label=row["label"], chars=len(text), score=float(score), threshold=threshold,
                        predicted_ai=int(score >= threshold)))
                print(f"{regime} {name} {variant}: AUROC={entry['auroc']:.4f} TPR={entry['tpr']:.3f} FPR={entry['fpr']:.3f}", flush=True)

    save_csv(ROOT / "results/predictions.csv", predictions)
    save_csv(ROOT / "results/calibration.csv", calibrations)
    flat = [{k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in r.items()}
            for r in metrics]
    save_csv(ROOT / "results/metrics.csv", flat)
    (ROOT / "results/metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    # Length-matched sensitivity analysis uses fixed bins; never refits model/threshold on test.
    sensitivity = []
    rng = np.random.default_rng(config["seed"])
    for name in config["detectors"]:
        original = [r for r in predictions if r["regime"] == "in_domain" and r["detector"] == name and r["variant"] == "original"]
        matched = []
        for domain in config["domains"]:
            for low, high in ((80, 160), (160, 320), (320, 640), (640, 1280), (1280, 6001)):
                bucket = {label: [r for r in original if r["domain"] == domain and r["label"] == label and low <= r["chars"] < high] for label in (0, 1)}
                n = min(len(bucket[0]), len(bucket[1]))
                for label in (0, 1):
                    if n:
                        ids = rng.choice(len(bucket[label]), n, replace=False)
                        matched.extend(bucket[label][i] for i in ids)
        # Reset generator so each detector has the identical matched sample IDs.
        rng = np.random.default_rng(config["seed"])
        if matched:
            m = summarize([r["label"] for r in matched], [r["score"] for r in matched], matched[0]["threshold"])
            sensitivity.append(dict(detector=name, analysis="domain_and_length_bin_matched", **m))
    (ROOT / "results/length_sensitivity.json").write_text(json.dumps(sensitivity, ensure_ascii=False, indent=2), encoding="utf-8")
    versions = {p: importlib.metadata.version(p) for p in ("numpy", "scipy", "scikit-learn", "matplotlib", "markdown")}
    lock = [f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions(path=[str(ROOT / ".vendor")])]
    if lock:
        (ROOT / "requirements-lock.txt").write_text("\n".join(sorted(set(lock), key=str.lower)) + "\n", encoding="utf-8")
    integrity = dict(run_at=datetime.now(timezone.utc).isoformat(), config_sha256=config_sha,
        python=sys.version, platform=platform.platform(), package_versions=versions,
        total_seconds=time.perf_counter()-started, prediction_rows=len(predictions),
        metric_rows=len(metrics), group_overlap=0, real_corpus=True,
        pretrained_detectors_executed=False, watermark_evasion_experiments_executed=False,
        human_semantic_review_completed=False,
        publication_status="local_repository_prepared_not_published")
    (ROOT / "results/run_manifest.json").write_text(json.dumps(integrity, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(integrity, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
