from __future__ import annotations
import math
import numpy as np
from sklearn.metrics import roc_auc_score, confusion_matrix, precision_score, f1_score


def choose_threshold(y, scores, fpr_cap: float) -> float:
    """Use original validation humans only; ties cannot exceed the empirical FP budget."""
    negatives = np.sort(np.asarray(scores)[np.asarray(y) == 0])
    if not len(negatives):
        raise ValueError("Validation contains no human samples")
    allowed = math.floor(fpr_cap * len(negatives))
    return float(np.nextafter(negatives[-allowed-1], np.inf))


def wilson(success: int, total: int):
    if total == 0:
        return [None, None]
    z = 1.959963984540054
    p = success / total
    d = 1 + z*z/total
    center = (p + z*z/(2*total))/d
    width = z * math.sqrt(p*(1-p)/total + z*z/(4*total*total))/d
    return [max(0.0, center-width), min(1.0, center+width)]


def summarize(y, scores, threshold):
    y, scores = np.asarray(y), np.asarray(scores)
    pred = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    tpr, fpr = tp / max(1, tp+fn), fp / max(1, fp+tn)
    return dict(n=len(y), human_n=tn+fp, ai_n=tp+fn, tn=tn, fp=fp, fn=fn, tp=tp,
        auroc=float(roc_auc_score(y, scores)), tpr=tpr, fpr=fpr, fnr=1-tpr,
        precision=float(precision_score(y, pred, zero_division=0)),
        f1=float(f1_score(y, pred, zero_division=0)), balanced_accuracy=(tpr+1-fpr)/2,
        tpr_ci=wilson(tp, tp+fn), fpr_ci=wilson(fp, fp+tn))


def paired_effect(y, original_scores, edited_scores, threshold, groups, repeats, seed):
    y = np.asarray(y)
    a = np.asarray(original_scores) >= threshold
    b = np.asarray(edited_scores) >= threshold
    groups = np.asarray(groups)
    eligible = (y == 1) & a
    success = int((eligible & ~b).sum())
    count = int(eligible.sum())
    human_eligible = (y == 0) & ~a
    human_flips = int((human_eligible & b).sum())
    output = dict(asr=success/count if count else None, asr_success=success, asr_denominator=count,
        asr_ci=wilson(success, count), human_new_fp=human_flips,
        human_new_fp_denominator=int(human_eligible.sum()),
        delta_tpr=float(b[y == 1].mean()-a[y == 1].mean()),
        delta_fpr=float(b[y == 0].mean()-a[y == 0].mean()))
    unique = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in unique}
    rng = np.random.default_rng(seed)
    delta, aucs = [], []
    for _ in range(repeats):
        ids = np.concatenate([index[g] for g in rng.choice(unique, len(unique), replace=True)])
        ys = y[ids]
        if len(np.unique(ys)) < 2:
            continue
        delta.append([float(b[ids][ys == 1].mean()-a[ids][ys == 1].mean()),
                      float(b[ids][ys == 0].mean()-a[ids][ys == 0].mean())])
        aucs.append(roc_auc_score(ys, np.asarray(edited_scores)[ids]))
    ci = np.quantile(np.asarray(delta), [0.025, 0.975], axis=0)
    output.update(delta_tpr_ci=ci[:, 0].tolist(), delta_fpr_ci=ci[:, 1].tolist(),
                  auroc_ci=np.quantile(aucs, [0.025, 0.975]).tolist(), bootstrap_unit="question_group")
    return output
