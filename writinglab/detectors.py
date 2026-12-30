from __future__ import annotations
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from .edits import PREFACES

STYLE_NAMES = ("log_length", "sentence_mean", "sentence_std", "char_type_ratio", "punct_density",
    "comma_density", "line_density", "digit_density", "latin_density", "preface_density",
    "first_person_density", "question_density", "list_density", "short_sentence_fraction")


def style_features(texts):
    features = []
    for text in texts:
        n = max(1, len(text))
        sentences = [len(s.strip()) for s in re.split(r"[。！？!?]", text) if s.strip()] or [n]
        features.append([
            np.log1p(n), np.mean(sentences), np.std(sentences), len(set(text)) / n,
            len(re.findall(r"[^\w\s]", text)) / n, (text.count("，")+text.count(",")) / n,
            text.count("\n") / n, sum(c.isdigit() for c in text) / n,
            len(re.findall(r"[a-zA-Z]", text)) / n, sum(text.count(p) for p in PREFACES) / n,
            sum(text.count(p) for p in ("我", "本人", "我们")) / n,
            (text.count("？") + text.count("?")) / n,
            len(re.findall(r"(?:^|\n)\s*(?:\d+[.、]|[一二三四五六七八九十]+、)", text)) / n,
            np.mean(np.array(sentences) <= 20),
        ])
    return np.asarray(features, dtype=float)


def length_features(texts):
    return np.array([[np.log1p(len(t))] for t in texts])


def make_detector(name: str, seed: int):
    lr = LogisticRegression(C=1.0, max_iter=2000, solver="liblinear", random_state=seed)
    if name == "char_tfidf_lr":
        return Pipeline([("features", TfidfVectorizer(analyzer="char", ngram_range=(2, 4),
            min_df=3, max_features=20000, sublinear_tf=True)), ("classifier", lr)])
    if name == "style_lr":
        return Pipeline([("features", FunctionTransformer(style_features)),
                         ("scale", StandardScaler()), ("classifier", lr)])
    if name == "length_only":
        return Pipeline([("features", FunctionTransformer(length_features)),
                         ("scale", StandardScaler()), ("classifier", lr)])
    raise ValueError(name)
