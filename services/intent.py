from collections import Counter
import gzip
import json
import logging
import math
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger("jempol-chatbot-api.intent")

TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")

# Wajib identik dengan notebook training
SLANG = {
    "yg": "yang", "gk": "tidak", "gak": "tidak", "ga": "tidak", "nggak": "tidak",
    "brp": "berapa", "brapa": "berapa", "hrg": "harga", "pesen": "pesan",
    "rb": "ribu", "rekom": "rekomendasi", "rekomen": "rekomendasi",
    "min": "admin", "jg": "juga", "tdk": "tidak", "bgt": "banget",
    "dgn": "dengan", "utk": "untuk", "krn": "karena", "sy": "saya", "aq": "aku",
}


def preprocess(t: str) -> str:
    t = str(t).lower()
    t = re.sub(r"(\d+)\s*(rb|k)\b", r"\1 ribu", t)
    t = re.sub(r"rp\.?\s?(\d[\d.]*)", lambda m: m.group(1).replace(".", "") + " rupiah", t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)
    return " ".join(SLANG.get(w, w) for w in t.split())


def _accumulate_branch_logits(
    counts: Counter[str],
    table: dict[str, list[float]],
    logits: list[float],
) -> None:
    """Compute sublinear L2-normalized TF-IDF scores and add weighted logits in-place."""
    if not counts:
        return
    weighted: dict[str, float] = {}
    sq_sum = 0.0
    for ngram, count in counts.items():
        val = (1.0 + math.log(count)) * table[ngram][0]
        weighted[ngram] = val
        sq_sum += val * val

    norm = math.sqrt(sq_sum)
    if norm <= 0.0:
        return

    n_classes = len(logits)
    for ngram, val in weighted.items():
        norm_val = val / norm
        row = table[ngram]
        for idx in range(n_classes):
            logits[idx] += norm_val * row[idx + 1]


class IntentClassifier:
    """Pure-Python TF-IDF (word + char_wb) + Logistic Regression classifier."""

    def __init__(self, default_threshold: float = 0.5) -> None:
        self.model: Any = None
        self.info: dict = {}
        self.threshold: float = default_threshold

    def load(self, model_path: Path, info_path: Path) -> None:
        if info_path.exists():
            self.info = json.loads(info_path.read_text(encoding="utf-8"))
            self.threshold = float(self.info.get("threshold_default", self.threshold))
        if model_path.exists():
            if model_path.suffix == ".gz":
                with gzip.open(model_path, "rt", encoding="utf-8") as fh:
                    self.model = json.load(fh)
            else:
                self.model = json.loads(model_path.read_text(encoding="utf-8"))
            logger.info("Intent model lite dimuat: %s", self.info.get("best_model", model_path.name))
        else:
            logger.error("Model tidak ditemukan: %s", model_path)

    def predict(self, raw_text: str) -> tuple[str, float]:
        if self.model is None:
            raise RuntimeError("Model intent belum dimuat di server.")

        cleaned = preprocess(raw_text)
        classes: list[str] = self.model["classes"]
        logits = list(self.model["intercept"])

        # 1. Word TF-IDF branch
        word_table: dict[str, list[float]] = self.model["word_table"]
        w_min, w_max = self.model["word_ngram_range"]
        tokens = TOKEN_RE.findall(cleaned)
        word_counts: Counter[str] = Counter()
        for n in range(w_min, w_max + 1):
            for i in range(len(tokens) - n + 1):
                ng = " ".join(tokens[i : i + n])
                if ng in word_table:
                    word_counts[ng] += 1
        _accumulate_branch_logits(word_counts, word_table, logits)

        # 2. Char_wb TF-IDF branch
        char_table: dict[str, list[float]] = self.model["char_table"]
        c_min, c_max = self.model["char_ngram_range"]
        char_counts: Counter[str] = Counter()
        for word in cleaned.split():
            padded = f" {word} "
            plen = len(padded)
            for n in range(c_min, min(c_max, plen) + 1):
                for i in range(plen - n + 1):
                    ng = padded[i : i + n]
                    if ng in char_table:
                        char_counts[ng] += 1
        _accumulate_branch_logits(char_counts, char_table, logits)

        # 3. Softmax
        max_logit = max(logits)
        exps = [math.exp(z - max_logit) for z in logits]
        exp_sum = sum(exps)
        probs = [e / exp_sum for e in exps]
        best_idx = max(range(len(classes)), key=lambda i: probs[i])
        return str(classes[best_idx]), round(float(probs[best_idx]), 4)
