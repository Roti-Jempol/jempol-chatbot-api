import json
import logging
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np

logger = logging.getLogger("jempol-chatbot-api.intent")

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


class IntentClassifier:
    def __init__(self, default_threshold: float = 0.5) -> None:
        self.model: Any = None
        self.info: dict = {}
        self.threshold: float = default_threshold

    def load(self, model_path: Path, info_path: Path) -> None:
        if info_path.exists():
            self.info = json.loads(info_path.read_text(encoding="utf-8"))
            self.threshold = float(self.info.get("threshold_default", self.threshold))
        if model_path.exists():
            self.model = joblib.load(model_path)
            logger.info("Intent model dimuat: %s", self.info.get("best_model", model_path.name))
        else:
            logger.error("Model tidak ditemukan: %s", model_path)

    def predict(self, raw_text: str) -> tuple[str, float]:
        if self.model is None:
            raise RuntimeError("Model intent belum dimuat di server.")
        cleaned = preprocess(raw_text)
        probs = self.model.predict_proba([cleaned])[0]
        idx = int(np.argmax(probs))
        return str(self.model.classes_[idx]), round(float(probs[idx]), 4)
