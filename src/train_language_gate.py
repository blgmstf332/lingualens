"""Desteklenmeyen dil denetimini eğitir. Dört dilli ana modele dokunmaz.

python src/train_language_gate.py --massive data/raw/massive/1.1/data
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from gate_data import load_gate_data, strip_accents
from language_gate import LENGTH_BINS, LanguageGate


ROOT = Path(__file__).resolve().parent.parent
LONG_TEXTS_PER_LANGUAGE = 2500

# Doğrulamada göze alınan yanlış ret payı (desteklenen metnin reddedilmesi).
# Kısa metinde daha yüksek: %1'de tutulursa desteklenmeyen kısa metin yakalanamıyor.
REJECTION_BUDGET = {"1": 0.05, "2-3": 0.05, "4-7": 0.02, "8+": 0.01}


def sample_training(train):
    """Desteklenen dillerin tamamı; diğerlerinden kısa metinler + 2.500 uzun metin."""
    parts = []
    for _, group in train.groupby("lang"):
        if not group.supported.iloc[0]:
            short = group.bin.isin(["1", "2-3"])
            long = group[~short]
            group = pd.concat([group[short], long.sample(
                min(len(long), LONG_TEXTS_PER_LANGUAGE), random_state=0)])
        parts.append(group)
    return pd.concat(parts)


def accentless_copies(texts):
    """Aksanlı metinlerin aksansız yazılmış kopyaları.

    Bütün dillere uygulanır. Yalnızca Türkçeye uygulansaydı yardımcı model
    "aksansız yazım = desteklenen dil" ilişkisini öğrenebilirdi.
    """
    plain = texts.norm.map(strip_accents)
    return texts.assign(norm=plain)[plain != texts.norm]


def fit(train):
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                                 max_features=50000, sublinear_tf=True, dtype=np.float32)
    features = vectorizer.fit_transform(train.norm)
    classifier = LogisticRegression(max_iter=150, tol=1e-3, class_weight="balanced")
    classifier.fit(features, train.lang.to_numpy())
    return vectorizer, classifier


def choose_thresholds(scores, bins):
    """Desteklenen doğrulama metinlerinin skorlarından uzunluk başına eşik."""
    return {b: float(np.quantile(scores[bins == b], REJECTION_BUDGET[b])) for b in LENGTH_BINS}


def train_gate(df, held_out=()):
    df = df[df.latin & ~df.lang.isin(list(held_out))]
    train = sample_training(df[df.split == "train"])
    vectorizer, classifier = fit(pd.concat([train, accentless_copies(train)]))
    # Eşikler, Türkçenin iki yazımını da kapsayan doğrulama metinlerinde seçilir.
    dev = df[(df.split == "dev") & df.supported]
    dev = pd.concat([dev, accentless_copies(dev[dev.lang == "tr"])])
    scores = LanguageGate(vectorizer, classifier, {}).scores(dev.norm)
    return LanguageGate(vectorizer, classifier, choose_thresholds(scores, dev.bin.to_numpy()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--massive", required=True, help="MASSIVE 1.1 data klasörü")
    parser.add_argument("--dataset", default=ROOT / "data/processed/short_focused_dataset.csv")
    parser.add_argument("--output", default=ROOT / "models/language_gate.joblib")
    args = parser.parse_args()

    gate = train_gate(load_gate_data(args.massive, args.dataset))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": gate.vectorizer, "classifier": gate.classifier,
                 "thresholds": gate.thresholds}, args.output, compress=3)
    print("Eşikler:", {b: round(t, 4) for b, t in gate.thresholds.items()})
    print("Kaydedildi:", args.output)


if __name__ == "__main__":
    main()
