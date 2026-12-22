"""Desteklenmeyen dil denetimini ayrılmış test verisinde ölçer.

Üç soru: Tanımadığı dili ne kadar yakalıyor? Tanıdığı dili ne kadar yanlışlıkla
reddediyor? Eğitiminde hiç görmediği dillerde ne oluyor?

python src/evaluate_language_gate.py --massive data/raw/massive/1.1/data --udhr <udhr/declaration>
"""

import argparse
import html
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from gate_data import load_gate_data, strip_accents
from language_gate import LENGTH_BINS, LanguageGate, length_bin, normalize
from train_language_gate import REJECTION_BUDGET, train_gate


ROOT = Path(__file__).resolve().parent.parent

# İnsan Hakları Bildirgesi. UDHR_NEW dillerinin hiçbiri denetimin eğitiminde yoktur.
UDHR_SUPPORTED = {"tur": "tr", "eng": "en", "deu_1996": "de", "fra": "fr"}
UDHR_NEW = {
    "crh": "Kırım Tatarcası", "gag": "Gagavuzca", "tuk_latn": "Türkmence",
    "uzn_latn": "Özbekçe", "ltz": "Lüksemburgca", "nds": "Aşağı Almanca",
    "sco": "İskoçça", "oci_1": "Oksitanca", "glg": "Galiçyaca", "ces": "Çekçe",
    "slk": "Slovakça", "hrv": "Hırvatça", "lit": "Litvanca", "est": "Estonca",
    "eus": "Baskça", "gle": "İrlandaca", "mlt": "Maltaca", "epo": "Esperanto",
    "lat": "Latince", "som": "Somalice", "zul": "Zuluca",
}


def wilson(hits, n):
    """%95 Wilson güven aralığı."""
    if n == 0:
        return [None, None]
    z, p = 1.959964, hits / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(center - half), 4), round(float(center + half), 4)]


def rate(mask):
    mask = np.asarray(mask, dtype=bool)
    n, hits = len(mask), int(mask.sum())
    return {"n": n, "rejected": hits, "rate": round(hits / n, 4) if n else None,
            "ci95": wilson(hits, n)}


def by_length(rejected, bins):
    out = {b: rate(rejected[bins == b]) for b in LENGTH_BINS}
    out["1-3"] = rate(rejected[np.isin(bins, ["1", "2-3"])])
    out["all"] = rate(rejected)
    return out


def rejected_by(gate, texts):
    return np.array([not r.accepted for r in gate.check_many(texts)], dtype=bool)


def old_warning(model, texts):
    """Arayüzdeki eski uyarı kuralı: en yüksek olasılık < %60 veya fark < 15 puan."""
    top = np.sort(model.predict_proba(texts), axis=1)[:, ::-1]
    return (top[:, 0] < 0.60) | (top[:, 0] - top[:, 1] < 0.15)


def max_probability_rule(model, dev, texts, bins):
    """Karşılaştırma: aynı yanlış ret bütçesiyle yalnızca ana modelin olasılığı."""
    dev_top = model.predict_proba(dev.text).max(axis=1)
    limits = {b: np.quantile(dev_top[(dev.bin == b).to_numpy()], REJECTION_BUDGET[b])
              for b in LENGTH_BINS}
    return model.predict_proba(texts).max(axis=1) < np.array([limits[b] for b in bins])


def held_out_rejections(df, folds=5):
    """Her dili, o dili eğitimde hiç görmemiş bir denetimle sınar."""
    langs = np.random.default_rng(0).permutation(
        sorted(df.lang[df.latin & ~df.supported].unique()))
    groups = [list(langs[i::folds]) for i in range(folds)]

    def run(group):
        part = df[(df.split == "test") & df.lang.isin(group)]
        gate = train_gate(df, held_out=group)
        return part.assign(rejected=rejected_by(gate, part.text))

    return pd.concat(joblib.Parallel(n_jobs=min(4, folds))(
        joblib.delayed(run)(g) for g in groups))


def read_udhr(folder, code, seed=0):
    """Bildirgenin maddeleri; uzun maddelerden ayrıca 3 ve 6 kelimelik kesitler."""
    page = (Path(folder) / f"{code}.html").read_text(encoding="utf-8")
    rng = np.random.default_rng(seed)
    full, cut3, cut6 = [], [], []
    for _, raw in re.findall(r"<(h1|h2|h3|p|li)\b[^>]*>(.*?)</\1>",
                             page[page.find("<body"):], re.S):
        text = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", raw)).split())
        words = text.split()
        if not normalize(text):
            continue
        full.append(text)
        if len(words) >= 8:
            for size, target in ((3, cut3), (6, cut6)):
                start = int(rng.integers(0, len(words) - size + 1))
                piece = " ".join(words[start:start + size])
                if normalize(piece):
                    target.append(piece)
    # "Madde 1 … Madde 30" gibi başlıklar aynı metnin tekrarıdır; bir kez sayılır.
    return {kind: list({normalize(t): t for t in texts}.values())
            for kind, texts in (("full", full), ("cut6", cut6), ("cut3", cut3))}


def evaluate_udhr(gate, folder):
    out = {}
    for group, codes in (("supported", UDHR_SUPPORTED), ("new_languages", UDHR_NEW)):
        out[group] = {}
        for code, name in codes.items():
            out[group][name] = {kind: rate(rejected_by(gate, texts))
                                for kind, texts in read_udhr(folder, code).items()}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--massive", required=True)
    parser.add_argument("--udhr", help="npm udhr paketindeki declaration klasörü")
    parser.add_argument("--dataset", default=ROOT / "data/processed/short_focused_dataset.csv")
    parser.add_argument("--output", default=ROOT / "reports/language_gate_metrics.json")
    args = parser.parse_args()

    df = load_gate_data(args.massive, args.dataset)
    model = joblib.load(ROOT / "models/language_detector_char.joblib")
    gate = LanguageGate.load(ROOT / "models/language_gate.joblib")
    dev = df[(df.split == "dev") & df.supported]
    test = df[df.split == "test"].copy()
    bins = test.bin.to_numpy()
    test["gate"] = rejected_by(gate, test.text)
    test["old"] = old_warning(model, test.text)
    test["maxp"] = max_probability_rule(model, dev, test.text, bins)
    known, foreign = test[test.supported], test[~test.supported & test.latin]
    other_script = test[~test.supported & ~test.latin]

    report = {"thresholds": gate.thresholds, "rejection_budget_dev": REJECTION_BUDGET,
              "false_rejection": {}, "detection_latin_seen_languages": {}}
    for method in ("gate", "old", "maxp"):
        report["false_rejection"][method] = by_length(known[method].to_numpy(), known.bin.to_numpy())
        report["detection_latin_seen_languages"][method] = by_length(
            foreign[method].to_numpy(), foreign.bin.to_numpy())
    report["false_rejection_by_source"] = {
        s: by_length(g.gate.to_numpy(), g.bin.to_numpy()) for s, g in known.groupby("source")}
    report["false_rejection_by_language"] = {
        s: by_length(g.gate.to_numpy(), g.bin.to_numpy()) for s, g in known.groupby("lang")}
    report["detection_by_language"] = {
        s: by_length(g.gate.to_numpy(), g.bin.to_numpy()) for s, g in foreign.groupby("lang")}
    report["detection_other_scripts"] = by_length(
        other_script.gate.to_numpy(), other_script.bin.to_numpy())

    # Aksansız yazım: yalnızca yazımı gerçekten değişen metinler sayılır.
    report["without_accents"] = {}
    for label, group in (("tr_rejected", known[known.lang == "tr"]),
                         ("de_fr_rejected", known[known.lang.isin(["de", "fr"])]),
                         ("unsupported_rejected", foreign)):
        plain = group.norm.map(strip_accents)
        changed = plain != group.norm
        report["without_accents"][label] = {
            "accented": by_length(group.gate[changed].to_numpy(), group.bin[changed].to_numpy()),
            "plain": by_length(rejected_by(gate, plain[changed]), group.bin[changed].to_numpy())}

    unseen = held_out_rejections(df)
    report["detection_latin_unseen_languages"] = by_length(
        unseen.rejected.to_numpy(), unseen.bin.to_numpy())
    report["detection_unseen_by_language"] = {
        s: by_length(g.rejected.to_numpy(), g.bin.to_numpy()) for s, g in unseen.groupby("lang")}

    # Reddin dört dilli sınıflandırmaya etkisi
    correct = model.predict(known.text) == known.lang.to_numpy()
    report["supported_accuracy"] = {}
    for label, mask in (("1-3", known.bin.isin(["1", "2-3"]).to_numpy()),
                        ("all", np.ones(len(known), bool))):
        kept = mask & ~known.gate.to_numpy()
        report["supported_accuracy"][label] = {
            "without_gate": round(float(correct[mask].mean()), 4),
            "accepted_only": round(float(correct[kept].mean()), 4),
            "errors": int((~correct[mask]).sum()),
            "errors_rejected": int((~correct & mask & known.gate.to_numpy()).sum())}
    if args.udhr:
        report["udhr"] = evaluate_udhr(gate, args.udhr)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Kaydedildi:", args.output)


if __name__ == "__main__":
    main()
