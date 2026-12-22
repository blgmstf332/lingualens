"""Metin uzunluğunun dil tespiti başarısına etkisini ölçer.

Üç ölçüm yapılır ve birbirine karıştırılmaz:

  kontrollu : Test kümesindeki 8+ kelimelik cümlelerden kesilen k kelimelik
              parçalar. Her uzunlukta aynı cümleler kullanıldığı için yalnızca
              uzunluğun etkisini gösterir. Parçalar doğal kısa metin değildir.
  test      : Projenin test kümesindeki metinlerin kendi uzunlukları.
  massive   : Amazon MASSIVE 1.1 test bölümü (isteğe bağlı, farklı dağılım).

Karakter modeli yeniden eğitilmez, kayıtlı dosya kullanılır. Sözcük modeli
kayıtlı değilse train_baseline.py ile aynı ayarlarla eğitilip kaydedilir.

Kullanım:
  python src/length_experiment.py [--massive 1.1/data klasörünün yolu]
"""
import argparse
import json
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "short_focused_dataset.csv"
CHAR_PATH = BASE_DIR / "models" / "language_detector_char.joblib"
WORD_PATH = BASE_DIR / "models" / "language_detector_word.joblib"
OUT_DIR = BASE_DIR / "reports" / "length_experiment"

LANGS = ["de", "en", "fr", "tr"]
MASSIVE_FILES = {"de": "de-DE", "en": "en-US", "fr": "fr-FR", "tr": "tr-TR"}
MODELS = ["char", "word"]
SEED = 42
BOOTSTRAPS = 2000
MAX_WORDS = 8            # kontrollü deneydeki en uzun parça
WINDOWS_PER_SENTENCE = 10
MIN_CLASS_FOR_F1 = 10    # daha küçük sınıf varsa Macro-F1 raporlanmaz


def normalize_text(text):
    text = unicodedata.normalize("NFC", str(text)).casefold()
    return " ".join(text.split())


def load_word_model(train):
    """Kayıtlı sözcük modelini yükler, yoksa aynı ayarlarla eğitir."""
    if WORD_PATH.is_file():
        return joblib.load(WORD_PATH)
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2),
            token_pattern=r"(?u)\b\w+\b", min_df=2, max_features=30000)),
        ("classifier", LogisticRegression(max_iter=300)),
    ])
    model.fit(train["sentence"], train["lang"])
    joblib.dump(model, WORD_PATH)
    return model


def add_predictions(df, models):
    for name, model in models.items():
        df[name] = model.predict(df["sentence"])
    # Sözcük modelinin hiçbir özelliğini tanımadığı metinler
    df["word_unknown"] = (
        models["word"][0].transform(df["sentence"]).getnnz(axis=1) == 0
    )
    return df


# --- İstatistik ---------------------------------------------------------

def macro_f1(conf):
    """(..., 4, 4) karışıklık matrislerinden Macro-F1."""
    tp = np.einsum("...ii->...i", conf)
    total = conf.sum(-1) + conf.sum(-2)
    return np.divide(2 * tp, total, out=np.zeros_like(tp), where=total > 0).mean(-1)


def accuracy(conf):
    return np.einsum("...ii->...", conf) / conf.sum((-1, -2))


def cluster_confusions(df, column):
    """Her kaynak cümle için bir karışıklık matrisi: (cümle, 4, 4)."""
    clusters, idx = np.unique(df["cluster"], return_inverse=True)
    conf = np.zeros((len(clusters), 4, 4))
    y = df["lang"].map(LANGS.index).to_numpy()
    p = df[column].map(LANGS.index).to_numpy()
    np.add.at(conf, (idx, y, p), 1)
    return conf


def bootstrap(df, rng):
    """Dil içinde, cümle bazında eşleştirilmiş bootstrap.

    Aynı cümleden gelen parçalar birlikte seçilir; iki model her tekrarda
    aynı cümleler üzerinde karşılaştırılır.
    """
    conf = {m: cluster_confusions(df, m) for m in MODELS}
    lang_of = conf["char"].sum(2).argmax(1)
    boots = {m: np.zeros((BOOTSTRAPS, 4, 4)) for m in MODELS}
    for lang in range(4):
        members = np.flatnonzero(lang_of == lang)
        if not len(members):
            continue
        weights = rng.multinomial(
            len(members), np.full(len(members), 1 / len(members)), BOOTSTRAPS)
        for m in MODELS:
            flat = conf[m][members].reshape(len(members), 16)
            boots[m] += (weights @ flat).reshape(BOOTSTRAPS, 4, 4)
    return {m: conf[m].sum(0) for m in MODELS}, boots


def summarize(df, dataset, group, rng):
    conf, boots = bootstrap(df, rng)
    clustered = df["cluster"].duplicated().any()
    counts = df["lang"].value_counts().reindex(LANGS, fill_value=0)
    row = {"dataset": dataset, "group": group, "n": len(df),
           "n_sentences": df["cluster"].nunique(),
           **{f"n_{lang}": counts[lang] for lang in LANGS},
           "word_unknown_rate": df["word_unknown"].mean()}
    f1_ok = counts.min() >= MIN_CLASS_FOR_F1

    for m in MODELS:
        correct = int((df[m] == df["lang"]).sum())
        row[f"{m}_acc"] = correct / len(df)
        if clustered:
            lo, hi = np.percentile(accuracy(boots[m]), [2.5, 97.5])
        else:
            ci = binomtest(correct, len(df)).proportion_ci(method="wilson")
            lo, hi = ci.low, ci.high
        row[f"{m}_acc_lo"], row[f"{m}_acc_hi"] = lo, hi
        if f1_ok:
            row[f"{m}_f1"] = macro_f1(conf[m])
            row[f"{m}_f1_lo"], row[f"{m}_f1_hi"] = np.percentile(
                macro_f1(boots[m]), [2.5, 97.5])
        for i, lang in enumerate(LANGS):
            if counts[lang]:
                row[f"{m}_recall_{lang}"] = conf[m][i, i] / counts[lang]
                if counts[lang] >= MIN_CLASS_FOR_F1:
                    r = boots[m][:, i, i] / boots[m][:, i].sum(1)
                    (row[f"{m}_recall_{lang}_lo"],
                     row[f"{m}_recall_{lang}_hi"]) = np.percentile(r, [2.5, 97.5])
    if f1_ok:
        row["f1_diff"] = row["char_f1"] - row["word_f1"]
        row["f1_diff_lo"], row["f1_diff_hi"] = np.percentile(
            macro_f1(boots["char"]) - macro_f1(boots["word"]), [2.5, 97.5])
    if not clustered:  # McNemar bağımsız gözlem ister
        c, w = df["char"] == df["lang"], df["word"] == df["lang"]
        only_c, only_w = int((c & ~w).sum()), int((~c & w).sum())
        row["only_char"], row["only_word"] = only_c, only_w
        row["mcnemar_p"] = (
            binomtest(only_c, only_c + only_w).pvalue if only_c + only_w else 1.0)
    return row


def holm(p):
    """Holm-Bonferroni düzeltmesi."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1)
    return out


# --- Veri ---------------------------------------------------------------

def controlled_windows(test, rng):
    """8+ kelimelik test cümlelerinden 1..8 kelimelik rastgele parçalar."""
    words = test["sentence"].map(
        lambda s: [w for w in s.split() if any(c.isalpha() for c in w)])
    pool = test.assign(words=words)[words.str.len() >= MAX_WORDS]
    size = pool["lang"].value_counts().min()
    pool = pool.groupby("lang").sample(n=size, random_state=SEED)
    rows = []
    for cluster, (lang, ws) in enumerate(zip(pool["lang"], pool["words"])):
        for k in range(1, MAX_WORDS + 1):
            for start in rng.integers(0, len(ws) - k + 1, WINDOWS_PER_SENTENCE):
                rows.append((cluster, lang, k, " ".join(ws[start:start + k])))
    return pd.DataFrame(rows, columns=["cluster", "lang", "k", "sentence"])


def load_massive(folder, all_project_texts):
    rows = []
    for lang, name in MASSIVE_FILES.items():
        with open(Path(folder) / f"{name}.jsonl", encoding="utf-8") as f:
            for record in map(json.loads, f):
                if record["partition"] == "test":
                    rows.append((normalize_text(record["utt"]), lang))
    df = pd.DataFrame(rows, columns=["sentence", "lang"])
    ambiguous = df.groupby("sentence")["lang"].transform("nunique") > 1
    print("MASSIVE: birden çok dilde aynı olduğu için çıkarılan kayıt:",
          int(ambiguous.sum()))
    df = df[~ambiguous].drop_duplicates("sentence")
    seen = df["sentence"].isin(all_project_texts)
    print("MASSIVE: proje verisinde de geçtiği için çıkarılan kayıt:", int(seen.sum()))
    return df[~seen].reset_index(drop=True)


def natural_groups(df):
    n = df["sentence"].str.split().str.len()
    return [("1", n == 1), ("2", n == 2), ("3", n == 3), ("1-3", n <= 3),
            ("4-5", n.between(4, 5)), ("6-7", n.between(6, 7)),
            ("8+", n >= 8), ("tümü", n >= 1)]


# --- Grafik -------------------------------------------------------------

def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    ink, muted, grid = "#191919", "#666666", "#e7e7e7"
    style = {"char": ("#257de0", "o", "Karakter N-gramı"),
             "word": ("#f47230", "s", "Sözcük N-gramı")}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.edgecolor": "#c2c2c2", "xtick.color": muted,
                         "ytick.color": muted, "text.color": ink})

    def draw(ax, d, metric, labels=()):
        x = np.arange(len(d))
        for m in MODELS:
            color, marker, name = style[m]
            ax.fill_between(x, d[f"{m}_{metric}_lo"], d[f"{m}_{metric}_hi"],
                            color=color, alpha=.18, lw=0)
            ax.plot(x, d[f"{m}_{metric}"], color=color, lw=2, marker=marker,
                    ms=7, mec="white", mew=1.2, label=name)
            other = MODELS[1 - MODELS.index(m)]
            for i in labels:  # etiketler çizgilerin üstüne binmesin
                v = d[f"{m}_{metric}"].iloc[i]
                gap = v - d[f"{other}_{metric}"].iloc[i]
                above = gap >= 0 and (i > 0 or gap < .15)
                ax.annotate("%" + f"{v * 100:.1f}".replace(".", ","), (x[i], v),
                            xytext=(0, 8) if above else (14 if i else 4, -17),
                            textcoords="offset points", fontsize=9, ha="center")
        ax.set_xticks(x, d["group"])
        ax.set_xlim(-.6, len(d) - .6)
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0, symbol=""))
        ax.grid(axis="y", color=grid, lw=.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)

    panels = [("kontrollu", "Aynı test cümlelerinden kesilen parçalar")]
    if (results["dataset"] == "massive").any():
        panels.append(("massive", "MASSIVE: kendi hâliyle kısa komutlar"))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 4.6),
                             sharey=True, squeeze=False)
    for ax, (dataset, title) in zip(axes[0], panels):
        d = results[(results["dataset"] == dataset)
                    & ~results["group"].isin(["1-3", "tümü"])]
        draw(ax, d, "f1", labels=(0, 2))
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("Kelime sayısı", color=muted)
    axes[0, 0].set_ylabel("Macro-F1 (%)", color=muted)
    axes[0, 0].set_ylim(.3, 1.04)
    axes[0, 0].legend(frameon=False, loc="lower right")
    fig.text(.01, .01, "Gölgeli alan: %95 bootstrap güven aralığı. "
             "Dikey eksen %30'dan başlar.", fontsize=8.5, color=muted)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(OUT_DIR / "uzunluk_macro_f1.png", dpi=200)
    plt.close(fig)

    names = {"tr": "Türkçe", "en": "İngilizce", "de": "Almanca", "fr": "Fransızca"}
    d = results[results["dataset"] == "kontrollu"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.8), sharey=True)
    for ax, lang in zip(axes, names):
        draw(ax, d, f"recall_{lang}", labels=(0,))
        ax.set_title(names[lang], fontsize=11, loc="left")
        ax.set_xlabel("Kelime sayısı", color=muted)
    axes[0].set_ylabel("Duyarlılık / recall (%)", color=muted)
    axes[0].set_ylim(.4, 1.06)
    axes[-1].legend(frameon=False, loc="lower right", fontsize=9)
    fig.text(.01, .01, "Test cümlelerinden kesilen parçalar. Gölgeli alan: %95 "
             "bootstrap güven aralığı. Dikey eksen %40'tan başlar.",
             fontsize=8.5, color=muted)
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(OUT_DIR / "uzunluk_dil_bazinda.png", dpi=200)
    plt.close(fig)


# --- Ana akış -----------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--massive", help="MASSIVE 1.1 data klasörü")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    df = pd.read_csv(DATA_PATH)
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"].reset_index(drop=True)
    models = {"char": joblib.load(CHAR_PATH), "word": load_word_model(train)}

    windows = add_predictions(controlled_windows(test, rng), models)
    rows = [summarize(g, "kontrollu", str(k), rng) for k, g in windows.groupby("k")]

    natural = {"test": test}
    if args.massive:
        natural["massive"] = load_massive(
            args.massive, set(df["sentence"].map(normalize_text)))
    for name, data in natural.items():
        data = add_predictions(
            data[["sentence", "lang"]].assign(cluster=np.arange(len(data))), models)
        natural[name] = data
        rows += [summarize(data[mask], name, group, rng)
                 for group, mask in natural_groups(data)]

    results = pd.DataFrame(rows)
    # Çoklu karşılaştırma: ayrık uzunluk gruplarında Holm düzeltmesi
    for name in natural:
        mask = (results["dataset"] == name) & ~results["group"].isin(["1-3", "tümü"])
        results.loc[mask, "mcnemar_p_holm"] = holm(results.loc[mask, "mcnemar_p"])
    results.to_csv(OUT_DIR / "sonuclar.csv", index=False, float_format="%.6g")
    windows.to_csv(OUT_DIR / "kontrollu_tahminler.csv.gz", index=False)
    plot(results)

    columns = ["dataset", "group", "n", "n_de", "n_en", "n_fr", "n_tr",
               "char_acc", "word_acc", "char_f1", "char_f1_lo", "char_f1_hi",
               "word_f1", "word_f1_lo", "word_f1_hi", "f1_diff_lo", "f1_diff_hi",
               "word_unknown_rate", "mcnemar_p", "mcnemar_p_holm"]
    print(results[columns].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
