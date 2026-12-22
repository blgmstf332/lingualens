"""Desteklenmeyen dil denetiminin verisi: MASSIVE 1.1 + projenin kendi veri seti.

MASSIVE 1.1 (CC BY 4.0) şu adresten indirilip açılır:
https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz
"""

import json
import unicodedata
from pathlib import Path

import pandas as pd

from language_gate import SUPPORTED, latin_share, length_bin, normalize


# NFD ile ayrışmayan harflerin aksansız klavyedeki karşılığı
_PLAIN_LETTERS = str.maketrans({
    "ı": "i", "ə": "e", "ß": "ss", "œ": "oe", "æ": "ae", "ø": "o",
    "đ": "d", "ð": "d", "ł": "l", "þ": "th"})


def strip_accents(normalized):
    """"bugün hava çok güzel" -> "bugun hava cok guzel" (küçük harfli metin bekler)."""
    decomposed = unicodedata.normalize("NFD", normalized.translate(_PLAIN_LETTERS))
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _read_massive(massive_dir):
    rows = []
    for path in sorted(Path(massive_dir).glob("*.jsonl")):
        lang = path.stem if path.stem.startswith("zh") else path.stem[:2]
        with path.open(encoding="utf-8") as lines:
            for record in map(json.loads, lines):
                votes = [j["language_identification"] for j in record.get("judgments", [])
                         if "language_identification" in j]
                # Denetçilerin çoğunluğu "hedef dilde" demediyse etiket şüphelidir.
                if votes and 2 * sum(v == "target" for v in votes) <= len(votes):
                    continue
                rows.append((record["utt"].strip(), lang, record["partition"], "massive"))
    if not rows:
        raise FileNotFoundError(f"MASSIVE .jsonl dosyaları bulunamadı: {massive_dir}")
    return rows


def load_gate_data(massive_dir, dataset_csv):
    own = pd.read_csv(dataset_csv)
    rows = _read_massive(massive_dir) + list(
        zip(own.sentence.str.strip(), own.lang, own.split, ["common_voice"] * len(own)))
    df = pd.DataFrame(rows, columns=["text", "lang", "split", "source"])
    df["norm"] = df.text.map(normalize)
    df = df[df.norm != ""].copy()
    df["supported"] = df.lang.isin(SUPPORTED)

    # Hem desteklenen hem desteklenmeyen dilde aynen geçen metnin doğru cevabı yoktur.
    df = df[df.groupby("norm").supported.transform("nunique") == 1]
    df = df.drop_duplicates(["norm", "lang", "split"])

    # Eğitimde görülen metin doğrulamada, ikisinde görülen metin testte kullanılmaz.
    train = set(df.norm[df.split == "train"])
    dev = set(df.norm[df.split == "dev"])
    leaked = (((df.split == "dev") & df.norm.isin(train))
              | ((df.split == "test") & (df.norm.isin(train) | df.norm.isin(dev))))
    df = df[~leaked].copy()

    df["bin"] = df.text.map(length_bin)
    share = df.norm.map(latin_share).astype(float)
    df["latin"] = share.groupby(df.lang).transform("mean") > 0.5
    return df.reset_index(drop=True)
