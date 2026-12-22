import json
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gate_data import load_gate_data, strip_accents
from language_gate import LanguageGate, latin_share, length_bin, normalize
from train_language_gate import choose_thresholds


GATE_PATH = Path(__file__).resolve().parent.parent / "models" / "language_gate.joblib"


def test_normalize_ignores_punctuation_digits_and_unicode_form():
    assert normalize("  Où est-ce, 12  L’été?! ") == "où est ce l'été"
    assert normalize(unicodedata.normalize("NFD", "Güneş")) == normalize("güneş")
    assert normalize("İYİ") == "iyi"


def test_strip_accents():
    assert strip_accents("bugün ışık çok güzel, größe où œuvre") == "bugun isik cok guzel, grosse ou oeuvre"


def test_length_bins():
    assert [length_bin("a " * n) for n in (1, 2, 3, 4, 7, 8)] == ["1", "2-3", "2-3", "4-7", "4-7", "8+"]


def test_latin_share():
    assert latin_share("merhaba") == 1
    assert latin_share("привет") == 0
    assert latin_share("") is None


class FakeVectorizer:
    def transform(self, texts):
        return texts


class FakeClassifier:
    classes_ = np.array(["az", "de", "en", "fr", "tr"])

    def predict_proba(self, texts):
        p = {"yakın": 0.5, "uzak": 0.1}
        return np.array([[1 - p[t.split()[0]], 0, 0, 0, p[t.split()[0]]] for t in texts])


def test_check_uses_length_specific_threshold_and_keeps_order():
    gate = LanguageGate(FakeVectorizer(), FakeClassifier(),
                        {"1": 0.05, "2-3": 0.2, "4-7": 0.6, "8+": 0.9})
    results = gate.check_many(["123", "yakın", "привет", "uzak", "uzak metin", "yakın bir metin daha"])
    assert [r.reason for r in results] == ["no_text", "ok", "script", "ok", "language", "language"]


def test_thresholds_respect_rejection_budget():
    scores, bins = np.linspace(0, 1, 1000), np.repeat(["1", "2-3", "4-7", "8+"], 250)
    limits = choose_thresholds(scores, bins)
    assert (scores[bins == "2-3"] < limits["2-3"]).mean() == pytest.approx(0.05, abs=0.005)
    assert (scores[bins == "8+"] < limits["8+"]).mean() == pytest.approx(0.01, abs=0.005)


def test_data_has_no_leak_between_splits_and_no_ambiguous_text(tmp_path):
    def row(utt, split, vote="target"):
        return json.dumps({"utt": utt, "partition": split,
                           "judgments": [{"language_identification": vote}]})
    (tmp_path / "es-ES.jsonl").write_text("\n".join([
        row("hola amigo", "train"), row("Hola, amigo!", "test"),
        row("radio", "test"), row("buenas noches", "test"), row("play", "test", "english")]))
    csv = tmp_path / "own.csv"
    pd.DataFrame({"sentence": ["Radio", "İyi geceler"], "lang": ["de", "tr"],
                  "split": ["train", "test"]}).to_csv(csv, index=False)
    df = load_gate_data(tmp_path, csv)
    assert sorted(df.norm) == ["buenas noches", "hola amigo", "iyi geceler"]


@pytest.mark.skipif(not GATE_PATH.is_file(), reason="models/language_gate.joblib yok")
@pytest.mark.parametrize("text,accepted", [
    ("Bugün hava çok güzel.", True),
    ("How are you today?", True),
    ("Guten Morgen!", True),
    ("Bugun hava cok guzel", True),
    ("Yarin aksam ne yapiyorsun?", True),
    ("Bonjour, comment allez-vous?", True),
    ("Где находится вокзал?", False),
    ("¿Dónde está la biblioteca?", False),
    ("Waar is het station?", False),
    ("Bu həftə hava necə olacaq?", False),
    ("12345", False),
])
def test_trained_gate(text, accepted):
    assert LanguageGate.load(GATE_PATH).check(text).accepted is accepted
