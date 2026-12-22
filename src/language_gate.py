"""Desteklenmeyen dil denetimi: metin TR/EN/DE/FR dışında mı?

Dört dilli ana modeli değiştirmez; ondan önce çalışan ayrı bir denetimdir.

1. Metinde harf yoksa          -> "no_text"
2. Harflerin çoğu Latin değilse -> "script"   (kural, model gerekmez)
3. Yardımcı modelin dört dile verdiği toplam olasılık, metin uzunluğuna göre
   seçilmiş eşiğin altındaysa   -> "language"

Eşikler doğrulama verisinde seçilir (bkz. train_language_gate.py). Döndürülen
skor kalibre edilmiş güven değildir.
"""

from dataclasses import dataclass
import unicodedata

import joblib
import numpy as np


SUPPORTED = ("de", "en", "fr", "tr")
LENGTH_BINS = ("1", "2-3", "4-7", "8+")


@dataclass(frozen=True)
class GateResult:
    accepted: bool
    reason: str  # "ok", "no_text", "script" veya "language"
    score: float | None = None  # yalnızca yardımcı model çalıştıysa
    threshold: float | None = None


class _LetterTable(dict):
    """str.translate tablosu: harf ve birleşen işaretler dışındakiler boşluk olur."""

    def __missing__(self, code):
        char = chr(code)
        keep = unicodedata.category(char)[0] in "LM"
        self[code] = char if keep else " "
        return self[code]


_LETTERS = _LetterTable({ord("'"): "'", ord("’"): "'"})


def normalize(text):
    """NFC, küçük harf; rakam ve noktalama atılır.

    Noktalama bilerek atılır: eğitimdeki bir kaynakta var, diğerinde yok. Kalsaydı
    yardımcı model dili değil veri kaynağını öğrenebilirdi.
    """
    text = unicodedata.normalize("NFC", str(text)).replace("İ", "i").lower()
    return " ".join(unicodedata.normalize("NFC", text).translate(_LETTERS).split())


def latin_share(normalized):
    """Harfler içinde Latin alfabesinin payı; harf yoksa None."""
    letters = [c for c in normalized if c.isalpha()]
    if not letters:
        return None
    return sum("LATIN" in unicodedata.name(c, "") for c in letters) / len(letters)


def length_bin(text):
    n = len(str(text).split())
    return "1" if n <= 1 else "2-3" if n <= 3 else "4-7" if n <= 7 else "8+"


class LanguageGate:
    def __init__(self, vectorizer, classifier, thresholds):
        self.vectorizer = vectorizer
        self.classifier = classifier
        self.thresholds = dict(thresholds)
        self._supported = np.isin(classifier.classes_, SUPPORTED)

    @classmethod
    def load(cls, path):
        data = joblib.load(path)
        return cls(data["vectorizer"], data["classifier"], data["thresholds"])

    def scores(self, normalized_texts):
        """Dört desteklenen dile verilen toplam olasılık."""
        proba = self.classifier.predict_proba(self.vectorizer.transform(normalized_texts))
        return proba[:, self._supported].sum(axis=1, dtype=float)

    def check_many(self, texts):
        texts = list(texts)
        results = [None] * len(texts)
        pending = []
        for i, text in enumerate(texts):
            norm = normalize(text)
            share = latin_share(norm)
            if share is None:
                results[i] = GateResult(False, "no_text")
            elif share <= 0.5:
                results[i] = GateResult(False, "script")
            else:
                pending.append((i, norm))
        if pending:
            for (i, _), score in zip(pending, self.scores([n for _, n in pending])):
                limit = self.thresholds[length_bin(texts[i])]
                ok = bool(score >= limit)
                results[i] = GateResult(ok, "ok" if ok else "language", float(score), limit)
        return results

    def check(self, text):
        return self.check_many([text])[0]
