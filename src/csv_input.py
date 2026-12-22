"""Yüklenen CSV dosyasını okur: karakter kodlamasını ve sütun ayırıcısını algılar."""

import codecs
import csv
import io

import pandas as pd


SEPARATORS = {",": "Virgül (,)", ";": "Noktalı virgül (;)", "\t": "Sekme (Tab)"}
# Tek sütunlu dosyada metnin içindeki virgül sütun ayırmamalı; bu karakter metinde geçmez.
SINGLE_COLUMN = "\x1f"


def decode_csv(data):
    """(metin, kodlama) döndürür. UTF-8 değilse Türkçe Windows kodlaması denenir.

    Windows-1254, Almanca ve Fransızca harflerde Windows-1252 ile aynıdır.
    """
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16"), "UTF-16"
    try:
        return data.decode("utf-8-sig"), "UTF-8"
    except UnicodeDecodeError:
        pass
    try:
        return data.decode("cp1254"), "Windows-1254"
    except UnicodeDecodeError:
        raise ValueError(
            "Dosyanın karakter kodlaması tanınmadı. Excel'de "
            "'CSV UTF-8' olarak kaydedip yeniden yükleyin."
        ) from None


def detect_separator(text):
    """Başlık satırını en çok sütuna bölen ayırıcı; hiçbiri bölmüyorsa None."""
    header = next((line for line in text.splitlines() if line.strip()), "")
    counts = {sep: len(next(csv.reader([header], delimiter=sep))) for sep in SEPARATORS}
    best = max(counts, key=counts.get)
    return best if counts[best] > 1 else None


def read_csv(data, separator=None, max_rows=None):
    """(tablo, kullanılan ayırıcı, kodlama) döndürür; separator=None ise algılar."""
    text, encoding = decode_csv(data)
    if not text.strip():
        raise ValueError("CSV dosyası boş.")
    detected = detect_separator(text)
    if separator is None:
        separator = detected
    elif detected and separator not in text.lstrip().splitlines()[0]:
        raise ValueError(
            f"Seçilen ayırıcı başlık satırında yok; dosya {SEPARATORS[detected]} ile "
            "ayrılmış görünüyor. 'Otomatik algıla' seçeneğini kullanın."
        )
    malformed = (
        "Bazı satırların sütun yapısı bozuk. Metnin içinde ayırıcı geçiyorsa "
        "metni çift tırnak içine alın ve açılan her tırnağı kapatın."
    )
    try:
        frame = pd.read_csv(
            io.StringIO(text), sep=separator or SINGLE_COLUMN, dtype=str,
            keep_default_na=False, nrows=max_rows,
        )
    except pd.errors.ParserError as exc:
        raise ValueError(f"{malformed} (Ayrıntı: {exc})") from exc
    # İlk satırda başlıktan fazla sütun varsa pandas ilk sütunu sessizce indekse taşır.
    if not isinstance(frame.index, pd.RangeIndex):
        raise ValueError(malformed)
    return frame, separator, encoding
