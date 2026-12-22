"""Karakter modelinin test sonuçlarını metin içermeyen bir dosyaya kaydeder.

Veri seti depoda paylaşılmadığı için arayüz, veri dosyası yoksa bu kaydı gösterir.

python src/save_test_results.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix


ROOT = Path(__file__).resolve().parent.parent


def main():
    model = joblib.load(ROOT / "models/language_detector_char.joblib")
    data = pd.read_csv(ROOT / "data/processed/short_focused_dataset.csv")
    test = data[data.split == "test"]
    labels = [str(label) for label in model.classes_]
    predicted = model.predict(test.sentence.str.strip())
    result = {
        "n": len(test),
        "labels": labels,
        "matrix": confusion_matrix(test.lang, predicted, labels=labels).tolist(),
        "report": classification_report(test.lang, predicted, labels=labels, output_dict=True),
    }
    output = ROOT / "reports/test_results.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Kaydedildi:", output)


if __name__ == "__main__":
    main()
