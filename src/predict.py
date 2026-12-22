
from pathlib import Path
import joblib

from language_gate import LanguageGate


# 1. Kaydedilen modelin konumu
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR / "models" / "language_detector_char.joblib"
)

# 2. Dil kodlarını Türkçe isimlere dönüştür
LANGUAGE_NAMES = {
    "tr": "Türkçe",
    "en": "İngilizce",
    "de": "Almanca",
    "fr": "Fransızca"
}

# 3. Model dosyası mevcut mu?
if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Model bulunamadı: {MODEL_PATH}"
    )

# 4. Eğitilmiş modeli yükle
model = joblib.load(MODEL_PATH)

# Desteklenmeyen dil denetimi (dosyası yoksa atlanır)
GATE_PATH = BASE_DIR / "models" / "language_gate.joblib"
gate = LanguageGate.load(GATE_PATH) if GATE_PATH.is_file() else None

print("Dil tespit modeli yüklendi.")
print("Desteklenen diller: Türkçe, İngilizce, Almanca, Fransızca")

# 5. Kullanıcıdan metin al
while True:
    text = input("\nMetin giriniz (çıkış için q): ").strip()

    if text.lower() == "q":
        print("Program sonlandırıldı.")
        break

    if not text:
        print("Lütfen boş olmayan bir metin giriniz.")
        continue

    # 6. Dil tahmini yap
    predicted_code = model.predict([text])[0]

    language = LANGUAGE_NAMES.get(
        predicted_code,
        predicted_code
    )

    if gate is not None and not gate.check(text).accepted:
        print(f"Bu metnin dilini tanımıyorum. (Dört dil içinde en yakını: {language})")
        continue

    print(f"Tahmin edilen dil: {language} ({predicted_code})")
