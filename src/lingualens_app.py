"""LinguaLens — dil tespiti, açıklama, test matrisi ve toplu analiz.

Kurulum: Bu dosyayı proje içindeki src/lingualens_app.py olarak kaydedin.
Çalıştırma: python -m streamlit run src/lingualens_app.py
Model: models/language_detector_char.joblib (mevcut eğitilmiş Pipeline)
Desteklenmeyen dil denetimi: models/language_gate.joblib (yoksa uygulama onsuz çalışır)
"""

from pathlib import Path
import json
import random
import hashlib

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, classification_report

from csv_input import SEPARATORS, read_csv
from language_gate import LanguageGate


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "language_detector_char.joblib"
GATE_PATH = PROJECT_ROOT / "models" / "language_gate.joblib"
GATE_METRICS_PATH = PROJECT_ROOT / "reports" / "language_gate_metrics.json"
TEST_RESULTS_PATH = PROJECT_ROOT / "reports" / "test_results.json"
TEST_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "short_focused_dataset.csv"
MAX_CSV_ROWS = 5000
MAX_CSV_BYTES = 5 * 1024 * 1024

LANGUAGES = {
    "tr": "Türkçe",
    "en": "İngilizce",
    "de": "Almanca",
    "fr": "Fransızca",
}

# Bu cümleler yalnızca uygulama demosu içindir; eğitim veya test kaydı değildir.
# Her açılışta 4 dilden üçer farklı örnek gösterilir. "Farklı örnekler"
# düğmesi, son gösterilenleri tekrarlamadan 12 yeni örnek seçer.
EXAMPLE_PLACEHOLDER = "Bir örnek seçin (isteğe bağlı)"
EXAMPLE_BANK = {
    "Türkçe": [
        "Bu sabah otobüsü kaçırdığım için toplantıya geç kaldım.",
        "Akşam yemeği için marketten birkaç malzeme almamız gerekiyor.",
        "Üniversitenin kütüphanesi sınav haftasında daha geç kapanıyor.",
        "Yarınki tren bileti için erken rezervasyon yaptım.",
        "Yeni bilgisayarımın pil ömrünü karşılaştırıyorum.",
        "Bugün laboratuvarda geliştirdiğimiz uygulamayı test edeceğiz.",
        "Gönderdiğiniz dosya başarıyla açıldı mı?",
        "Bu sokakta sessiz bir kitapçı buldum.",
        "Otobüs nereden kalkıyor?",
        "Kargo ne zaman gelir?",
        "Toplantı hangi salonda?",
        "Bu ne kadar sürer?",
    ],
    "İngilizce": [
        "I forgot my umbrella and got caught in the rain.",
        "The software update fixed the issue on my laptop.",
        "Could you tell me where the nearest pharmacy is?",
        "We have postponed the meeting until next Thursday.",
        "The museum offers free entry on the first Sunday.",
        "Please check the attached document before sending it.",
        "I am learning how machine learning models classify text.",
        "The train will arrive at platform three in ten minutes.",
        "Where is the station?",
        "Can you help me?",
        "Please call me tomorrow.",
        "How much does it cost?",
    ],
    "Almanca": [
        "Ich habe meinen Schlüssel heute Morgen zu Hause vergessen.",
        "Der nächste Zug fährt in zehn Minuten ab.",
        "Kannst du mir bitte die Adresse schicken?",
        "Die Bibliothek bleibt während der Prüfungszeit länger geöffnet.",
        "Wir müssen den Bericht bis Freitag fertigstellen.",
        "Das neue Programm funktioniert auf meinem Computer einwandfrei.",
        "Morgen besuche ich meine Großeltern in Hamburg.",
        "Ich möchte ein Ticket für den nächsten Bus kaufen.",
        "Wo ist der Bahnhof?",
        "Hast du kurz Zeit?",
        "Das klingt sehr interessant.",
        "Wie spät ist es?",
    ],
    "Fransızca": [
        "J'ai oublié mon parapluie avant de sortir ce matin.",
        "Le prochain train part dans dix minutes.",
        "Pourriez-vous m'envoyer l'adresse par message ?",
        "La bibliothèque ferme plus tard pendant les examens.",
        "Nous devons terminer le rapport avant vendredi.",
        "Cette application fonctionne correctement sur mon ordinateur.",
        "Demain, je vais rendre visite à mes grands-parents.",
        "Je voudrais réserver une table pour ce soir.",
        "Où se trouve la gare ?",
        "Tu as un moment ?",
        "Quel est le prix ?",
        "À bientôt, mon ami.",
    ],
}
EXAMPLE_ICONS = {"Türkçe": "🇹🇷", "İngilizce": "🇬🇧", "Almanca": "🇩🇪", "Fransızca": "🇫🇷"}


def choose_demo_examples(previous=None):
    """Dört dilden üçer örnek; önceki ekrandaki metinleri tekrar etmez."""
    previous = set(previous or [])
    choices = []
    for language, texts in EXAMPLE_BANK.items():
        available = [t for t in texts if t not in previous]
        if len(available) < 3:
            available = texts
        for sentence in random.sample(available, k=3):
            display = sentence if len(sentence) <= 48 else sentence[:45].rstrip() + "…"
            choices.append((f"{EXAMPLE_ICONS[language]} {language} · {display}", sentence))
    random.shuffle(choices)
    return dict(choices)


st.set_page_config(page_title="LinguaLens | Dil Tespiti", page_icon="💬", layout="wide")


@st.cache_resource(show_spinner="Eğitilmiş model yükleniyor...")
def load_model():
    """Önceden eğitilmiş modeli yalnızca yükler, yeniden eğitmez."""
    return joblib.load(MODEL_PATH)


@st.cache_resource(show_spinner=False)
def load_gate():
    """Desteklenmeyen dil denetimi; dosyası yoksa None."""
    return LanguageGate.load(GATE_PATH) if GATE_PATH.is_file() else None


REJECTION_TEXT = {
    "no_text": "Metinde harf bulunamadı; dili belirlenemez.",
    "script": "Metnin çoğu Latin alfabesiyle yazılmamış. Desteklenen dört dil Latin alfabesi kullanır.",
    "language": (
        "Metin Türkçe, İngilizce, Almanca veya Fransızcaya yeterince benzemiyor. "
        "Başka bir dil, özel isim veya bağlamı az bir ifade olabilir."
    ),
}
STATUS_TEXT = {
    "ok": "Tanındı",
    "no_text": "Harf yok",
    "script": "Tanınmadı: farklı alfabe",
    "language": "Tanınmadı: dört dile benzemiyor",
}


def name_of(label):
    return LANGUAGES.get(str(label), str(label))


def probabilities(model, text):
    """Sınıf olasılıklarını model.classes_ ile doğru sırada eşleştirir."""
    if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
        raise TypeError("Kayıtlı model, predict_proba ve classes_ içermiyor.")
    classes = [str(c) for c in model.classes_]
    probs = np.asarray(model.predict_proba([text])[0], dtype=float)
    if len(classes) != len(probs):
        raise ValueError("Sınıf ve olasılık sayıları uyuşmuyor.")
    order = np.argsort(-probs)
    return classes, probs, order


def explain_margin(model, text, best_i, second_i, top_n=10):
    """En güçlü ve ikinci sınıf arasındaki doğrusal skor farkının TF-IDF katkıları.

    Katkı_j = tfidf_j * (w_best,j - w_second,j)
    Bu ölçü bir olasılık, dilbilgisel kural veya nedensel kanıt değildir.
    """
    if not hasattr(model, "steps") or len(model.steps) < 2:
        return None, "Açıklama için TF-IDF + Logistic Regression Pipeline gereklidir."

    transformer = model[:-1]
    estimator = model.steps[-1][1]
    feature_source = next(
        (step for _, step in reversed(model.steps[:-1]) if hasattr(step, "get_feature_names_out")),
        None,
    )

    if feature_source is None or not hasattr(estimator, "coef_"):
        return None, "Bu modelde özellik adları veya doğrusal katsayılar bulunamadı."

    coef = np.asarray(estimator.coef_)
    if coef.ndim != 2 or coef.shape[0] != len(model.classes_):
        return None, "Sınıflandırıcının katsayı yapısı bu açıklama yöntemiyle uyumlu değil."

    x = transformer.transform([text])
    names = feature_source.get_feature_names_out()

    if not hasattr(x, "getrow"):
        return None, "Beklenen seyrek TF-IDF özellik matrisi elde edilemedi."

    row = x.getrow(0)
    if row.nnz == 0:
        return pd.DataFrame(columns=["N-gram", "Katkı"]), None

    if coef.shape[1] != len(names):
        return None, "Özellik sayısı ve model katsayıları uyuşmuyor."

    ids = row.indices
    weights = row.data
    margin_contributions = weights * (coef[best_i, ids] - coef[second_i, ids])

    positive = np.flatnonzero(margin_contributions > 0)
    top_ids = positive[np.argsort(margin_contributions[positive])[::-1][:top_n]]

    rows = [
        {"N-gram": str(names[ids[i]]).replace(" ", "␠"),
         "Katkı": float(margin_contributions[i])}
        for i in top_ids
    ]
    return pd.DataFrame(rows, columns=["N-gram", "Katkı"]), None




def ambiguity_message(probabilities):
    """Sayısal aralıklar yalnızca UI uyarı sezgisidir; kalibre edilmemiştir."""
    ordered = np.sort(np.asarray(probabilities, dtype=float))[::-1]
    if len(ordered) < 2:
        return None
    top = float(ordered[0])
    gap = float(ordered[0] - ordered[1])
    if gap < 0.15:
        return (
            "**Sınıflar birbirine yakın:** En yüksek iki olasılık arasındaki fark "
            f"yalnızca %{gap * 100:.1f} puan. Daha uzun bir metin girmek "
            "dillerin ayrıştırılmasına yardımcı olabilir."
        )
    if top < 0.60:
        return (
            "**Tahmin belirgin değil:** En yüksek sınıf olasılığı "
            f"%{top * 100:.1f}. Metin kısa, belirsiz veya desteklenen dört "
            "dilin dışında olabilir; bu durum kesin olarak saptanamaz."
        )
    return None


@st.cache_data(show_spinner=False)
def load_test_records(path_str, mtime_ns, file_size):
    """Var olan test kayıtlarını okur. Eğitim, yeni model veya yeni split üretmez."""
    df = pd.read_csv(path_str, usecols=["sentence", "lang", "split"], low_memory=False)
    df["split"] = df["split"].astype(str).str.strip().str.lower()
    df = df.loc[df["split"] == "test", ["sentence", "lang"]].copy()
    df = df.dropna(subset=["sentence", "lang"])
    df["sentence"] = df["sentence"].astype(str).str.strip()
    df["lang"] = df["lang"].astype(str).str.strip().str.lower()
    df = df.loc[df["sentence"].ne("")]
    return df


def build_confusion_results(model, test_df):
    """Kaydedilmiş Character Pipeline kullanarak gerçek test matrisi üretir."""
    labels = [str(label) for label in model.classes_]
    unknown = sorted(set(test_df["lang"]) - set(labels))
    if unknown:
        raise ValueError(f"Modelde olmayan gerçek sınıf kodları: {unknown}")
    if test_df.empty:
        raise ValueError("Test kümesinde geçerli kayıt bulunamadı.")
    y_true = test_df["lang"].to_numpy()
    y_pred = model.predict(test_df["sentence"].tolist())
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    metrics = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    return labels, matrix, metrics


@st.cache_data(show_spinner="Test verisi üzerinde tahminler hesaplanıyor...")
def cached_confusion_results(_model, path_str, mtime_ns, data_size, model_mtime_ns, model_size):
    """Test matrisini yalnızca model/veri dosyası değişince tekrar hesaplar."""
    test_df = load_test_records(path_str, mtime_ns, data_size)
    labels, matrix, report = build_confusion_results(_model, test_df)
    return len(test_df), labels, matrix, report


def predict_csv_rows(model, texts, batch_size=250):
    """CSV satırları için yalnızca var olan modeli kullanır; boş kayıtları atlar."""
    values = pd.Series(texts, dtype="string").fillna("").str.strip()
    labels = [str(label) for label in model.classes_]
    proba = np.full((len(values), len(labels)), np.nan, dtype=float)
    valid_indices = np.flatnonzero(values.ne("").to_numpy(dtype=bool))
    for offset in range(0, len(valid_indices), batch_size):
        indices = valid_indices[offset:offset + batch_size]
        batch = values.iloc[indices].tolist()
        chunk_probs = np.asarray(model.predict_proba(batch), dtype=float)
        if chunk_probs.shape != (len(indices), len(labels)):
            raise ValueError("Model olasılık matrisi beklenen boyutta değil.")
        proba[indices, :] = chunk_probs

    best_indices = np.zeros(len(values), dtype=int)
    if len(valid_indices):
        best_indices[valid_indices] = np.argmax(proba[valid_indices], axis=1)
    predictions = np.full(len(values), "", dtype=object)
    predictions[valid_indices] = np.asarray(labels, dtype=object)[best_indices[valid_indices]]
    return labels, proba, predictions


def excel_safe(value):
    """CSV'nin elektronik tablo yazılımlarında formül olarak çalışmasını önler."""
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def csv_download_bytes(frame):
    safe = frame.copy()
    for col in safe.select_dtypes(include=["object", "string"]).columns:
        safe[col] = safe[col].map(excel_safe)
    return safe.to_csv(index=False).encode("utf-8-sig")

st.title("💬 LinguaLens")
st.caption("Türkçe · İngilizce · Almanca · Fransızca | TF-IDF + Logistic Regression")

try:
    if not MODEL_PATH.is_file():
        st.error(f"Model dosyası bulunamadı: `{MODEL_PATH}`")
        st.info("Mevcut modelinizi yeniden eğitmeden, dosyayı models/ klasörüne yerleştirin.")
        st.stop()
    model = load_model()
    gate = load_gate()
except Exception as exc:
    st.error(f"Model yüklenemedi: {exc}")
    st.stop()


# Streamlit buton callback'i widget'lardan önce çalışır. Bu sayede aynı tıklamada
# başlangıçtaki ortalanmış formdan iki sütunlu sonuç görünümüne geçilebilir.
def analyze_text():
    clean_text = st.session_state.get("lingualens_text", "").strip()
    if not clean_text:
        st.session_state["input_warning"] = True
        st.session_state["analysis_ready"] = False
        return

    st.session_state["analysis_text"] = clean_text
    st.session_state["analysis_ready"] = True
    st.session_state["input_warning"] = False


def select_example():
    """Seçilen örneği girişe koyar ve önceki analiz sonucunu temizler."""
    chosen = st.session_state.get("lingualens_example", EXAMPLE_PLACEHOLDER)
    examples = st.session_state.get("active_example_texts", {})
    if chosen in examples:
        st.session_state["lingualens_text"] = examples[chosen]
        st.session_state["analysis_text"] = ""
        st.session_state["analysis_ready"] = False
        st.session_state["input_warning"] = False


def refresh_examples():
    """Örnek havuzundan yeni seçenekler getirir; kullanıcının metnini korur."""
    last_batch = st.session_state.get("active_example_texts", {})
    st.session_state["active_example_texts"] = choose_demo_examples(last_batch.values())
    st.session_state["lingualens_example"] = EXAMPLE_PLACEHOLDER


def reset_analysis():
    st.session_state["lingualens_text"] = ""
    st.session_state["lingualens_example"] = EXAMPLE_PLACEHOLDER
    st.session_state["analysis_text"] = ""
    st.session_state["analysis_ready"] = False
    st.session_state["input_warning"] = False


if "active_example_texts" not in st.session_state:
    st.session_state["active_example_texts"] = choose_demo_examples()


if "analysis_ready" not in st.session_state:
    st.session_state["analysis_ready"] = False
if "analysis_text" not in st.session_state:
    st.session_state["analysis_text"] = ""
if "input_warning" not in st.session_state:
    st.session_state["input_warning"] = False


tab_predict, tab_performance, tab_batch = st.tabs(["🔎 Dil Tespiti ve Açıklama", "📊 Test Sonuçları", "📁 Toplu CSV Analizi"])

with tab_predict:
    show_results = bool(st.session_state["analysis_ready"])

    # İlk açılışta giriş alanı ortadadır. Tahmin düğmesinden sonra sola geçer;
    # olasılık ve açıklamalar sağ sütunda görünür.
    if show_results:
        input_panel, result_panel = st.columns([0.94, 1.16], gap="large")
    else:
        _, input_panel, _ = st.columns([1, 2.0, 1])
        result_panel = None

    prediction = None
    gate_result = None
    error_message = None
    if show_results:
        analyzed_text = st.session_state["analysis_text"]
        try:
            classes, probs, ranking = probabilities(model, analyzed_text)
            best_i = int(ranking[0])
            second_i = int(ranking[1])
            winner = classes[best_i]
            prediction = (classes, probs, ranking, best_i, second_i, winner)
            gate_result = gate.check(analyzed_text) if gate else None
        except Exception as exc:
            error_message = str(exc)

    with input_panel:
        example_select_col, example_refresh_col = st.columns([3, 1], gap="small")
        with example_select_col:
            st.selectbox(
                "Hazır test örneği",
                options=[EXAMPLE_PLACEHOLDER, *st.session_state["active_example_texts"].keys()],
                key="lingualens_example",
                on_change=select_example,
                help="Dört dil için farklı örnekler seçin veya kendi metninizi yazın.",
            )
        with example_refresh_col:
            st.write(" ")  # Düğmeyi seçim kutusuyla yaklaşık aynı hizaya getirir.
            st.button(
                "🔄 Farklı örnekler",
                width="stretch",
                on_click=refresh_examples,
                help="Dört dilden 12 yeni örnek getirir; önceki örnekleri tekrar etmez.",
            )
        st.text_area(
            "Analiz etmek istediğiniz metin",
            placeholder="Örneğin: Bonjour, comment allez-vous?",
            height=140,
            key="lingualens_text",
        )
        st.caption(
            "Örnekler yalnızca demo amaçlıdır; gerçek test kayıtları değildir. "
            "Tek kelimelik veya bağlamı sınırlı metinlerde tahmin hatalı olabilir."
        )
        st.button(
            "Dili Tespit Et",
            type="primary",
            width="stretch",
            on_click=analyze_text,
        )

        if st.session_state["input_warning"]:
            st.warning("Lütfen bir metin girin.")

        if show_results:
            words = len(analyzed_text.split())
            chars = len(analyzed_text)
            st.caption(f"Analiz edilen metin: {words} kelime · {chars} karakter")

            if st.session_state["lingualens_text"].strip() != analyzed_text:
                st.info("Metni değiştirdiniz. Güncel tahmin için tekrar 'Dili Tespit Et' seçin.")

            if words == 1:
                st.warning(
                    "⚠️ **Bağlam yetersiz.** Tek kelimelik metinlerde dil tespiti "
                    "belirsiz olabilir. Lütfen daha açıklayıcı, birkaç kelimelik "
                    "bir cümle girin. Aşağıdaki sonuç yalnızca model tahminidir."
                )
            elif words <= 3:
                st.warning(
                    "Bu metin kısa (2–3 kelime). Projemizde bu uzunluktaki "
                    "metinlerde test performansı genel test performansından düşüktü. "
                    "Daha açıklayıcı bir cümle, modele daha fazla bağlam sağlayabilir."
                )

            if error_message:
                st.error(f"Tahmin sırasında hata oluştu: {error_message}")
            elif gate_result is not None and not gate_result.accepted:
                st.error("**Bu metnin dilini tanımıyorum.** " + REJECTION_TEXT[gate_result.reason])
            elif prediction is not None:
                st.success(f"Tahmin edilen dil: **{name_of(winner)} ({winner})**")

            st.button(
                "Yeni analiz / Başlangıca dön",
                width="stretch",
                on_click=reset_analysis,
            )

    rejected = gate_result is not None and not gate_result.accepted
    if show_results and result_panel is not None and prediction is not None:
        with result_panel:
            if rejected:
                st.subheader("Neden tanınmadı?")
                if gate_result.score is not None:
                    st.write(
                        f"Yardımcı model, metnin dört dilden birine ait olmasına "
                        f"**{gate_result.score:.3f}** skor verdi. Bu uzunluktaki metinler "
                        f"için kabul eşiği **{gate_result.threshold:.3f}**."
                    )
                    st.caption(
                        "Eşikler doğrulama verisinde seçildi. Skor kalibre edilmiş güven "
                        "değildir; desteklenen dildeki kısa metinler de bazen reddedilir."
                    )
                st.caption(
                    "Aşağıdaki olasılıklar yalnızca dört dil arasındaki karşılaştırmadır; "
                    "metnin bu dillerden birinde olduğunu göstermez."
                )
            st.subheader("Yalnızca dört dil arasındaki karşılaştırma" if rejected
                         else "Dillere göre tahmin olasılıkları")
            for i in ranking:
                probability = float(probs[i])
                st.progress(
                    max(0.0, min(1.0, probability)),
                    text=f"{name_of(classes[i])}: %{probability * 100:.2f}",
                )
            st.caption(
                "Bu değerler modelin sınıf olasılıklarıdır; "
                "kesin doğruluk veya kalibre edilmiş güvenilirlik garantisi değildir."
            )

            top_p = float(probs[best_i])
            gap_p = float(probs[best_i] - probs[second_i])
            if not rejected:
                metric_one, metric_two = st.columns(2)
                metric_one.metric("En yüksek sınıf olasılığı", f"%{top_p * 100:.1f}")
                metric_two.metric("İlk iki sınıf farkı", f"{gap_p * 100:.1f} yüzde puan")
            caution = None if rejected else ambiguity_message(probs)
            if caution:
                st.warning(caution)
            st.caption(
                "Model yalnızca Türkçe, İngilizce, Almanca ve Fransızcayı bilir ve her "
                "metin için bu dörtten birini seçer. "
                + ("Desteklenmeyen dilleri ayrı bir denetim yakalamaya çalışır; tek "
                   "kelimede ve bu dört dile çok yakın dillerde sık yanılır. "
                   if gate else
                   "Desteklenmeyen dil denetimi yüklü olmadığı için başka diller reddedilmez. ") +
                "Uyarı eşikleri (%60 olasılık, 15 yüzde puan fark) deneysel olarak "
                "kalibre edilmiş karar sınırları değildir."
            )

            st.subheader("Dört dil arasında neden bu öne çıktı?" if rejected
                         else "Model bu dili neden seçti?")
            st.write(
                f"Aşağıdaki karakter örüntüleri, **{name_of(winner)}** sınıfının "
                f"**{name_of(classes[second_i])}** sınıfına göre daha yüksek "
                "doğrusal skor elde etmesine katkı sağlıyor."
            )

            try:
                explanation, reason = explain_margin(model, analyzed_text, best_i, second_i)
                if reason:
                    st.info(reason)
                elif explanation.empty:
                    st.info("Bu metinde pozitif katkı veren bilinen karakter n-gramı bulunamadı.")
                else:
                    st.dataframe(
                        explanation.style.format({"Katkı": "{:.4f}"}),
                        hide_index=True,
                        width="stretch",
                    )
                    st.caption("␠ işareti, karakter n-gramı içindeki boşluğu temsil eder.")
            except Exception as exc:
                st.error(f"Açıklama hesaplanırken hata oluştu: {exc}")

            st.info(
                "**Yorumlama:** Bu açıklamalar TF-IDF değerleri ve Logistic Regression "
                "katsayılarından hesaplanır. Dilbilgisel kural veya nedensel açıklama değildir."
            )

with tab_performance:
    st.subheader("Nihai test sonuçları")
    st.caption("Aşağıdaki metrikler, önceden gerçekleştirilmiş testlerden alınmıştır; canlı tahmin skoru değildir.")

    st.table(pd.DataFrame({
        "Model": ["Word N-gram (1–2)", "Character N-gram (2–5)"],
        "Test Macro F1": [0.9965, 0.9983],
        "1–3 kelime Test Macro F1": [0.8741, 0.8793],
    }).set_index("Model"))

    st.subheader("Kısa test metinlerinde dil bazında F1")
    st.table(pd.DataFrame({
        "Dil": ["Almanca", "İngilizce", "Fransızca", "Türkçe"],
        "Word F1": [0.8800, 0.7143, 0.9412, 0.9610],
        "Character F1": [0.8571, 0.6667, 1.0000, 0.9933],
        "Test kayıt sayısı": [14, 8, 9, 74],
    }).set_index("Dil"))

    st.caption(
        "1–3 kelimelik test kümesi toplam 105 örnek içerir ve diller arasında dengesizdir. "
        "Ayrıca Word ve Character modellerinin TF-IDF özellik sınırları farklıdır "
        "(30.000 / 50.000); sonuç farkı yalnızca n-gram türüne bağlanamaz."
    )

    if GATE_METRICS_PATH.is_file():
        st.divider()
        st.subheader("Desteklenmeyen dil denetimi")
        gate_metrics = json.loads(GATE_METRICS_PATH.read_text(encoding="utf-8"))
        gate_rows = {
            "Tanınmayan dili yakalama (eğitimde görülen 25 dil)":
                gate_metrics["detection_latin_seen_languages"]["gate"],
            "Tanınmayan dili yakalama (eğitimde görülmemiş diller)":
                gate_metrics["detection_latin_unseen_languages"],
            "Desteklenen dili yanlışlıkla reddetme":
                gate_metrics["false_rejection"]["gate"],
        }
        lengths = {"1": "1 kelime", "2-3": "2–3 kelime", "4-7": "4–7 kelime", "8+": "8+ kelime"}
        st.table(pd.DataFrame({
            title: {label: f"%{100 * values[key]['rate']:.1f}" for key, label in lengths.items()}
            for title, values in gate_rows.items()
        }).T)
        st.caption(
            "Ayrılmış test verisinde ölçüldü (MASSIVE 1.1 ve projenin test kümesi). "
            "Yalnızca Latin alfabeli diller sayıldı; farklı alfabeler kuralla ayrıldığı için "
            "ortalamayı yapay olarak yükseltirdi. Eğitimde görülmemiş Azericede yakalama "
            f"yalnızca %{100 * gate_metrics['detection_unseen_by_language']['az']['all']['rate']:.0f}."
        )

    st.divider()
    st.subheader("Confusion Matrix · Character modeli")
    st.caption("Satırlar gerçek dili, sütunlar modelin tahminini gösterir.")

    has_test_data = TEST_DATA_PATH.is_file()
    if not has_test_data and not TEST_RESULTS_PATH.is_file():
        st.info("Test verisi ve kayıtlı test sonuçları bulunamadı.")
    else:
        if has_test_data:
            st.caption(
                "`short_focused_dataset.csv` dosyasındaki `split=test` kayıtları üzerinde "
                "yeniden hesaplanır. İlk hesaplama birkaç saniye sürebilir."
            )
            if st.button("Gerçek test matrisini hesapla / yenile", key="compute_confusion"):
                st.session_state["show_confusion_matrix"] = True
        else:
            st.info(
                "Veri seti depoda paylaşılmadığı için önceden hesaplanıp kaydedilmiş "
                "test sonuçları gösteriliyor."
            )
        if not has_test_data or st.session_state.get("show_confusion_matrix", False):
            try:
                if has_test_data:
                    data_stat = TEST_DATA_PATH.stat()
                    model_stat = MODEL_PATH.stat()
                    n_test, test_labels, cm, report = cached_confusion_results(
                        model, str(TEST_DATA_PATH), data_stat.st_mtime_ns,
                        data_stat.st_size, model_stat.st_mtime_ns, model_stat.st_size,
                    )
                else:
                    saved = json.loads(TEST_RESULTS_PATH.read_text(encoding="utf-8"))
                    n_test, test_labels = saved["n"], saved["labels"]
                    cm, report = np.array(saved["matrix"]), saved["report"]
                label_names = [name_of(x) for x in test_labels]
                st.caption(f"Değerlendirilen gerçek test kaydı: **{n_test:,}**")
                display_mode = st.radio(
                    "Matris gösterimi", ["Kayıt sayısı", "Satır yüzdesi"],
                    horizontal=True,
                )
                if display_mode == "Kayıt sayısı":
                    matrix_df = pd.DataFrame(cm, index=label_names, columns=label_names)
                    format_string = "{:d}"
                else:
                    denominators = cm.sum(axis=1, keepdims=True)
                    pct = np.divide(
                        cm.astype(float) * 100,
                        denominators,
                        out=np.zeros_like(cm, dtype=float),
                        where=denominators != 0,
                    )
                    matrix_df = pd.DataFrame(pct, index=label_names, columns=label_names)
                    format_string = "{:.1f}%"
                matrix_df.index.name = "Gerçek dil ↓ / Tahmin →"
                st.dataframe(
                    matrix_df.style.format(format_string).background_gradient(
                        cmap="Blues", axis=None
                    ),
                    width="stretch",
                )
                st.caption(
                    "Ana köşegendeki hücreler doğru tahminleri, köşegen dışındaki "
                    "hücreler yanlış sınıflandırmaları gösterir."
                )
                scores_df = pd.DataFrame([
                    {
                        "Dil": name_of(lang),
                        "Precision": report[lang]["precision"],
                        "Recall": report[lang]["recall"],
                        "F1": report[lang]["f1-score"],
                        "Test örneği": report[lang]["support"],
                    }
                    for lang in test_labels
                ])
                st.dataframe(
                    scores_df.style.format({
                        "Precision": "{:.4f}", "Recall": "{:.4f}",
                        "F1": "{:.4f}", "Test örneği": "{:.0f}",
                    }),
                    hide_index=True,
                    width="stretch",
                )
                st.caption(
                    f"Test Macro F1: **{report['macro avg']['f1-score']:.4f}** · "
                    f"Accuracy: **{report['accuracy']:.4f}**. "
                    "Önceki rapor sonuçlarıyla bir fark varsa test dosyası ve "
                    "model sürümleri karşılaştırılmalıdır."
                )
            except Exception as exc:
                st.error(f"Test verisiyle Confusion Matrix oluşturulamadı: {exc}")


with tab_batch:
    st.subheader("CSV ile toplu dil tespiti")
    st.write(
        "Metin içeren bir CSV yükleyerek her satırın dilini aynı eğitilmiş "
        "Character modeliyle tahmin edebilirsin. Yeni model eğitilmez."
    )
    st.caption(
        f"Sınır: en fazla {MAX_CSV_ROWS:,} satır ve {MAX_CSV_BYTES // (1024 * 1024)} MB. "
        "Boş metinlerin tahmin sütunları boş bırakılır."
    )

    uploaded = st.file_uploader("CSV dosyanı seç", type=["csv"], key="bulk_csv")
    separator = st.selectbox(
        "CSV sütun ayırıcı", ["auto", *SEPARATORS],
        format_func=lambda x: SEPARATORS.get(x, "Otomatik algıla"),
        key="bulk_separator",
    )

    if uploaded is not None:
        if uploaded.size > MAX_CSV_BYTES:
            st.error("Dosya çok büyük. En fazla 5 MB boyutunda CSV yükleyin.")
        else:
            try:
                df_batch, used_separator, encoding = read_csv(
                    uploaded.getvalue(),
                    None if separator == "auto" else separator,
                    max_rows=MAX_CSV_ROWS + 1,
                )
                if len(df_batch) > MAX_CSV_ROWS:
                    st.error(f"En fazla {MAX_CSV_ROWS:,} satır analiz edilebilir.")
                elif df_batch.empty:
                    st.warning("CSV dosyasında işlenecek satır bulunamadı.")
                else:
                    default_names = ["sentence", "text", "metin", "message", "content", "body"]
                    recommended = next(
                        (i for preferred in default_names for i, col in enumerate(df_batch.columns)
                         if col.strip().lower() == preferred),
                        0,
                    )
                    text_column = st.selectbox(
                        "Metin içeren sütun", df_batch.columns.tolist(),
                        index=recommended,
                        key="batch_text_column",
                    )
                    st.caption(
                        f"{len(df_batch):,} satır okundu. Analiz edilecek sütun: `{text_column}` · "
                        f"Ayırıcı: {SEPARATORS.get(used_separator, 'yok (tek sütun)')} · "
                        f"Kodlama: {encoding}"
                    )
                    signature = (
                        uploaded.name, uploaded.size, separator, text_column,
                        hashlib.sha256(uploaded.getvalue()).hexdigest(),
                    )
                    if st.button("CSV'yi analiz et", type="primary", key="batch_analyze"):
                        with st.spinner("Metinler analiz ediliyor..."):
                            labels, prob_matrix, pred_codes = predict_csv_rows(
                                model, df_batch[text_column].tolist()
                            )
                            result = df_batch.copy()
                            result["tahmin_kodu"] = pred_codes
                            result["tahmin_dili"] = [
                                name_of(x) if x else "" for x in pred_codes
                            ]
                            if gate:
                                checks = gate.check_many(df_batch[text_column].tolist())
                                filled = pred_codes != ""
                                result["taninma_durumu"] = [
                                    STATUS_TEXT[c.reason] if ok else ""
                                    for c, ok in zip(checks, filled)
                                ]
                                # Reddedilen satırda dil adı yazılmaz; en yakın aday ayrı durur.
                                result["en_yakin_desteklenen_dil"] = [
                                    "" if c.reason == "no_text" else name
                                    for c, name in zip(checks, result["tahmin_dili"])
                                ]
                                rejected_rows = [ok and not c.accepted
                                                 for c, ok in zip(checks, filled)]
                                result.loc[rejected_rows, "tahmin_kodu"] = "bilinmiyor"
                                result.loc[rejected_rows, "tahmin_dili"] = "Tanınmıyor"
                            for i, lang in enumerate(labels):
                                result[f"olasilik_{lang}"] = np.round(
                                    prob_matrix[:, i], 4
                                )
                            result["kelime_sayisi"] = (
                                df_batch[text_column].str.strip().str.split().str.len()
                            )
                            result["kisa_metin_uyarisi"] = [
                                "Bağlam yetersiz" if n == 1 else
                                "Kısa metin" if 1 < n <= 3 else
                                "Boş metin" if n == 0 else ""
                                for n in result["kelime_sayisi"]
                            ]
                            st.session_state["batch_result"] = result
                            st.session_state["batch_signature"] = signature
                    if (st.session_state.get("batch_signature") == signature
                            and "batch_result" in st.session_state):
                        result = st.session_state["batch_result"]
                        valid = result["tahmin_kodu"].ne("").sum()
                        unknown_rows = result["tahmin_kodu"].eq("bilinmiyor").sum()
                        st.success(
                            f"{valid - unknown_rows:,} metnin dili tahmin edildi; "
                            f"{unknown_rows:,} metnin dili tanınmadı; "
                            f"{len(result) - valid:,} boş metin atlandı."
                        )
                        st.dataframe(result.head(30), hide_index=True,
                                     width="stretch")
                        st.download_button(
                            "📥 Sonuçları CSV olarak indir",
                            data=csv_download_bytes(result),
                            file_name="lingualens_toplu_sonuclar.csv",
                            mime="text/csv",
                            width="stretch",
                        )
                        st.caption(
                            "Olasılıklar 0–1 aralığındadır, kalibre edilmiş güven "
                            "değeri değildir. "
                            + ("Desteklenmeyen dil denetimi hata yapabilir; "
                               "en çok tek kelimelik metinlerde yanılır." if gate else
                               "Desteklenmeyen dil denetimi yüklü değil.")
                        )
            except Exception as exc:
                st.error(f"CSV okunamadı veya analiz edilemedi: {exc}")
