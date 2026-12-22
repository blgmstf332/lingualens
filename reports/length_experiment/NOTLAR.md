# Metin uzunluğu deneyi: yöntem ve bulgular

Betik: `src/length_experiment.py` (tohum 42). Bütün sayılar: `sonuclar.csv`.

## Yöntem
- **Karakter modeli** kayıtlı dosyadır, yeniden eğitilmedi. **Sözcük modelinin** kayıtlı dosyası yoktu; `train_baseline.py` ile aynı ayarlarla eğitildi ve raporlanan test Macro-F1 değerini (0,9965) aynen verdi.
- **Kontrollü ölçüm:** Test kümesinde 8+ kelimesi olan cümlelerden dil başına 528 (toplam 2.112) cümle seçildi. Her cümleden 1–8 kelimelik, uzunluk başına 10 rastgele ardışık parça kesildi. Bütün uzunluklarda aynı cümleler kullanıldığı için fark uzunluktan gelir.
- **MASSIVE 1.1 test bölümü:** 11.774 sesli asistan komutu. Birden çok dilde aynı yazılan 31 kayıt ve tekrarlar çıkarıldı. Metinler küçük harfli ve noktalamasızdır; proje testiyle birleştirilmedi.
- **Güven aralığı:** %95 bootstrap, 2.000 tekrar, dil içinde ve cümle bazında. Doğal metinlerde accuracy için Wilson aralığı. Model karşılaştırması: kesin McNemar, uzunluk grupları için Holm düzeltmesi.

## Macro-F1 [%95 GA]
| Kelime | Kontrollü, karakter | Kontrollü, sözcük | MASSIVE, karakter | MASSIVE, sözcük |
|---|---|---|---|---|
| 1 | 0,869 [0,863–0,875] | 0,665 [0,657–0,673] | 0,807 [0,740–0,875] | 0,431 [0,334–0,520] |
| 2 | 0,961 [0,957–0,965] | 0,865 [0,858–0,871] | 0,872 [0,839–0,903] | 0,618 [0,568–0,660] |
| 3 | 0,984 [0,981–0,987] | 0,953 [0,948–0,957] | 0,944 [0,928–0,959] | 0,894 [0,874–0,913] |
| 8 (MASSIVE: 8+) | 0,999 [0,998–1,000] | 1,000 [1,000–1,000] | 0,997 [0,996–0,999] | 0,993 [0,990–0,995] |

MASSIVE'de n: 1 kelime 122, 2 kelime 500, 3 kelime 1.013, 8+ kelime 3.715.

## Bulgular
1. Karakter modelinin üstünlüğü kısa metinde büyüktür ve uzunlukla kapanır. Kontrollü ölçümde 6 kelimede fark anlamlı değildir; 7–8 kelimede sözcük modeli çok küçük farkla (yaklaşık 0,1–0,2 puan) öndedir.
2. Sözcük modeli tek kelimelik parçaların %24'ünde hiçbir özellik bulamaz ve bunların hepsine Türkçe der. Bu yüzden tek kelimede Türkçe recall değerinin %97,6 olması gerçek başarı değildir; Almanca, İngilizce ve Fransızca metinlerin %40–45'i de Türkçe sayılır. Karakter modeli aynı parçalarda %80,7 doğrudur.
3. Karakter modelinin tek kelimedeki sık hataları birden çok dilde bulunan kısa sözcüklerdir: in, de, a, an, des, en. Bunların bir bölümü bağlam olmadan insan için de belirsizdir.
4. 7–8 kelimede kalan karakter modeli hataları çoğunlukla yabancı özel ad içeren cümlelerdir (Honolulu City Council, Mitsubishi Electric).

## Sınırlılıklar
- Kesilen parçalar doğal kısa metin değildir.
- Projenin kendi testinde 1, 2 ve 3 kelimelik yalnızca 10, 33 ve 62 metin vardır; tek kelimeliklerin 8'i Türkçe, 2'si İngilizcedir. Bu gruplarda modeller arasında anlamlı fark gösterilemedi ve kelime kelime Macro-F1 verilmedi.
- Tek kelimelik parçaların %2,3'ü eğitimde ayrı bir metin olarak da geçer. Çıkarıldığında accuracy değişmez (karakter 0,868; sözcük 0,652'den 0,646'ya).
- Aralıklar tek bir eğitilmiş modele aittir; yeniden eğitim belirsizliğini içermez.
- Bu ölçümler model seçimi veya ayarı için kullanılmadı.

## Kaynak
FitzGerald ve ark. (2022), *MASSIVE: A 1M-Example Multilingual Natural Language Understanding Dataset with 51 Typologically-Diverse Languages*, arXiv:2204.08582. Lisans CC BY 4.0.
