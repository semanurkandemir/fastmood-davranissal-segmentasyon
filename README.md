# fastmood-davranissal-segmentasyon

FastMood — üniversite öğrencileri için bağlam-duyarlı yemek öneri ve davranışsal segmentasyon sistemi.
**Aşama 1:** öğrencileri 4 davranış vektörü üzerinden gözetimsiz olarak K = 4 gruba ayırmak.

## İçerik

| Dosya | Görev |
|---|---|
| `fm_data.py` | Supabase'ten ham kayıtları çeker, 71 sütunlu uzun (oturum × 5 senaryo) formata dönüştürür |
| `fm_vectors.py` | 4 davranış vektörü (clip'siz, [0, 1]); uzun formatı oturum düzeyine indirir (1 satır/oturum) |
| `fm_health.py` | Aşama 1 sağlık kontrolleri: küme boyutu, `silhouette_samples`, GroupKFold OOF ARI, D08–D10 harcama dış geçerliliği |
| `cikti/` | Son çalıştırmanın raporu (`saglik_raporu.md`), model karşılaştırması ve koyu temalı grafik |
| `fm_asama2.py` | Aşama 2: bağlam-koşullu 16 yemeklik öneri (maskeli softmax), OOF log-loss / Top-3 / kalibrasyon |

## Kullanım

```bash
pip install numpy pandas scipy scikit-learn matplotlib requests

# 1) Veriyi çek (anahtar ve adres koda gömülmez, ortam değişkeninden okunur)
SUPABASE_URL=https://<proje>.supabase.co SUPABASE_KEY=<anahtar> \
  python fm_data.py --out veri/fastmood_senaryo_uzun_format_canli.csv

# 2) Sağlık kontrolleri
python fm_health.py --long-csv veri/fastmood_senaryo_uzun_format_canli.csv --out-dir cikti

# 3) Aşama 2: öneri modeli (3 x 5-katlı GroupKFold, ~4 dk) ve kalibrasyon
python fm_asama2.py --long-csv veri/fastmood_senaryo_uzun_format_canli.csv --out-dir cikti
python fm_asama2.py --long-csv veri/fastmood_senaryo_uzun_format_canli.csv --self-test   # yalnızca öz-sınamalar
```

## Aşama 2 - sonuçlar ve yorum (N=1245 satır = 249 oturum x 5 senaryo, 233 kullanıcı)

Tam tablo: `cikti/asama2_raporu.md`; güvenilirlik şekli: `cikti/asama2_kalibrasyon.png`.
Değerlendirme: kullanıcıya göre 3 x 5-katlı GroupKFold, tüm öğrenme adımları (maske, ölçekleyici, GMM, C seçimi, sıcaklık) yalnızca eğitim kullanıcılarında.

| model | log-loss (nat) | Top-3 | ECE (Top-1) |
|---|---|---|---|
| R0 tekdüze (ln 16) | 2.773 | 0.198 | 0.024 |
| R1 genel sıklık | 2.568 | 0.344 | 0.035 |
| R3 maske + popülerlik | 1.973 | 0.621 | 0.049 |
| **ctx** (senaryo + bütçe + neden, maskeli softmax) | **1.946** | **0.630** | 0.036 |
| ctx + V + GMM (hibrit) | 1.963 | 0.624 | 0.053 |

- **Kazancın büyük kısmı seçenek-kümesi maskesinden gelir.** Arayüz menüyü bütçe/nedene göre süzdüğü için bazı (bütçe, yemek) hücreleri
  veride hiç yoktur; maske yalnızca eğitim katmanından öğrenilir. R1 -> R3: log-loss 2.568 -> 1.973, Top-3 0.344 -> 0.621.
  Uygulamanın gerçek süzme kuralları biliniyorsa veriden öğrenilen maske yerine onlar kullanılmalıdır.
- **Bağlam, maskenin ötesinde küçük ama tutarlı katkı verir** (ctx - R3: -0.026 nat, %95 GA [-0.040, -0.012]).
- **Kişiselleştirme (4D vektör, GMM sonsalları, sert küme, ham 20 özellik, anket yemek tercihleri) bu örneklemde ölçülebilir
  bir kazanç vermedi.** Tümü ctx ile aynı ya da daha kötü; ctx ailesi içindeki en iyi üç model (ctx, ctx(çift), A1) birbirinden
  istatistiksel olarak ayrışmıyor (eşleştirilmiş farklar ≤ 0.002 nat, GA'lar 0'ı içeriyor). Bu "kişiselleştirme yoktur" demek değil;
  233 kullanıcıda ve kullanıcı başına 5 gözlemle algılanabilecek etki bu büyüklüğün altında olabilir.
- **Kalibrasyon:** ham olasılıklar zaten mükemmel kalibrasyon altında beklenen ECE tabanının (0.031 ± 0.008) içinde.
  Sıcaklık ölçekleme log-loss'u değiştirmedi (Δ = -0.0005, GA 0'ı içeriyor) ve ECE'yi iyileştirmedi (0.036 -> 0.041). Ham olasılıklar önerilir.
- **Anket tercihi tanısı** (B1, örneklem içi): D08-D10 katsayısı γ=-0.65 [-1.20, -0.01] -> son hafta yenen yemeğin tekrar seçilme olasılığı
  azalıyor gibi görünüyor (çeşitlilik arayışı olabilir; yorum varsayımsaldır). Dış-örnek kazanç yok, bu yüzden öneri modeline eklenmedi.

Önemli sınırlar: (i) bütçe ve nedenin yemekten önce verilen girdiler olduğu varsayımı uygulama kodundan doğrulanmadı; (ii) ~14 aday aynı OOF
bölünmelerinde karşılaştırıldı, bu yüzden seçim iyimserliği olabilir (en iyi adayın avantajı zaten gürültü düzeyinde); (iii) tekrarlı katlardan
gelen Wilcoxon/bootstrap sonuçları yaklaşıktır; (iv) anket tercihi özellikleri kabul edilmiş yalnızca-vektör mimarisinin dışındadır ve onay gerektirir.

## Veri gizliliği

Katılımcı düzeyindeki veriler (`veri/`, `cikti/etiketler_*.csv`) `.gitignore` ile depo dışında tutulur;
bu depoya yalnızca kod ve toplu (aggregate) sonuçlar girer. Anahtarları asla commit etmeyin.

## Metodolojik notlar

- Uzun format her oturumu 5 kez tekrarlar; kümeleme/Silhouette **oturum düzeyinde** yapılmalıdır. Tekrarlı satırlar
  Silhouette'i yapay olarak şişirir (aynı verinin GridSearchCV OOF Silhouette'i: 5× tekrarlı 0.486, tekil 0.419).
- Ölçekleyici ve küme modeli her katmanda yalnızca eğitim katmanında eğitilir (sızıntı yok); katlar `D00_Kullanici_ID` ile gruplanır.
- OOF ARI: katlar arası küme numaraları keyfi olduğundan, her katın etiketleri yalnızca eğitim kısmından Macar algoritmasıyla referansa hizalanır.
- Parametrik olmayan testler: Kruskal–Wallis, Mann–Whitney U + Holm–Bonferroni, permütasyon ki-kare + Cramér's V, Spearman.
- Gruplar yalnızca nötr numaralarla anılır (Grup 0–3); numaralar boyuta göre sıralıdır, anlamsal etiket değildir.
