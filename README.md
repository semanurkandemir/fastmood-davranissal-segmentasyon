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

## Kullanım

```bash
pip install numpy pandas scipy scikit-learn matplotlib requests

# 1) Veriyi çek (anahtar ve adres koda gömülmez, ortam değişkeninden okunur)
SUPABASE_URL=https://<proje>.supabase.co SUPABASE_KEY=<anahtar> \
  python fm_data.py --out veri/fastmood_senaryo_uzun_format_canli.csv

# 2) Sağlık kontrolleri
python fm_health.py --long-csv veri/fastmood_senaryo_uzun_format_canli.csv --out-dir cikti
```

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
