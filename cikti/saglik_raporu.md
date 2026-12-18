# FastMood Aşama 1 - sağlık kontrolleri (K=4)

## 0. Veri
- Uzun format satırı: 1245 | oturum (db_id): 249 | benzersiz kullanıcı: 233
- Oturum başına satır sayısı (uzun formatta): [5]  -> analiz oturum düzeyinde (1 satır/oturum) yapıldı
- Aynı kullanıcının birden çok oturumu: 16 fazla oturum (GroupKFold bu yüzden kullanıcıya göre gruplanır)
- D18 Top-5: ad-bazlı sayım ile kod-bazlı sayım uyuşmayan oturum = 0 (0 olmalı)
- Yemekhane & fiyat>100 -> 60 TL düzeltmesi uygulanan (oturum x öğün) sayısı: 6
- Vektör özeti (Std): V_sure_kisiti=0.195, V_butce_darligi=0.210, V_lezzet_doyuruculuk=0.252, V_konfor_sosyal=0.131

## 1-3. Model karşılaştırması (K=4)
OOF ARI = ARI(tam-veri etiketleri, 5-katlı GroupKFold OOF etiketleri), 5 tekrar ort±sd. Silhouette: 'model uzayı' = kümelemenin yapıldığı (ölçeklenmiş) uzay; 'ham' = [0,1] vektör uzayı (Öklid).
**Not:** tablo Silhouette'e göre model SEÇMEK için değil, sağlık kontrollerini görmek içindir (Goodhart).

| model | ölçek | boyutlar | min_n | K1 | Sil(model) | Sil(ham) | Sil<0 oranı | OOF ARI | kat-başı ARI | K3 | KW H | KW p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KMeans | ham | [89, 76, 50, 34] | 34 | GEÇTİ | 0.400 | 0.400 | 0.024 | 0.932±0.021 | 0.934 | GEÇTİ | 11.15 | 0.0109 |
| KMeans | std | [94, 90, 48, 17] | 17 | KALDI | 0.366 | 0.403 | 0.020 | 0.851±0.036 | 0.859 | GEÇTİ | 7.15 | 0.0673 |
| GMM-spherical | ham | [101, 92, 48, 8] | 8 | KALDI | 0.426 | 0.426 | 0.024 | 0.978±0.022 | 0.977 | GEÇTİ | 10.31 | 0.0161 |
| GMM-spherical | std | [102, 91, 48, 8] | 8 | KALDI | 0.383 | 0.423 | 0.020 | 0.893±0.062 | 0.895 | GEÇTİ | 11.32 | 0.0101 |
| GMM-tied | ham | [103, 89, 49, 8] | 8 | KALDI | 0.426 | 0.426 | 0.032 | 0.980±0.010 | 0.980 | GEÇTİ | 11.04 | 0.0115 |
| GMM-tied | std | [101, 90, 50, 8] | 8 | KALDI | 0.382 | 0.425 | 0.020 | 0.986±0.022 | 0.990 | GEÇTİ | 8.86 | 0.0312 |
| Ward | ham | [89, 66, 52, 42] | 42 | GEÇTİ | 0.390 | 0.390 | 0.044 | 0.834±0.023 | 0.848 | KALDI | 11.31 | 0.0102 |
| Ward | std | [89, 85, 48, 27] | 27 | GEÇTİ | 0.361 | 0.402 | 0.008 | 0.784±0.055 | 0.810 | KALDI | 12.43 | 0.0060 |
| PAM | ham | [90, 75, 50, 34] | 34 | GEÇTİ | 0.400 | 0.400 | 0.028 | 0.944±0.013 | 0.945 | GEÇTİ | 10.41 | 0.0154 |
| PAM | std | [95, 64, 48, 42] | 42 | GEÇTİ | 0.341 | 0.376 | 0.084 | 0.822±0.069 | 0.855 | KALDI | 13.01 | 0.0046 |

## Ayrıntı: PAM|ham  (Grup numaraları yalnızca boyuta göre sıralıdır; anlamsal etiket DEĞİLDİR)

### K2. silhouette_samples
- Ortalama 0.400; negatif oran 0.028 (n=7). Eşik verilmediği için GEÇTİ/KALDI yazılmadı.
- Grup bazında (ort. silhouette, negatif oran): G0: 0.487, 0.011; G1: 0.392, 0.000; G2: 0.409, 0.020; G3: 0.176, 0.147

### K4. Dış geçerlilik (D08–D10 gerçek harcama)
- Kruskal–Wallis: H = 10.413, p = 0.0154, ε² = 0.030 (n=249)
- Medyan [IQR] harcama (TL) ve Yemekhane'yi ≥1 kez seçen oranı: G0 (n=90): 189.2 [119.2], yem=0.42; G1 (n=75): 158.3 [93.3], yem=0.53; G2 (n=50): 198.3 [89.2], yem=0.38; G3 (n=34): 180.0 [109.2], yem=0.35
- İkili Mann–Whitney U (Holm–Bonferroni, 6 karşılaştırma; rbc = rank-biserial):
  - G0 vs G1: U=4064, p=0.0242, p_Holm=0.1210, rbc=+0.20
  - G0 vs G2: U=2018, p=0.3129, p_Holm=0.7513, rbc=-0.10
  - G0 vs G3: U=1628, p=0.5829, p_Holm=0.7513, rbc=+0.06
  - G1 vs G2: U=1250, p=0.0016, p_Holm=0.0099, rbc=-0.33
  - G1 vs G3: U=1079, p=0.2008, p_Holm=0.7513, rbc=-0.15
  - G2 vs G3: U=995, p=0.1878, p_Holm=0.7513, rbc=+0.17
- Yemekhane (D08–D10'da ≥1 kez) x küme: permütasyon χ² = 4.543, p = 0.2086 (20000 perm.), Cramér's V = 0.135
- Yemekhane sayısı (0–3) KW: H = 4.723, p = 0.1933
- Spearman ρ (vektör vs ort. harcama; Holm, 4 test): V_sure_kisiti: ρ=+0.042, p_Holm=0.5093; V_butce_darligi: ρ=-0.376, p_Holm=3.69e-09; V_lezzet_doyuruculuk: ρ=+0.080, p_Holm=0.4194; V_konfor_sosyal: ρ=+0.206, p_Holm=0.0033
- Duyarlılık (kullanıcı başına ilk oturum, n=233): KW H = 10.208, p = 0.0169, ε² = 0.031