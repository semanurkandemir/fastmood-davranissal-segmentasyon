# FastMood Aşama 2 - OOF log-loss, Top-3, kalibrasyon

1245 satır = 249 oturum x 5 senaryo; 233 kullanıcı; 3 x 5-katlı GroupKFold (kullanıcıya göre).
(model eğitim süresi 169 sn)

## Tablo 1 - dış-örnek (OOF) metrikler; tekrarlar üzerinden ortalama ± sd
Δ = log-loss farkı, referans 'R3 maske+popülerlik' (negatif = daha iyi); eşleştirilmiş birim = kullanıcı. Wilcoxon ve bootstrap GA yaklaşık (aynı bölünmelerden tekrar).

| model | log-loss | Top-1 | Top-3 | Brier | ECE | Δ log-loss vs ref [%95 GA] | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| R0 tekdüze(16) | 2.773±0.000 | 0.039 | 0.198 | 0.938 | 0.024 | +0.798 [+0.738, +0.857] | 4.72e-36 |
| R1 genel sıklık | 2.568±0.005 | 0.133 | 0.344 | 0.916 | 0.035 | +0.596 [+0.545, +0.645] | 1.05e-34 |
| R2 maske+tekdüze | 2.160±0.014 | 0.088 | 0.301 | 0.871 | 0.053 | +0.182 [+0.144, +0.219] | 5.38e-18 |
| R3 maske+popülerlik | 1.973±0.013 | 0.295 | 0.621 | 0.828 | 0.049 | – | nan |
| ctx | 1.946±0.015 | 0.289 | 0.630 | 0.821 | 0.036 | -0.026 [-0.040, -0.012] | 0.000113 |
| ctx(çift) | 1.948±0.010 | 0.292 | 0.640 | 0.821 | 0.031 | -0.024 [-0.037, -0.011] | 9.04e-05 |
| ctx+V | 1.962±0.015 | 0.289 | 0.628 | 0.823 | 0.047 | -0.011 [-0.023, +0.002] | 0.00728 |
| ctx+V+GMM (hibrit) | 1.963±0.014 | 0.288 | 0.624 | 0.824 | 0.053 | -0.009 [-0.022, +0.004] | 0.0204 |
| ctx+V+GMM+etkileşim | 1.968±0.014 | 0.280 | 0.626 | 0.826 | 0.055 | -0.005 [-0.016, +0.006] | 0.0983 |
| ctx+sert küme | 1.952±0.015 | 0.284 | 0.637 | 0.821 | 0.036 | -0.020 [-0.033, -0.007] | 0.000761 |
| ctx+ham 20 özellik | 1.972±0.015 | 0.284 | 0.624 | 0.828 | 0.055 | -0.001 [-0.013, +0.012] | 0.492 |
| ctx(çift)+V+GMM | 1.958±0.015 | 0.289 | 0.628 | 0.823 | 0.043 | -0.014 [-0.027, -0.001] | 0.00419 |
| A1 ctx+kademe×(b,r) | 1.945±0.015 | 0.291 | 0.630 | 0.821 | 0.033 | -0.027 [-0.043, -0.012] | 0.000319 |
| A2 ctx+kademe×(b,r,V) | 1.950±0.016 | 0.290 | 0.629 | 0.822 | 0.035 | -0.023 [-0.039, -0.007] | 0.00415 |
| B1 ctx+tercih(4) | 1.948±0.015 | 0.288 | 0.632 | 0.821 | 0.029 | -0.025 [-0.040, -0.010] | 0.00048 |
| B2 ctx+tercih×neden | 1.963±0.012 | 0.280 | 0.629 | 0.824 | 0.036 | -0.010 [-0.024, +0.004] | 0.058 |
| B3 ctx+tercih+kademe×(b,r,V) | 1.951±0.016 | 0.284 | 0.632 | 0.823 | 0.028 | -0.022 [-0.039, -0.006] | 0.0105 |
| B4 ctx+tercih+V+GMM | 1.964±0.013 | 0.284 | 0.628 | 0.825 | 0.046 | -0.009 [-0.022, +0.005] | 0.0467 |

Seçilen C (dış katlar boyunca medyan): ctx: 0.1; ctx(çift): 0.03; ctx+V: 0.01; ctx+V+GMM (hibrit): 0.01; ctx+V+GMM+etkileşim: 0.003; ctx+sert küme: 0.03; ctx+ham 20 özellik: 0.003; ctx(çift)+V+GMM: 0.01; A1 ctx+kademe×(b,r): 0.1; A2 ctx+kademe×(b,r,V): 0.1; B1 ctx+tercih(4): 0.1; B2 ctx+tercih×neden: 0.03; B3 ctx+tercih+kademe×(b,r,V): 0.1; B4 ctx+tercih+V+GMM: 0.01

## Tablo 2 - kalibrasyon: ham vs sıcaklık ölçekli (T yalnızca eğitim kullanıcılarının iç-OOF tahminlerinden)
ECE: eşit kütleli 10 kutu. 'taban' = model mükemmel kalibre olsaydı (etiket ~ kendi P'si) beklenen ECE (n=1245'te sonlu-örneklem yanlılığı; 300 benzetim, ort ± sd). Ham ECE tabanın yanında yorumlanmalı.

| model | durum | log-loss | Top-3 | ECE (Top-1) | ECE taban (Top-1) | ECE (Top-3 kümesi) | ECE taban (Top-3) | T medyan [min, maks] |
|---|---|---|---|---|---|---|---|---|
| ctx | ham | 1.946 | 0.630 | 0.036 | 0.031±0.008 | 0.033 | 0.032±0.008 | – |
| ctx | sıcaklık | 1.946 | 0.630 | 0.041 | 0.031±0.007 | 0.038 | 0.033±0.009 | 1.19 [1.08, 1.37] |
|  | Δ log-loss (sıcaklık − ham), kullanıcı bazlı | -0.0005 [-0.0090, +0.0076] | | | | | | |
| ctx(çift) | ham | 1.948 | 0.640 | 0.031 | 0.031±0.007 | 0.041 | 0.033±0.008 | – |
| ctx(çift) | sıcaklık | 1.949 | 0.640 | 0.041 | 0.031±0.007 | 0.049 | 0.033±0.008 | 1.19 [1.10, 1.35] |
|  | Δ log-loss (sıcaklık − ham), kullanıcı bazlı | -0.0005 [-0.0088, +0.0074] | | | | | | |
| A1 ctx+kademe×(b,r) | ham | 1.945 | 0.630 | 0.033 | 0.031±0.007 | 0.036 | 0.032±0.008 | – |
| A1 ctx+kademe×(b,r) | sıcaklık | 1.943 | 0.630 | 0.042 | 0.031±0.008 | 0.046 | 0.033±0.008 | 1.24 [1.16, 1.44] |
|  | Δ log-loss (sıcaklık − ham), kullanıcı bazlı | -0.0026 [-0.0126, +0.0071] | | | | | | |

## Tablo 3 - ctx ailesi içinde eşleştirilmiş fark (log-loss; negatif = sağdaki model daha iyi)
- ctx → ctx(çift): +0.0020 [-0.0016, +0.0056]
- ctx → A1 ctx+kademe×(b,r): -0.0013 [-0.0054, +0.0022]
- ctx → B1 ctx+tercih(4): +0.0010 [-0.0055, +0.0075]

## Tanı - anket yemek tercihi ortak katsayıları (B1 modeli; tüm veri, C=0.1; bağlam ve maske kontrol altında)
γ = o yemek kullanıcının tercih ettiği kümedeyken log-oran artışı; exp(γ) = çarpan. Aralık: kullanıcı bazlı bootstrap (200), %95. Örneklem-içi tahmin; bağımsız doğrulama değil.

- D08-D10 (geçen hafta, sayı/3): γ=-0.65 [-1.20, -0.01]  (exp: x0.52)
- D12 şampiyon: γ=+0.15 [-0.13, +0.39]  (exp: x1.16)
- D13 finalist: γ=-0.03 [-0.36, +0.25]  (exp: x0.98)
- D18 plan (sayı/5): γ=-0.55 [-1.70, +0.30]  (exp: x0.57)