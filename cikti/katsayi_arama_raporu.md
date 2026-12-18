# Katsayı arama (Silhouette) - iç içe doğrulamalı

N = 249 oturum, 233 kullanıcı. Amaç: K=4 KMeans Silhouette. Arama başına 800 değerlendirme.

## 1. İç içe doğrulama (4 x 5-katlı GroupKFold = 20 dış kat; 89 sn)
Δ = (aranan katsayılar) − (mevcut katsayılar), aynı eğitim/test bölünmesinde, aynı yöntemle. 'Eğitim' = aramanın yapıldığı kullanıcılar (örnek içi); 'Test' = aramaya girmemiş kullanıcılar.

| rejim | Silhouette (w0, test) | Δ eğitim (medyan) | Δ test (medyan) | Δ test ortalama [%95 GA, bootstrap] | Δ test>0 olan kat | Wilcoxon p |
|---|---|---|---|---|---|---|
| ince(±0.05) | 0.398 | +0.121 | +0.121 | +0.117 [+0.107, +0.125] | 20/20 | 1.91e-06 |
| serbest | 0.398 | +0.569 | +0.574 | +0.576 [+0.568, +0.585] | 20/20 | 1.91e-06 |
| ince+küme≥%8 | 0.398 | +0.068 | +0.070 | +0.072 [+0.066, +0.077] | 20/20 | 1.91e-06 |
| orta(±0.10)+küme≥%8 | 0.398 | +0.111 | +0.114 | +0.114 [+0.105, +0.123] | 20/20 | 1.91e-06 |

Uyarı: tekrarlı GroupKFold katları birbirinden bağımsız değildir; GA ve Wilcoxon p yaklaşıktır.

## 2. Tüm veride (N=249) arama: Silhouette ve dış geçerlilik
Not: bu satırlarda katsayılar tüm kullanıcılarda aranmıştır (örnek içi, iyimser). Dış geçerlilik değişkeni (D08–D10 harcama) amaçta YOKTUR.

| katsayılar | Sil (KMeans) | Sil (PAM) | boyutlar | min_n | OOF ARI | KW H | KW p | ε² | ρ(V_butce, harcama) | ρ(V_konfor, harcama) | ARI(küme, D19 kategorisi) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mevcut | 0.402 | 0.400 | [89, 77, 51, 32] | 32 | 0.925 | 11.45 | 0.00953 | 0.034 | -0.376 | +0.206 | 0.788 |
| ince(±0.05) | 0.526 | 0.454 | [97, 89, 55, 8] | 8 | 0.978 | 7.76 | 0.0513 | 0.019 | -0.360 | +0.203 | 0.945 |
| serbest | 0.976 | 0.971 | [99, 89, 48, 13] | 13 | 0.996 | 7.06 | 0.07 | 0.017 | -0.307 | +0.191 | 0.997 |
| ince+küme≥%8 | 0.456 | 0.438 | [89, 88, 52, 20] | 20 | 0.914 | 7.87 | 0.0487 | 0.020 | -0.363 | +0.204 | 0.902 |
| orta(±0.10)+küme≥%8 | 0.509 | 0.479 | [89, 87, 52, 21] | 21 | 0.928 | 7.13 | 0.0679 | 0.017 | -0.344 | +0.203 | 0.896 |

### Katsayı değişimi (mevcut → aranan)
| vektör | özellik | mevcut | ince(±0.05) | serbest | ince+küme≥%8 | orta(±0.10)+küme≥%8 |
|---|---|---|---|---|---|---|
| V_sure_kisiti | d06_norm | 0.340 | 0.291 | 0.007 | 0.331 | 0.262 |
| V_sure_kisiti | k_hiz | 0.280 | 0.328 | 0.986 | 0.328 | 0.371 |
| V_sure_kisiti | g_sb | 0.160 | 0.119 | 0.001 | 0.138 | 0.179 |
| V_sure_kisiti | d21_sira | 0.120 | 0.120 | 0.002 | 0.103 | 0.080 |
| V_sure_kisiti | kutlama_hiz | 0.100 | 0.142 | 0.005 | 0.100 | 0.109 |
| V_butce_darligi | d15_norm | 0.250 | 0.249 | 0.001 | 0.205 | 0.191 |
| V_butce_darligi | d07_norm | 0.150 | 0.146 | 0.001 | 0.154 | 0.099 |
| V_butce_darligi | k_fiyat | 0.200 | 0.244 | 0.994 | 0.225 | 0.284 |
| V_butce_darligi | g_sb | 0.100 | 0.050 | 0.001 | 0.088 | 0.074 |
| V_butce_darligi | stres_fiyat | 0.100 | 0.070 | 0.000 | 0.111 | 0.103 |
| V_butce_darligi | yorgun_fiyat | 0.100 | 0.099 | 0.002 | 0.088 | 0.071 |
| V_butce_darligi | kutlama_fiyat | 0.100 | 0.142 | 0.001 | 0.129 | 0.177 |
| V_lezzet_doyuruculuk | k_lezzet | 0.480 | 0.525 | 0.995 | 0.528 | 0.579 |
| V_lezzet_doyuruculuk | g_common | 0.220 | 0.171 | 0.001 | 0.216 | 0.149 |
| V_lezzet_doyuruculuk | top5_sira | 0.150 | 0.197 | 0.001 | 0.137 | 0.093 |
| V_lezzet_doyuruculuk | stres_lezzet | 0.100 | 0.072 | 0.003 | 0.080 | 0.107 |
| V_lezzet_doyuruculuk | yorgun_lezzet | 0.050 | 0.035 | 0.001 | 0.039 | 0.071 |
| V_konfor_sosyal | g_sira | 0.390 | 0.343 | 0.007 | 0.369 | 0.403 |
| V_konfor_sosyal | k_konfor | 0.360 | 0.407 | 0.991 | 0.388 | 0.412 |
| V_konfor_sosyal | stres_konfor | 0.150 | 0.185 | 0.002 | 0.165 | 0.174 |
| V_konfor_sosyal | yorgun_konfor | 0.100 | 0.065 | 0.001 | 0.078 | 0.011 |