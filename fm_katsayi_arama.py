"""FastMood - vektör katsayılarını Silhouette'e göre arama + İÇ İÇE (nested) doğrulama.

Soru: katsayıları Silhouette'i yükseltmek için ayarlarsak, kazancın ne kadarı aramaya hiç
girmemiş kullanıcılarda da görülür ve dış geçerlilik (D08-D10 harcama) ne olur?

Yapı
  * Her vektör = Σ w_j f_j; özellikler f_j ∈ [0,1], katsayılar w simpleks üzerinde (Σ w = 1)
    => clip'siz [0,1] korunur. Mevcut katsayılarla fm_vectors.compute_4_vectors birebir
    üretilir (doğrulanır). D11 düzeyleri (menu > sb > common) SABİT tutulur.
  * Arama: (1+1)-ES, Dirichlet öneri dağılımı, amaç = K=4 KMeans Silhouette (Öklid, ham [0,1]).
      - 'ince'  : her katsayı başlangıç değerinin en çok ±0.05 yakınında
      - 'serbest': yalnızca simpleks kısıtı
  * Doğrulama: GroupKFold (D00_Kullanici_ID). Katsayılar YALNIZCA eğitim kullanıcılarında
    aranır; tutulan kullanıcılar için Silhouette, eğitim noktalarına göre hesaplanır
    (a/b ortalamaları eğitim noktalarından; test-test mesafesi ve sızıntı yok).
  * Dış geçerlilik amaçta YOKTUR: arama sonrası KW / Spearman ile yalnızca ölçülür.

Kullanım:
  python fm_katsayi_arama.py --long-csv veri/fastmood_senaryo_uzun_format_canli.csv --out-dir cikti
  python fm_katsayi_arama.py --self-test --long-csv veri/...csv
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from fm_vectors import VEKTOR_COLS, compute_4_vectors, vektor_tablosu

K = 4
SEED = 42
N_INIT = 10  # arama, korkuluk VE değerlendirme AYNI KMeans yapılandırmasını kullanır (aksi halde korkuluk delinir)


def fit_km(X):
    return KMeans(K, n_init=N_INIT, random_state=SEED).fit(X)

VEC = VEKTOR_COLS
OZELLIK_ADLARI = {
    "V_sure_kisiti": ["d06_norm", "k_hiz", "g_sb", "d21_sira", "kutlama_hiz"],
    "V_butce_darligi": ["d15_norm", "d07_norm", "k_fiyat", "g_sb", "stres_fiyat", "yorgun_fiyat", "kutlama_fiyat"],
    "V_lezzet_doyuruculuk": ["k_lezzet", "g_common", "top5_sira", "stres_lezzet", "yorgun_lezzet"],
    "V_konfor_sosyal": ["g_sira", "k_konfor", "stres_konfor", "yorgun_konfor"],
}
# koddaki (fm_vectors.compute_4_vectors) katsayılar
W0 = {
    "V_sure_kisiti": np.array([0.34, 0.28, 0.16, 0.12, 0.10]),
    "V_butce_darligi": np.array([0.25, 0.15, 0.20, 0.10, 0.10, 0.10, 0.10]),
    "V_lezzet_doyuruculuk": np.array([0.48, 0.22, 0.15, 0.10, 0.05]),
    "V_konfor_sosyal": np.array([0.39, 0.36, 0.15, 0.10]),
}
REJIMLER = {  # ad -> (delta, Dirichlet yoğunluğu c, eğitimde en küçük küme payı alt sınırı)
    "ince(±0.05)": (0.05, 400.0, 0.0),
    "serbest": (1.0, 100.0, 0.0),
    "ince+küme≥%8": (0.05, 400.0, 0.08),   # 0.08 x 249 ≈ 20 kişi: sağlık kontrolü 1'i korur
    "orta(±0.10)+küme≥%8": (0.10, 250.0, 0.08),
}


# ----------------------------------------------------------------------------- özellikler
def ozellik_matrisleri(df):
    """Oturum düzeyi df -> {vektör: (n x p_v) özellik matrisi}; hepsi [0,1]."""
    d06 = (df["D06_Ders_Arasi_Dk"] - 90.0) / (30.0 - 90.0)
    d07 = (df["D07_Gunluk_Butce_TL"] - 500.0) / (120.0 - 500.0)
    d15 = (df["D15_Haftalik_Harcanan_TL"] / 5.0 - 380.0) / (60.0 - 380.0)
    g, k = df["D11_Grup_Kurali"], df["D19_En_Onemli_Kriter"]
    g_sb, g_common, g_menu = [(g == x).astype(float) for x in ("TIME_BUDGET_INTERSECT", "CLUSTER_COMMON_TABLE", "MENU_DIVERSITY")]
    k_hiz, k_fiyat, k_lezzet, k_konfor = [(k == x).astype(float) for x in ("speed_near", "low_price", "max_taste", "comfy_seat")]
    d21 = df["D21_Maks_Bekleme_Dk"]
    d21_sira = pd.Series(np.select([d21 == 5, d21 == 10, d21 == 15], [1.0, 2 / 3, 1 / 3], 0.0), index=df.index)
    n1, n2 = df["D22_Durum1_Stres_Neden"], df["D25_Durum2_Yorgun_Neden"]
    b1, b2 = df["D23_Durum1_Stres_Butce"], df["D26_Durum2_Yorgun_Butce"]
    stres_fiyat = ((n1 == "low_price") & (b1 == "TIGHT")).astype(float) + 0.5 * ((n1 == "low_price") & (b1 == "NORMAL")).astype(float)
    yorgun_fiyat = ((n2 == "low_price") & (b2 == "TIGHT")).astype(float) + 0.5 * ((n2 == "low_price") & (b2 == "NORMAL")).astype(float)
    top5 = {"kebap", "makarna", "lahmacun", "pizza", "bowl"}
    cols = ["D18_Pzt_Yemek", "D18_Sal_Yemek", "D18_Car_Yemek", "D18_Per_Yemek", "D18_Cum_Yemek"]
    cnt = df[cols].apply(lambda c: c.astype(str).str.strip().str.lower().isin(top5)).sum(axis=1).values
    top5_sira = pd.Series(np.array([0.0, 0.1, 0.25, 0.45, 0.7, 1.0])[cnt], index=df.index)  # kod haritası / 0.15
    g_sira = g_menu + (2 / 3) * g_sb + (1 / 3) * g_common  # kodda 0.39 / 0.26 / 0.13 = 0.39 x (1, 2/3, 1/3)
    ozel = {
        "d06_norm": d06, "k_hiz": k_hiz, "g_sb": g_sb, "d21_sira": d21_sira,
        "kutlama_hiz": (df["D28_Durum3_Kutlama_Neden"] == "speed_near").astype(float),
        "d15_norm": d15, "d07_norm": d07, "k_fiyat": k_fiyat, "stres_fiyat": stres_fiyat, "yorgun_fiyat": yorgun_fiyat,
        "kutlama_fiyat": (df["D28_Durum3_Kutlama_Neden"] == "low_price").astype(float),
        "k_lezzet": k_lezzet, "g_common": g_common, "top5_sira": top5_sira,
        "stres_lezzet": (n1 == "max_taste").astype(float), "yorgun_lezzet": (n2 == "max_taste").astype(float),
        "g_sira": g_sira, "k_konfor": k_konfor,
        "stres_konfor": (n1 == "comfy_seat").astype(float), "yorgun_konfor": (n2 == "comfy_seat").astype(float),
    }
    F = {v: np.column_stack([ozel[a].values.astype(float) for a in OZELLIK_ADLARI[v]]) for v in VEC}
    for v in VEC:
        assert F[v].min() >= 0.0 - 1e-12 and F[v].max() <= 1.0 + 1e-12, f"{v}: özellik [0,1] dışında"
    return F


def build(F, W, idx=None):
    return np.column_stack([(F[v] if idx is None else F[v][idx]) @ W[v] for v in VEC])


# ----------------------------------------------------------------------------- Silhouette (örnek-dışı)
def sil_oos(Xref, yref, Xq, yq):
    """Sorgu noktaları için silhouette; a ve b YALNIZCA referans (eğitim) noktalarından hesaplanır."""
    D = cdist(Xq, Xref)
    labs = np.unique(yref)
    M = np.column_stack([D[:, yref == l].mean(1) for l in labs])
    ix = np.searchsorted(labs, yq)
    r = np.arange(len(yq))
    a = M[r, ix]
    M2 = M.copy()
    M2[r, ix] = np.inf
    b = M2.min(1)
    return (b - a) / np.maximum(a, b)


# ----------------------------------------------------------------------------- arama
def hill_climb(F, idx, delta, c, min_frac, n_eval, seed):
    rng = np.random.default_rng(seed)
    Fi = {v: F[v][idx] for v in VEC}

    def obj(W):
        X = np.column_stack([Fi[v] @ W[v] for v in VEC])
        lab = fit_km(X).labels_
        if np.bincount(lab, minlength=K).min() < min_frac * len(X):
            return -1.0  # korkuluk: en küçük küme çok küçükse aday reddedilir
        return silhouette_score(X, lab)

    cur = {v: W0[v].copy() for v in VEC}
    s = obj(cur)
    s0, evals, kabul, tries = s, 0, 0, 0
    while evals < n_eval and tries < 50 * n_eval:
        tries += 1
        v = VEC[rng.integers(len(VEC))]
        w = rng.dirichlet(c * np.maximum(cur[v], 0.01))
        if delta < 1 and np.abs(w - W0[v]).max() > delta:
            continue
        cand = {**cur, v: w}
        sc = obj(cand)
        evals += 1
        if sc > s + 1e-9:
            cur, s, kabul = cand, sc, kabul + 1
    return cur, dict(s_baslangic=s0, s_son=s, kabul=kabul, deger=evals)


def katman(F, tr, te, rejim, n_eval, seed):
    delta, c, mf = REJIMLER[rejim]
    Ws, info = hill_climb(F, tr, delta, c, mf, n_eval, seed)
    out = dict(rejim=rejim, **{f"arama_{k}": v for k, v in info.items()})
    for ad, W in (("w0", W0), ("ws", Ws)):
        Xtr, Xte = build(F, W, tr), build(F, W, te)
        km = fit_km(Xtr)
        out[f"{ad}_egitim"] = float(silhouette_score(Xtr, km.labels_))
        out[f"{ad}_test"] = float(np.nanmean(sil_oos(Xtr, km.labels_, Xte, km.predict(Xte))))
    out["d_egitim"] = out["ws_egitim"] - out["w0_egitim"]
    out["d_test"] = out["ws_test"] - out["w0_test"]
    out["W"] = Ws
    return out


# ----------------------------------------------------------------------------- öz-sınama
def oz_sinama(F, tab):
    print("== ÖZ-SINAMA ==")
    V = build(F, W0)
    ref = compute_4_vectors(tab).values
    fark = np.abs(V - ref).max()
    print(f"1) Parametrik yeniden kurulum vs compute_4_vectors: maks |fark| = {fark:.2e} (≤ 5e-5 beklenir; kod 4 haneye yuvarlar)")
    assert fark <= 5.0e-5 + 1e-12
    assert all(abs(W0[v].sum() - 1) < 1e-12 for v in VEC)
    X = ref
    y = fit_km(X).labels_
    ss = silhouette_samples(X, y)
    loo = np.empty(len(X))
    for i in range(len(X)):
        m = np.arange(len(X)) != i
        loo[i] = sil_oos(X[m], y[m], X[i:i + 1], y[i:i + 1])[0]
    print(f"2) sil_oos (LOO) vs sklearn.silhouette_samples: maks |fark| = {np.abs(loo - ss).max():.2e} (≈ 0 beklenir)")
    assert np.abs(loo - ss).max() < 1e-9
    rng = np.random.default_rng(0)
    idx = np.arange(len(X))
    for rj in REJIMLER:
        delta, c, mf = REJIMLER[rj]
        W, info = hill_climb(F, idx, delta, c, mf, 60, 1)
        okp = all(abs(W[v].sum() - 1) < 1e-9 and (W[v] >= 0).all() for v in VEC)
        if delta < 1:
            okp &= all(np.abs(W[v] - W0[v]).max() <= delta + 1e-12 for v in VEC)
        Xn = build(F, W)
        okp &= (Xn.min() >= -1e-12) and (Xn.max() <= 1 + 1e-12)  # kayan nokta toleransı
        print(f"3) {rj}: arama {info['s_baslangic']:.4f} -> {info['s_son']:.4f} (azalmamalı), simpleks/sınır/[0,1] korunuyor: {okp}")
        assert okp and info["s_son"] >= info["s_baslangic"] - 1e-12
    print("== ÖZ-SINAMA TAMAM ==\n")


# ----------------------------------------------------------------------------- ana akış
def boot_ci(x, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    m = rng.choice(x, (B, len(x))).mean(1)
    return np.percentile(m, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long-csv", required=True)
    ap.add_argument("--out-dir", default="cikti")
    ap.add_argument("--n-eval", type=int, default=800, help="arama başına Silhouette değerlendirme sayısı")
    ap.add_argument("--n-rep", type=int, default=4, help="GroupKFold tekrar sayısı")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    tab, bilgi, _ = vektor_tablosu(pd.read_csv(a.long_csv))
    F = ozellik_matrisleri(tab)
    groups = tab["D00_Kullanici_ID"].astype(str).values
    oz_sinama(F, tab)
    if a.self_test:
        return

    L = []
    P = lambda s="": (print(s), L.append(s))
    P("# Katsayı arama (Silhouette) - iç içe doğrulamalı\n")
    P(f"N = {len(tab)} oturum, {len(set(groups))} kullanıcı. Amaç: K=4 KMeans Silhouette. Arama başına {a.n_eval} değerlendirme.")

    # ---- 1) iç içe dış doğrulama
    t0 = time.time()
    gorevler = []
    for rep in range(a.n_rep):
        for f, (tr, te) in enumerate(GroupKFold(5, shuffle=True, random_state=SEED + rep).split(tab, groups=groups)):
            for rj in REJIMLER:
                gorevler.append((rep, f, tr, te, rj))
    sonuc = Parallel(n_jobs=a.n_jobs)(delayed(katman)(F, tr, te, rj, a.n_eval, 1000 * rep + f) for rep, f, tr, te, rj in gorevler)
    R = pd.DataFrame([{k: v for k, v in r.items() if k != "W"} | {"rep": g[0], "kat": g[1]} for r, g in zip(sonuc, gorevler)])
    R.to_csv(os.path.join(a.out_dir, "katsayi_arama_katlar.csv"), index=False)
    P(f"\n## 1. İç içe doğrulama ({a.n_rep} x 5-katlı GroupKFold = {a.n_rep * 5} dış kat; {time.time() - t0:.0f} sn)")
    P("Δ = (aranan katsayılar) − (mevcut katsayılar), aynı eğitim/test bölünmesinde, aynı yöntemle. "
      "'Eğitim' = aramanın yapıldığı kullanıcılar (örnek içi); 'Test' = aramaya girmemiş kullanıcılar.\n")
    P("| rejim | Silhouette (w0, test) | Δ eğitim (medyan) | Δ test (medyan) | Δ test ortalama [%95 GA, bootstrap] | Δ test>0 olan kat | Wilcoxon p |")
    P("|---|---|---|---|---|---|---|")
    for rj in REJIMLER:
        d = R[R.rejim == rj]
        lo, hi = boot_ci(d.d_test.values)
        try:
            pw = stats.wilcoxon(d.d_test.values).pvalue
        except ValueError:
            pw = np.nan
        P(f"| {rj} | {d.w0_test.mean():.3f} | {d.d_egitim.median():+.3f} | {d.d_test.median():+.3f} | "
          f"{d.d_test.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | {(d.d_test > 0).sum()}/{len(d)} | {pw:.3g} |")
    P("\nUyarı: tekrarlı GroupKFold katları birbirinden bağımsız değildir; GA ve Wilcoxon p yaklaşıktır.")

    # ---- 2) tüm veride arama + dış geçerlilik
    from fm_health import degerlendir, harcama_hazirla, kruskal, pipe_factory, PAM
    from sklearn.metrics import adjusted_rand_score
    d19 = tab['D19_En_Onemli_Kriter'].astype(str).values

    harcama, _, _ = harcama_hazirla(tab)
    X0 = build(F, W0)
    adlar = ["mevcut"] + list(REJIMLER)
    Wd = {"mevcut": W0}
    for rj in REJIMLER:
        delta, c, mf = REJIMLER[rj]
        Wd[rj], _ = hill_climb(F, np.arange(len(tab)), delta, c, mf, a.n_eval, 7)
    P(f"\n## 2. Tüm veride (N={len(tab)}) arama: Silhouette ve dış geçerlilik")
    P("Not: bu satırlarda katsayılar tüm kullanıcılarda aranmıştır (örnek içi, iyimser). Dış geçerlilik değişkeni (D08–D10 harcama) amaçta YOKTUR.\n")
    P("| katsayılar | Sil (KMeans) | Sil (PAM) | boyutlar | min_n | OOF ARI | KW H | KW p | ε² | ρ(V_butce, harcama) | ρ(V_konfor, harcama) | ARI(küme, D19 kategorisi) |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|")
    sat = {}
    for ad in adlar:
        X = build(F, Wd[ad])
        r = degerlendir(lambda: Pipeline([("scaler", "passthrough"), ("model", KMeans(K, n_init=N_INIT, random_state=SEED))]), X, groups, 5, 5)
        lab = r["ref"]
        sizes = sorted(np.bincount(lab, minlength=K).tolist(), reverse=True)
        kw = kruskal([harcama[lab == k] for k in range(K)])
        pam = PAM(K).fit(X)
        rb = stats.spearmanr(X[:, 1], harcama)[0]
        rk = stats.spearmanr(X[:, 3], harcama)[0]
        a19 = adjusted_rand_score(d19, lab)
        sat[ad] = dict(sil=r["sil_model"], pam=float(silhouette_score(X, pam.labels_)), sizes=sizes, ari=r["ari_mean"], H=kw["H"], p=kw["p"], eps=kw["eps2"], rb=rb, rk=rk, ari_d19=a19)
        s = sat[ad]
        P(f"| {ad} | {s['sil']:.3f} | {s['pam']:.3f} | {sizes} | {min(sizes)} | {s['ari']:.3f} | {s['H']:.2f} | {s['p']:.3g} | {s['eps']:.3f} | {rb:+.3f} | {rk:+.3f} | {a19:.3f} |")
    pd.DataFrame(sat).T.to_csv(os.path.join(a.out_dir, "katsayi_arama_tum_veri.csv"), encoding="utf-8-sig")

    P("\n### Katsayı değişimi (mevcut → aranan)")
    P("| vektör | özellik | mevcut | " + " | ".join(REJIMLER) + " |")
    P("|---|---|---|" + "---|" * len(REJIMLER))
    for v in VEC:
        for j, an in enumerate(OZELLIK_ADLARI[v]):
            P(f"| {v} | {an} | {W0[v][j]:.3f} | " + " | ".join(f"{Wd[rj][v][j]:.3f}" for rj in REJIMLER) + " |")
    open(os.path.join(a.out_dir, "katsayi_arama_raporu.md"), "w", encoding="utf-8").write("\n".join(L))

    # ---- grafik (koyu tema)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BG, TXT, TXT2, GRID = "#191919", "#efefef", "#9c9c9c", "#2e2e2e"
    C1, C2 = "#338ced", "#e76624"  # koyu yüzeyde doğrulanmış slot 1-2
    fig, axs = plt.subplots(1, len(REJIMLER), figsize=(15, 4.6), facecolor=BG, sharey=True)
    rng = np.random.default_rng(0)
    for ax, rj in zip(np.atleast_1d(axs), REJIMLER):
        d = R[R.rejim == rj]
        ax.set_facecolor(BG)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=TXT2, labelsize=9)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.axhline(0, color=TXT2, lw=0.9)
        for x, (col, c) in enumerate((("d_egitim", C1), ("d_test", C2))):
            ax.scatter(x + rng.uniform(-0.12, 0.12, len(d)), d[col], s=22, color=c, edgecolor=BG, lw=0.5, alpha=0.9, zorder=3)
            ax.hlines(d[col].median(), x - 0.28, x + 0.28, color=TXT, lw=2, zorder=4)
            ax.text(x, d[col].max() + 0.004, f"medyan {d[col].median():+.3f}", color=TXT, ha="center", fontsize=9)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["aramanın yapıldığı\nkullanıcılar (örnek içi)", "aramaya girmeyen\nkullanıcılar (test)"], color=TXT, fontsize=9)
        ax.set_title(f"Rejim: {rj}", color=TXT, fontsize=11, loc="left")
        ax.set_xlim(-0.6, 1.6)
    np.atleast_1d(axs)[0].set_ylabel("Δ Silhouette (aranan − mevcut katsayılar)", color=TXT2)
    fig.suptitle("Katsayı aramasının Silhouette kazancı: örnek içi vs. tutulan kullanıcılar", color=TXT, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "katsayi_arama_nested.png"), dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"\nKaydedildi: {a.out_dir}/katsayi_arama_*")


if __name__ == "__main__":
    main()
