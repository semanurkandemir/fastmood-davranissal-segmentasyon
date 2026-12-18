"""FastMood Aşama 1 - 4 sağlık kontrolü (K=4).

  1) Küme boyutu dengesi             : min_n >= 20
  2) silhouette_samples < 0 oranı    : raporlanır (el notunda eşik verilmediği için eşik KONMADI)
  3) 5-katlı GroupKFold OOF ARI      : >= 0.85
  4) D08-D10 gerçek harcama + Yemekhane dış geçerliliği (Kruskal-Wallis, Mann-Whitney U +
     Holm-Bonferroni, permütasyon ki-kare + Cramér's V, Spearman)

Sızıntı politikası: ölçekleyici ve küme modeli her katmanda YALNIZCA eğitim katmanında
eğitilir (sklearn Pipeline). Dış-geçerlilik değişkenleri (D08-D10) kümelemeye girmez.

OOF ARI tanımı (bu betikteki): referans = tüm veriye uydurulmuş modelin etiketleri;
OOF = her test katmanı için, o katman dışında eğitilen modelin tahmin ettiği etiket. Küme
numaraları katlar arasında keyfi olduğundan her katın etiketleri, yalnızca eğitim kısmının
referansla çakışma tablosundan Macar algoritmasıyla hizalanıp birleştirilir; sonra
ARI(referans, birleşik OOF). Ayrıca kat-başı ARI ortalaması (hizalama gerektirmez) raporlanır.
Önceki çalışmadaki "OOF ARI" tanımı farklıysa sayılar birebir karşılaştırılamaz.

Kullanım:
  python fm_health.py --long-csv fastmood_senaryo_uzun_format_canli.csv --out-dir cikti
"""
import argparse
import itertools
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from fm_vectors import VEKTOR_COLS, vektor_tablosu

K = 4
SEED = 42
MIN_N, ARI_ESIK = 20, 0.85
YEMEKHANE_KOD = 15
HAFTA = [("D08_Gecen_Hafta_1_kod", "D08_Gecen_Hafta_1_TL"),
         ("D09_Gecen_Hafta_2_kod", "D09_Gecen_Hafta_2_TL"),
         ("D10_Gecen_Hafta_3_kod", "D10_Gecen_Hafta_3_TL")]

warnings.filterwarnings("ignore", category=FutureWarning)


class PredictableAgglomerative(ClusterMixin, BaseEstimator):
    """Ward dendrogram kesimi + en-yakın-merkez ile yeni noktaları atama."""

    def __init__(self, n_clusters=4, linkage="ward"):
        self.n_clusters = n_clusters
        self.linkage = linkage

    def fit(self, X, y=None):
        ag = AgglomerativeClustering(n_clusters=self.n_clusters, linkage=self.linkage).fit(X)
        self.labels_ = ag.labels_
        self.centroids_ = np.vstack([X[ag.labels_ == k].mean(axis=0) for k in range(self.n_clusters)])
        return self

    def predict(self, X):
        d = ((X[:, None, :] - self.centroids_[None, :, :]) ** 2).sum(-1)
        return d.argmin(1)


class PAM(ClusterMixin, BaseEstimator):
    """Kaufman & Rousseeuw (1990) PAM: BUILD + en iyi-takas SWAP; Öklid; deterministik.
    (scikit-learn-extra güncel scikit-learn ile uyumsuz olduğu için burada yeniden yazıldı.)"""

    def __init__(self, n_clusters=4):
        self.n_clusters = n_clusters

    def fit(self, X, y=None):
        D = cdist(X, X)
        n, k = len(X), self.n_clusters
        med = [int(np.argmin(D.sum(1)))]
        for _ in range(k - 1):
            near = D[:, med].min(1)
            gain = np.maximum(near[:, None] - D, 0).sum(0)
            gain[med] = -1.0
            med.append(int(np.argmax(gain)))
        cost = D[:, med].min(1).sum()
        while True:
            best = (0.0, None, None)
            for mi in range(k):
                other = [m for j, m in enumerate(med) if j != mi]
                d_o = D[:, other].min(1)
                cc = np.minimum(d_o[:, None], D).sum(0)
                cc[med] = np.inf
                h = int(np.argmin(cc))
                if cc[h] - cost < best[0] - 1e-12:
                    best = (cc[h] - cost, mi, h)
            if best[1] is None:
                break
            med[best[1]] = best[2]
            cost = D[:, med].min(1).sum()
        self.medoid_idx_ = np.array(med)
        self.medoids_ = X[self.medoid_idx_]
        self.cost_ = float(cost)
        self.labels_ = D[:, med].argmin(1)
        return self

    def predict(self, X):
        return cdist(X, self.medoids_).argmin(1)


MODELLER = {
    "KMeans": lambda: KMeans(n_clusters=K, n_init=50, random_state=SEED),
    "GMM-spherical": lambda: GaussianMixture(K, covariance_type="spherical", reg_covar=1e-2, n_init=30, random_state=SEED),
    "GMM-tied": lambda: GaussianMixture(K, covariance_type="tied", reg_covar=1e-2, n_init=30, random_state=SEED),
    "Ward": lambda: PredictableAgglomerative(K),
    "PAM": lambda: PAM(K),
}
OLCEKLEYICILER = {"ham": lambda: "passthrough", "std": lambda: StandardScaler()}


def pipe_factory(model, olcek):
    return lambda: Pipeline([("scaler", OLCEKLEYICILER[olcek]()), ("model", MODELLER[model]())])


# ----------------------------------------------------------------------------- istatistik
def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, (m - rank) * p[idx])
        adj[idx] = min(1.0, run)
    return adj


def kruskal(groups):
    groups = [g for g in groups if len(g) > 0]
    n = sum(len(g) for g in groups)
    k = len(groups)
    if k < 2 or len({x for g in groups for x in g}) < 2:
        return dict(H=np.nan, p=np.nan, eps2=np.nan)
    H, p = stats.kruskal(*groups)
    return dict(H=float(H), p=float(p), eps2=float((H - k + 1) / (n - k)))  # Tomczak & Tomczak (2014)


def chi2_stat(lab, y, k):
    tab = np.bincount(lab * 2 + y, minlength=2 * k).reshape(k, 2).astype(float)
    n = tab.sum()
    exp = tab.sum(1, keepdims=True) @ tab.sum(0, keepdims=True) / n
    m = exp > 0
    return float((((tab - exp) ** 2)[m] / exp[m]).sum())


def perm_chi2(lab, y, n_perm, rng):
    """Küme x (Yemekhane var/yok) için permütasyon ki-kare p ve Cramér's V (2 sütun => V = sqrt(chi2/n))."""
    lab = np.asarray(lab, int)
    y = np.asarray(y, int)
    n = len(y)
    if y.sum() in (0, n):
        return dict(chi2=np.nan, p=np.nan, V=np.nan)
    obs = chi2_stat(lab, y, K)
    cnt = 0
    for _ in range(n_perm):
        if chi2_stat(lab, rng.permutation(y), K) >= obs - 1e-12:
            cnt += 1
    return dict(chi2=obs, p=(1 + cnt) / (n_perm + 1), V=float(np.sqrt(obs / n)))


def medyan_iqr(x):
    q1, q2, q3 = np.percentile(x, [25, 50, 75])
    return q2, q3 - q1


# ----------------------------------------------------------------------------- değerlendirme
def degerlendir(factory, X, groups, n_splits, n_rep):
    pipe = factory()
    pipe.fit(X)
    ref = pipe.predict(X)
    sc = pipe.named_steps["scaler"]
    Xs = X if isinstance(sc, str) else sc.transform(X)
    sil_s = silhouette_samples(Xs, ref) if len(np.unique(ref)) > 1 else np.full(len(X), np.nan)
    sil_model = float(np.nanmean(sil_s))
    sil_ham = float(silhouette_score(X, ref)) if len(np.unique(ref)) > 1 else np.nan
    aris, aris_fold = [], []
    for r in range(n_rep):
        oof = np.empty(len(X), int)
        for tr, te in GroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED + r).split(X, groups=groups):
            p = factory()
            p.fit(X[tr])  # ölçekleyici + model yalnızca eğitim katmanında
            lab_tr, lab_te = p.predict(X[tr]), p.predict(X[te])
            # Küme numaraları katlar arasında keyfidir (label switching): katın etiketlerini,
            # YALNIZCA eğitim kısmının referansla çakışma tablosundan Macar algoritmasıyla hizala.
            M = np.bincount(lab_tr * K + ref[tr], minlength=K * K).reshape(K, K)
            ri, ci = linear_sum_assignment(-M)
            eslem = np.full(K, -1)
            eslem[ri] = ci
            oof[te] = eslem[lab_te]
            aris_fold.append(adjusted_rand_score(ref[te], lab_te))  # permütasyon-değişmez
        aris.append(adjusted_rand_score(ref, oof))
    return dict(ref=ref, sil_samples=sil_s, sil_model=sil_model, sil_ham=sil_ham,
                neg_frac=float((sil_s < 0).mean()), ari_mean=float(np.mean(aris)),
                ari_sd=float(np.std(aris, ddof=1)) if n_rep > 1 else np.nan,
                ari_fold=float(np.mean(aris_fold)))


def harcama_hazirla(tab):
    P = np.column_stack([tab[t].astype(float).values for _, t in HAFTA])
    Kd = np.column_stack([tab[k].values for k, _ in HAFTA])
    duz = (Kd == YEMEKHANE_KOD) & (P > 100)
    Pt = np.where(duz, 60.0, P)
    return Pt.mean(1), (Kd == YEMEKHANE_KOD).sum(1), int(duz.sum())


def dis_gecerlilik(lab, harcama, n_yem, vec_df, n_perm, rng):
    ks = sorted(np.unique(lab))
    grp = [harcama[lab == k] for k in ks]
    out = dict(kw=kruskal(grp))
    out["ozet"] = [dict(grup=int(k), n=int((lab == k).sum()), medyan=medyan_iqr(harcama[lab == k])[0],
                        iqr=medyan_iqr(harcama[lab == k])[1], yem_oran=float((n_yem[lab == k] > 0).mean())) for k in ks]
    pairs = []
    for a, b in itertools.combinations(ks, 2):
        xa, xb = harcama[lab == a], harcama[lab == b]
        U, p = stats.mannwhitneyu(xa, xb, alternative="two-sided")
        pairs.append(dict(a=int(a), b=int(b), U=float(U), p=float(p), rbc=float(2 * U / (len(xa) * len(xb)) - 1)))
    adj = holm([q["p"] for q in pairs]) if pairs else []
    for q, pa in zip(pairs, adj):
        q["p_holm"] = float(pa)
    out["pairs"] = pairs
    out["kw_yem_sayisi"] = kruskal([n_yem[lab == k] for k in ks])
    out["yem_var_yok"] = perm_chi2(lab, (n_yem > 0).astype(int), n_perm, rng)
    sp = []
    for c in VEKTOR_COLS:
        r, p = stats.spearmanr(vec_df[c].values, harcama)
        sp.append(dict(vektor=c, rho=float(r), p=float(p)))
    for s, pa in zip(sp, holm([s["p"] for s in sp])):
        s["p_holm"] = float(pa)
    out["spearman"] = sp
    return out


# ----------------------------------------------------------------------------- grafik (koyu tema)
def grafik(path, Xs, lab_disp, sil_s, harcama, baslik):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BG, TXT, TXT2, GRID = "#191919", "#efefef", "#9c9c9c", "#2e2e2e"
    COL = ["#338ced", "#e76624", "#00a888", "#d28e05"]  # koyu yüzeyde doğrulanmış kategorik slot 1-4
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6), facecolor=BG)
    for a in (a1, a2):
        a.set_facecolor(BG)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            a.spines[s].set_color(GRID)
        a.tick_params(colors=TXT2, labelsize=9)
        a.grid(color=GRID, lw=0.6, alpha=0.8)
        a.set_axisbelow(True)

    y0 = 0
    for k in range(K):
        v = np.sort(sil_s[lab_disp == k])
        a1.fill_betweenx(np.arange(y0, y0 + len(v)), 0, v, color=COL[k], edgecolor=BG, lw=0.4)
        a1.text(-0.02, y0 + len(v) / 2, f"Grup {k}\nn={len(v)}", color=TXT, fontsize=9, ha="right", va="center")
        y0 += len(v) + 6
    a1.axvline(np.nanmean(sil_s), color=TXT2, ls="--", lw=1)
    a1.axvline(0, color=TXT2, lw=0.8)
    a1.set_yticks([])
    a1.set_xlabel("silhouette_samples", color=TXT2)
    a1.set_title(f"Silhouette (ort. {np.nanmean(sil_s):.3f}, kesikli çizgi)", color=TXT, fontsize=11, loc="left")
    a1.grid(axis="y", visible=False)

    data = [harcama[lab_disp == k] for k in range(K)]
    bp = a2.boxplot(data, positions=range(K), widths=0.5, patch_artist=True, showfliers=False,
                    medianprops=dict(color=TXT, lw=1.6), whiskerprops=dict(color=TXT2, lw=1), capprops=dict(color=TXT2, lw=1))
    rng = np.random.default_rng(0)
    for k, patch in enumerate(bp["boxes"]):
        patch.set(facecolor=COL[k], alpha=0.35, edgecolor=COL[k], lw=1.2)
        a2.scatter(k + rng.uniform(-0.15, 0.15, len(data[k])), data[k], s=14, color=COL[k], edgecolor=BG, lw=0.4, alpha=0.9, zorder=3)
    a2.set_xticks(range(K))
    a2.set_xticklabels([f"Grup {k}\nn={len(data[k])}" for k in range(K)], color=TXT)
    a2.set_ylabel("D08–D10 ort. harcama (TL, temizlenmiş)", color=TXT2)
    a2.set_title("Dış geçerlilik: gerçek harcama", color=TXT, fontsize=11, loc="left")
    a2.grid(axis="x", visible=False)
    fig.suptitle(baslik, color=TXT, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=BG)
    plt.close(fig)


# ----------------------------------------------------------------------------- ana akış
def fmt_p(p):
    return "nan" if p != p else (f"{p:.2e}" if p < 1e-3 else f"{p:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long-csv", required=True)
    ap.add_argument("--out-dir", default="cikti")
    ap.add_argument("--detail", default="PAM|ham", help="ayrıntılı rapor/grafik modeli: <model>|<ham|std>")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--n-rep", type=int, default=5, help="GroupKFold tekrar sayısı (farklı karıştırma tohumu)")
    ap.add_argument("--n-perm", type=int, default=20000)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    L = []
    P = lambda s="": (print(s), L.append(s))

    tab, bilgi, t5 = vektor_tablosu(pd.read_csv(a.long_csv))
    X = tab[VEKTOR_COLS].values.astype(float)
    groups = tab["D00_Kullanici_ID"].astype(str).values
    harcama, n_yem, n_duz = harcama_hazirla(tab)
    rng = np.random.default_rng(SEED)

    P("# FastMood Aşama 1 - sağlık kontrolleri (K=4)\n")
    P("## 0. Veri")
    P(f"- Uzun format satırı: {bilgi['uzun_satir']} | oturum (db_id): {bilgi['oturum']} | benzersiz kullanıcı: {bilgi['benzersiz_kullanici']}")
    P(f"- Oturum başına satır sayısı (uzun formatta): {bilgi['satir_per_oturum']}  -> analiz oturum düzeyinde (1 satır/oturum) yapıldı")
    P(f"- Aynı kullanıcının birden çok oturumu: {bilgi['oturum'] - bilgi['benzersiz_kullanici']} fazla oturum (GroupKFold bu yüzden kullanıcıya göre gruplanır)")
    P(f"- D18 Top-5: ad-bazlı sayım ile kod-bazlı sayım uyuşmayan oturum = {t5['uyusmayan_oturum']} (0 olmalı)")
    P(f"- Yemekhane & fiyat>100 -> 60 TL düzeltmesi uygulanan (oturum x öğün) sayısı: {n_duz}")
    P(f"- Vektör özeti (Std): " + ", ".join(f"{c}={tab[c].std():.3f}" for c in VEKTOR_COLS))

    P("\n## 1-3. Model karşılaştırması (K=4)")
    P(f"OOF ARI = ARI(tam-veri etiketleri, {a.n_splits}-katlı GroupKFold OOF etiketleri), {a.n_rep} tekrar ort±sd. "
      f"Silhouette: 'model uzayı' = kümelemenin yapıldığı (ölçeklenmiş) uzay; 'ham' = [0,1] vektör uzayı (Öklid).")
    P("**Not:** tablo Silhouette'e göre model SEÇMEK için değil, sağlık kontrollerini görmek içindir (Goodhart).\n")
    rows, lab_store = [], {}
    for m in MODELLER:
        for o in OLCEKLEYICILER:
            r = degerlendir(pipe_factory(m, o), X, groups, a.n_splits, a.n_rep)
            sizes = sorted(np.bincount(r["ref"], minlength=K).tolist(), reverse=True)
            kw = kruskal([harcama[r["ref"] == k] for k in range(K)])
            rows.append(dict(model=m, olcek=o, boyutlar=str(sizes), min_n=min(sizes),
                             sil_model=r["sil_model"], sil_ham=r["sil_ham"], neg_oran=r["neg_frac"],
                             ari=r["ari_mean"], ari_sd=r["ari_sd"], ari_fold=r["ari_fold"], KW_H=kw["H"], KW_p=kw["p"]))
            lab_store[f"{m}|{o}"] = r
    T = pd.DataFrame(rows)
    T["K1_min_n>=20"] = np.where(T["min_n"] >= MIN_N, "GEÇTİ", "KALDI")
    T["K3_ARI>=0.85"] = np.where(T["ari"] >= ARI_ESIK, "GEÇTİ", "KALDI")
    T.to_csv(os.path.join(a.out_dir, "model_karsilastirma.csv"), index=False, encoding="utf-8-sig")
    P("| model | ölçek | boyutlar | min_n | K1 | Sil(model) | Sil(ham) | Sil<0 oranı | OOF ARI | kat-başı ARI | K3 | KW H | KW p |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in T.iterrows():
        P(f"| {r.model} | {r.olcek} | {r.boyutlar} | {r.min_n} | {r['K1_min_n>=20']} | {r.sil_model:.3f} | {r.sil_ham:.3f} | "
          f"{r.neg_oran:.3f} | {r.ari:.3f}±{r.ari_sd:.3f} | {r.ari_fold:.3f} | {r['K3_ARI>=0.85']} | {r.KW_H:.2f} | {fmt_p(r.KW_p)} |")

    # --- ayrıntı
    key = a.detail
    r = lab_store[key]
    sizes_order = np.argsort(-np.bincount(r["ref"], minlength=K), kind="stable")
    remap = {int(old): new for new, old in enumerate(sizes_order)}  # Grup 0 = en büyük (anlamsal içerik YOK)
    lab = np.array([remap[int(x)] for x in r["ref"]])
    dg = dis_gecerlilik(lab, harcama, n_yem, tab, a.n_perm, rng)

    P(f"\n## Ayrıntı: {key}  (Grup numaraları yalnızca boyuta göre sıralıdır; anlamsal etiket DEĞİLDİR)")
    P("\n### K2. silhouette_samples")
    sil_k = [(g, float(np.mean(r['sil_samples'][lab == g])), float(np.mean(r['sil_samples'][lab == g] < 0))) for g in range(K)]
    P(f"- Ortalama {r['sil_model']:.3f}; negatif oran {r['neg_frac']:.3f} (n={(r['sil_samples'] < 0).sum()}). Eşik verilmediği için GEÇTİ/KALDI yazılmadı.")
    P("- Grup bazında (ort. silhouette, negatif oran): " + "; ".join(f"G{g}: {m:.3f}, {n:.3f}" for g, m, n in sil_k))

    P("\n### K4. Dış geçerlilik (D08–D10 gerçek harcama)")
    kw = dg["kw"]
    P(f"- Kruskal–Wallis: H = {kw['H']:.3f}, p = {fmt_p(kw['p'])}, ε² = {kw['eps2']:.3f} (n={len(harcama)})")
    P("- Medyan [IQR] harcama (TL) ve Yemekhane'yi ≥1 kez seçen oranı: " +
      "; ".join(f"G{o['grup']} (n={o['n']}): {o['medyan']:.1f} [{o['iqr']:.1f}], yem={o['yem_oran']:.2f}" for o in dg["ozet"]))
    P("- İkili Mann–Whitney U (Holm–Bonferroni, 6 karşılaştırma; rbc = rank-biserial):")
    for q in dg["pairs"]:
        P(f"  - G{q['a']} vs G{q['b']}: U={q['U']:.0f}, p={fmt_p(q['p'])}, p_Holm={fmt_p(q['p_holm'])}, rbc={q['rbc']:+.2f}")
    y = dg["yem_var_yok"]
    P(f"- Yemekhane (D08–D10'da ≥1 kez) x küme: permütasyon χ² = {y['chi2']:.3f}, p = {fmt_p(y['p'])} ({a.n_perm} perm.), Cramér's V = {y['V']:.3f}")
    ky = dg["kw_yem_sayisi"]
    P(f"- Yemekhane sayısı (0–3) KW: H = {ky['H']:.3f}, p = {fmt_p(ky['p'])}")
    P("- Spearman ρ (vektör vs ort. harcama; Holm, 4 test): " + "; ".join(f"{s['vektor']}: ρ={s['rho']:+.3f}, p_Holm={fmt_p(s['p_holm'])}" for s in dg["spearman"]))

    # duyarlılık: kullanıcı başına ilk oturum
    ilk = tab.assign(_h=harcama).sort_values("db_id").drop_duplicates("D00_Kullanici_ID")
    idx = ilk.index.values
    kw1 = kruskal([harcama[idx][lab[idx] == k] for k in range(K)])
    P(f"- Duyarlılık (kullanıcı başına ilk oturum, n={len(idx)}): KW H = {kw1['H']:.3f}, p = {fmt_p(kw1['p'])}, ε² = {kw1['eps2']:.3f}")

    out = tab[["db_id", "D00_Kullanici_ID", "D01_Oturum_ID"] + VEKTOR_COLS].copy()
    out["Grup"] = ["Grup %d" % g for g in lab]
    out["harcama_temiz"] = harcama
    out.to_csv(os.path.join(a.out_dir, "etiketler_" + key.replace("|", "_") + ".csv"), index=False, encoding="utf-8-sig")
    grafik(os.path.join(a.out_dir, "saglik_" + key.replace("|", "_") + ".png"), None, lab, r["sil_samples"], harcama, f"FastMood Aşama 1 · {key} · K=4 · N={len(tab)}")
    open(os.path.join(a.out_dir, "saglik_raporu.md"), "w", encoding="utf-8").write("\n".join(L))
    print(f"\nKaydedildi: {a.out_dir}/")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
