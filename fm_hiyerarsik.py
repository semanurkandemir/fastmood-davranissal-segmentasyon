"""Aglomeratif (hiyerarşik) kümeleme + dendrogram.  Yalnızca AgglomerativeClustering / scipy linkage kullanılır.

Kullanım:
    python fm_hiyerarsik.py --long-csv veri/fastmood_senaryo_uzun_format_canli.csv --out-dir cikti [--k 4] [--linkage ward]
"""
import argparse
import os

import numpy as np
from scipy.cluster.hierarchy import cophenet, dendrogram, fcluster, linkage, set_link_color_palette
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score

import pandas as pd
from fm_vectors import VEKTOR_COLS, vektor_tablosu


def ogren(X, k=4, linkage_yontemi="ward"):
    """Öğrenme adımı: bağlantı matrisi Z (tam ağaç) + k küme etiketi + küme merkezleri."""
    Z = linkage(X, method=linkage_yontemi, metric="euclidean")          # (n-1, 4) birleştirme tablosu
    etiket = AgglomerativeClustering(n_clusters=k, linkage=linkage_yontemi).fit_predict(X)
    merkez = np.vstack([X[etiket == c].mean(0) for c in range(k)])     # yeni örnek için en yakın merkez
    return Z, etiket, merkez


def tahmin(Xyeni, merkez):
    """AgglomerativeClustering'in predict'i yoktur; yeni örnek en yakın küme merkezine atanır."""
    d = ((Xyeni[:, None, :] - merkez[None]) ** 2).sum(-1)
    return d.argmin(1)


def dendrogram_ciz(Z, k, yol, son_p=30):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BG, TXT, TXT2, GRID = "#191919", "#efefef", "#9c9c9c", "#2e2e2e"
    COL = ["#338ced", "#e76624", "#00a888", "#d28e05"]
    esik = (Z[-k, 2] + Z[-k + 1, 2]) / 2          # k kümeyi veren kesim yüksekliği (son k-1 birleşmenin altı)
    fig, ax = plt.subplots(figsize=(11, 5), facecolor=BG)
    ax.set_facecolor(BG)
    set_link_color_palette(COL)                     # koyu tema kategorik paleti
    dendrogram(Z, truncate_mode="lastp", p=son_p, color_threshold=esik, above_threshold_color=TXT2,
               leaf_rotation=90, leaf_font_size=8, show_contracted=True, ax=ax)
    ax.axhline(esik, color=TXT, lw=1, ls="--")
    ax.text(0.995, esik, f" k={k} kesimi", color=TXT, va="bottom", ha="right", transform=ax.get_yaxis_transform(), fontsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=TXT2)
    ax.grid(axis="y", color=GRID, lw=0.6, alpha=0.8)
    ax.set_ylabel("birleştirme mesafesi", color=TXT2)
    ax.set_xlabel(f"yaprak: son {son_p} birleşme (parantez = o dalda toplanan oturum sayısı)", color=TXT2)
    ax.set_title("Aglomeratif kümeleme dendrogramı", color=TXT, loc="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(yol, dpi=200, facecolor=BG)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long-csv", required=True)
    ap.add_argument("--out-dir", default="cikti")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--linkage", default="ward", choices=["ward", "average", "complete", "single"])
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    tab, _, _ = vektor_tablosu(pd.read_csv(a.long_csv))     # 1 satır = 1 oturum (5x tekrar yok)
    X = tab[VEKTOR_COLS].values.astype(float)               # 4 vektör zaten [0,1]; ölçekleme gerekmez

    Z, etiket, merkez = ogren(X, a.k, a.linkage)

    # --- doğrulamalar
    etiket_scipy = fcluster(Z, t=a.k, criterion="maxclust") - 1
    ari = adjusted_rand_score(etiket, etiket_scipy)         # sklearn ve scipy aynı ağacı kesiyor mu?
    coph = cophenet(Z, pdist(X))[0]                         # ağacın ikili mesafeleri koruma derecesi
    sil = silhouette_score(X, etiket)                       # Öklid, oturum düzeyi
    print(f"N={len(X)}  k={a.k}  bağlantı={a.linkage}")
    print(f"küme boyutları: {np.bincount(etiket).tolist()}")
    print(f"sklearn vs scipy ARI = {ari:.3f}  (1.000 beklenir)")
    print(f"kofenetik korelasyon = {coph:.3f}")
    print(f"Silhouette (Öklid)   = {sil:.3f}")

    dendrogram_ciz(Z, a.k, os.path.join(a.out_dir, "dendrogram.png"))
    print("dendrogram ->", os.path.join(a.out_dir, "dendrogram.png"))


if __name__ == "__main__":
    main()
