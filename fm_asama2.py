"""FastMood Aşama 2 - bağlam-koşullu 16 yemeklik öneri: P(yemek m | kullanıcı u, bağlam c).

Hedef  : senaryo yemeği (D24/27/30/33/36) -> 16 sınıf; satır = oturum x senaryo (5 satır/oturum).
Bağlam : senaryo (5), bütçe (TIGHT/NORMAL/FLEXIBLE), neden (5). Bunlar kullanıcının yemekten ÖNCE
         belirttiği girdiler kabul edilir (arayüz menüyü bütçe ve nedene göre süzdüğü için); bu
         varsayım doğrulanmadı, uygulama kodundan teyit edilmeli.
Kullanıcı: 4D davranış vektörü, GMM sonsal olasılıkları (hibrit), ham 20 özellik (üst sınır karşılaştırması).

Seçenek kümesi maskesi: arayüz bazı yemekleri bütçe/nedene göre göstermez (veride sıfır hücreler).
MaskedSoftmax, "bütçe b altında yemek m hiç seçilmediyse m, b'de mevcut değildir" kuralını YALNIZCA
EĞİTİM katmanından öğrenir; mevcut olmayan yemeğe log(eps) ceza verir (kesin sıfır değil, log-loss güvenliği).

Sızıntı politikası: ölçekleyici, GMM, KMeans, maske, C seçimi ve sıcaklık kalibrasyonu yalnızca eğitim
kullanıcılarında öğrenilir; dış katlar D00_Kullanici_ID ile gruplanır; C seçimi iç GroupKFold ile yapılır.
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
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from fm_katsayi_arama import VEC, ozellik_matrisleri
from fm_vectors import VEKTOR_COLS, vektor_tablosu

SEED = 42
NK = 16  # yemek sınıfı
YEMEK = ["borek", "bowl", "cig_kofte", "ev_yemekleri", "kebap", "lahmacun", "makarna", "patso", "pide",
         "pizza", "sandvic", "tantuni", "tavuk_doner", "tavuk_pilav", "tost", "yemekhane"]
BUTCE = {"TIGHT": 0, "NORMAL": 1, "FLEXIBLE": 2}
NEDEN = {"comfy_seat": 0, "low_price": 1, "max_taste": 2, "speed_near": 3, "try_new": 4}
SCEN = ["Stres", "Yorgun", "Keyif", "Yagmur", "Lab"]
C_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
# ham X yerleşimi: [scen, b, r, V0..V3, raw0..raw19, alt(4x16 yemek tercih sayıları)]
I_SCEN, I_B, I_R, I_V, I_RAW, I_ALT = 0, 1, 2, slice(3, 7), slice(7, 27), slice(27, 91)  # ALT = hist16, champ16, final16, plan16


# ----------------------------------------------------------------------------- veri
def veri_hazirla(long_csv):
    dl = pd.read_csv(long_csv)
    tab, bilgi, _ = vektor_tablosu(dl)
    F = ozellik_matrisleri(tab)
    raw = np.hstack([F[v] for v in VEC])  # 20 ham özellik (oturum düzeyi)
    idx = {db: i for i, db in enumerate(tab["db_id"].values)}
    si = dl["db_id"].map(idx).values
    scen = dl[SCEN].values.argmax(1)
    b = dl["Senaryo_Butce"].map(BUTCE).values
    r = dl["Senaryo_Neden"].map(NEDEN).values
    assert not (pd.isna(b).any() or pd.isna(r).any())
    n_s = len(tab)
    hist, champ, final, plan = (np.zeros((n_s, NK)) for _ in range(4))
    for i, rw in tab.reset_index(drop=True).iterrows():
        for c in ("D08_Gecen_Hafta_1_kod", "D09_Gecen_Hafta_2_kod", "D10_Gecen_Hafta_3_kod"):
            hist[i, int(rw[c])] += 1
        champ[i, int(rw["D12_Quizei_Sampiyon_kod"])] = 1
        final[i, int(rw["D13_Quizei_Finalist_kod"])] = 1
        for c in ("D18_Pzt_Yemek_kod", "D18_Sal_Yemek_kod", "D18_Car_Yemek_kod", "D18_Per_Yemek_kod", "D18_Cum_Yemek_kod"):
            plan[i, int(rw[c])] += 1
    alt = np.hstack([hist, champ, final, plan])
    X = np.column_stack([scen, b, r, tab[VEKTOR_COLS].values[si], raw[si], alt[si]]).astype(float)
    y = dl["Senaryo_Yemek_Kod"].values.astype(int)
    users = dl["D00_Kullanici_ID"].astype(str).values
    return X, y, users, bilgi


# ----------------------------------------------------------------------------- model
class MaskedSoftmax(BaseEstimator, ClassifierMixin):
    """Çok sınıflı lojistik regresyon + öğrenilmiş seçenek kümesi maskesi.
    X'in SON İKİ sütunu tamsayı kodlu [bütçe, neden]'dir (öznitelik değil, maske için).
    Amaç (sklearn LogisticRegression ile aynı ölçek): C·Σ NLL + 0.5·||W||² + 0.5·intercept_pen·||b||²."""

    def __init__(self, C=1.0, eps=1e-3, floor=1e-4, intercept_pen=1e-2, use_mask=True, max_iter=2000, n_alt=0, gamma_pen=1e-2):
        self.n_alt = n_alt
        self.gamma_pen = gamma_pen
        self.C = C
        self.eps = eps
        self.floor = floor
        self.intercept_pen = intercept_pen
        self.use_mask = use_mask
        self.max_iter = max_iter

    def _offset(self, b, r):
        if not self.use_mask:
            return np.zeros((len(b), NK))
        ok = self.avail_b_[b] & self.avail_r_[r]
        return np.where(ok, 0.0, np.log(self.eps))

    def fit(self, X, y):
        X = np.asarray(X, float)
        b, r, y = X[:, -2].astype(int), X[:, -1].astype(int), np.asarray(y).astype(int)
        A = self.n_alt
        n = len(X)
        p = X.shape[1] - 2 - A * NK
        Xf = X[:, :p]
        Za = X[:, p:p + A * NK].reshape(n, A, NK)  # alternatife özgü özellikler (n, A, 16)
        self.avail_b_ = np.zeros((3, NK), bool)
        self.avail_r_ = np.zeros((5, NK), bool)
        self.avail_b_[b, y] = True
        self.avail_r_[r, y] = True
        off = self._offset(b, r)
        ar = np.arange(n)
        Y = np.zeros((n, NK))
        Y[ar, y] = 1.0

        def fun(theta):
            W = theta[:p * NK].reshape(p, NK)
            b0 = theta[p * NK:p * NK + NK]
            g = theta[p * NK + NK:]
            Z = Xf @ W + b0 + off + (np.einsum("nam,a->nm", Za, g) if A else 0.0)
            lse = logsumexp(Z, axis=1)
            loss = (-self.C * (Z[ar, y] - lse).sum() + 0.5 * (W ** 2).sum() + 0.5 * self.intercept_pen * (b0 ** 2).sum()
                    + 0.5 * self.gamma_pen * (g ** 2).sum())
            Pm = np.exp(Z - lse[:, None])
            G = self.C * (Pm - Y)
            gW = Xf.T @ G + W
            gb = G.sum(0) + self.intercept_pen * b0
            gg = (np.einsum("nam,nm->a", Za, G) + self.gamma_pen * g) if A else np.zeros(0)
            return loss, np.concatenate([gW.ravel(), gb, gg])

        res = minimize(fun, np.zeros(p * NK + NK + A), jac=True, method="L-BFGS-B",
                       options=dict(maxiter=self.max_iter, maxfun=self.max_iter * 2, ftol=1e-12, gtol=1e-8))
        self.W_ = res.x[:p * NK].reshape(p, NK)
        self.b_ = res.x[p * NK:p * NK + NK]
        self.g_ = res.x[p * NK + NK:]
        self.p_ = p
        self.classes_ = np.arange(NK)
        self.converged_ = bool(res.success)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, float)
        b, r = X[:, -2].astype(int), X[:, -1].astype(int)
        n, p, A = len(X), self.p_, self.n_alt
        Z = X[:, :p] @ self.W_ + self.b_ + self._offset(b, r)
        if A:
            Z = Z + np.einsum("nam,a->nm", X[:, p:p + A * NK].reshape(n, A, NK), self.g_)
        P = np.exp(Z - logsumexp(Z, axis=1, keepdims=True))
        return (1 - self.floor) * P + self.floor / NK


class Ozellik(BaseEstimator, TransformerMixin):
    """Ham X -> özellik matrisi (+ son iki sütun: bütçe, neden kodu). Ölçekleyici/GMM/KMeans yalnızca fit verisinde."""

    def __init__(self, bag="ana", vec=False, inter=False, gmm=False, hard=False, raw=False, gmm_cov="spherical",
                 tier=None, pref=None, wctx=True):
        self.tier = tier      # None | "ctx" (tier x [1,b,r]) | "user" (tier x [1,b,r,V])
        self.pref = pref      # None | "duz" (4 ortak katsayı) | "r" (4 x [1, neden one-hot])
        self.wctx = wctx      # False ise bağlam one-hot'ları W yoluna konmaz (yalnız alt-özellikler)
        self.bag = bag
        self.vec = vec
        self.inter = inter
        self.gmm = gmm
        self.hard = hard
        self.raw = raw
        self.gmm_cov = gmm_cov

    def fit(self, X, y=None):
        V = X[:, I_V]
        if self.tier:  # fiyat kademesi: yemeğin göründüğü EN DÜŞÜK bütçe düzeyi (eğitim katmanından): 0 ucuz, 1 orta, 2 pahalı
            ab = np.zeros((3, NK), bool)
            ab[X[:, I_B].astype(int), np.asarray(y).astype(int)] = True
            first = np.where(ab.any(0), ab.argmax(0), 1)  # hiç görülmeyen sınıf: orta
            self.tier_ = first / 2.0
        self.sv_ = StandardScaler().fit(V)
        if self.raw:
            self.sr_ = StandardScaler().fit(X[:, I_RAW])
        if self.gmm:
            self.gm_ = GaussianMixture(4, covariance_type=self.gmm_cov, reg_covar=1e-2, n_init=10, random_state=SEED).fit(V)
        if self.hard:
            self.km_ = KMeans(4, n_init=10, random_state=SEED).fit(V)
        return self

    def transform(self, X):
        s, b, r = X[:, I_SCEN].astype(int), X[:, I_B].astype(int), X[:, I_R].astype(int)
        oh = lambda a, k: np.eye(k)[a]
        blocks = [oh(s, 5), oh(b, 3), oh(r, 5)] if self.wctx else []
        if self.bag == "cift":  # çiftli bağlam etkileşimleri: senaryo x neden, bütçe x neden, senaryo x bütçe
            blocks += [(oh(s, 5)[:, :, None] * oh(r, 5)[:, None, :]).reshape(len(X), -1),
                       (oh(b, 3)[:, :, None] * oh(r, 5)[:, None, :]).reshape(len(X), -1),
                       (oh(s, 5)[:, :, None] * oh(b, 3)[:, None, :]).reshape(len(X), -1)]
        Vs = self.sv_.transform(X[:, I_V])
        if self.vec:
            blocks.append(Vs)
        if self.inter:
            blocks.append((Vs[:, :, None] * oh(r, 5)[:, None, :]).reshape(len(X), -1))
            blocks.append((Vs[:, :, None] * oh(b, 3)[:, None, :]).reshape(len(X), -1))
        if self.gmm:
            blocks.append(self.gm_.predict_proba(X[:, I_V]))
        if self.hard:
            blocks.append(oh(self.km_.predict(X[:, I_V]), 4))
        if self.raw:
            blocks.append(self.sr_.transform(X[:, I_RAW]))
        alts = []
        n = len(X)
        if self.tier:
            cols = [np.ones((n, 1)), oh(b, 3), oh(r, 5)] + ([Vs] if self.tier == "user" else [])
            U = np.hstack(cols)  # (n, q)
            alts.append((self.tier_[None, None, :] * U[:, :, None]))  # (n, q, 16)
        if self.pref:
            hist, champ, final, plan = (X[:, I_ALT][:, k * NK:(k + 1) * NK] for k in range(4))
            Pf = np.stack([hist / 3.0, champ, final, plan / 5.0], axis=1)  # (n, 4, 16)
            if self.pref == "r":
                Ur = np.hstack([np.ones((n, 1)), oh(r, 5)])  # (n, 6)
                Pf = (Ur[:, :, None, None] * Pf[:, None, :, :]).reshape(n, -1, NK)
            alts.append(Pf)
        self.n_alt_ = int(sum(a.shape[1] for a in alts))
        Z = np.concatenate([a.reshape(n, -1) for a in alts], axis=1) if alts else np.zeros((n, 0))
        return np.hstack(blocks + [Z, b[:, None].astype(float), r[:, None].astype(float)])


MODELLER = {  # ad -> Ozellik parametreleri
    "ctx": dict(),
    "ctx(çift)": dict(bag="cift"),
    "ctx+V": dict(vec=True),
    "ctx+V+GMM (hibrit)": dict(vec=True, gmm=True),
    "ctx+V+GMM+etkileşim": dict(vec=True, gmm=True, inter=True),
    "ctx+sert küme": dict(hard=True),
    "ctx+ham 20 özellik": dict(raw=True),
    "ctx(çift)+V+GMM": dict(bag="cift", vec=True, gmm=True),
    # --- alternatife özgü ortak katsayılı (conditional logit) aileler ---
    "A1 ctx+kademe×(b,r)": dict(tier="ctx"),
    "A2 ctx+kademe×(b,r,V)": dict(tier="user"),
    "B1 ctx+tercih(4)": dict(pref="duz"),
    "B2 ctx+tercih×neden": dict(pref="r"),
    "B3 ctx+tercih+kademe×(b,r,V)": dict(pref="duz", tier="user"),
    "B4 ctx+tercih+V+GMM": dict(pref="duz", vec=True, gmm=True),
}


# ----------------------------------------------------------------------------- metrikler
def ece_topluk(P, y, n_bins=10):
    conf, acc = P.max(1), (P.argmax(1) == y).astype(float)
    o = np.argsort(conf)
    bins = np.array_split(o, n_bins)
    return float(sum(len(i) / len(y) * abs(acc[i].mean() - conf[i].mean()) for i in bins)), bins, conf, acc


def metrikler(P, y):
    n = len(y)
    ar = np.arange(n)
    Y = np.zeros_like(P)
    Y[ar, y] = 1
    ece, _, _, _ = ece_topluk(P, y)
    return dict(logloss=float(-np.log(P[ar, y]).mean()), top1=float((P.argmax(1) == y).mean()),
                top3=float((np.argsort(-P, 1)[:, :3] == y[:, None]).any(1).mean()),
                brier=float(((P - Y) ** 2).sum(1).mean()), ece=ece)


# ----------------------------------------------------------------------------- CV
def kat_calistir(Xtr, ytr, gtr, Xte, ozel_par, seed, ic_kat=3, sicaklik=False):
    """Bir dış kat: iç GroupKFold ile C seç, eğitim kullanıcılarında yeniden eğit, test için tahmin et."""
    skor = {}
    ic = list(GroupKFold(ic_kat, shuffle=True, random_state=seed).split(Xtr, groups=gtr))
    for C in C_GRID:
        ls = []
        for a, v in ic:
            f = Ozellik(**ozel_par).fit(Xtr[a], ytr[a])
            Ta = f.transform(Xtr[a])
            m = MaskedSoftmax(C=C, n_alt=f.n_alt_).fit(Ta, ytr[a])
            P = m.predict_proba(f.transform(Xtr[v]))
            ls.append(-np.log(P[np.arange(len(v)), ytr[v]]).sum())
        skor[C] = sum(ls) / len(ytr)
    Cb = min(skor, key=skor.get)
    f = Ozellik(**ozel_par).fit(Xtr, ytr)
    Tt = f.transform(Xtr)
    m = MaskedSoftmax(C=Cb, n_alt=f.n_alt_).fit(Tt, ytr)
    P = m.predict_proba(f.transform(Xte))
    out = dict(P=P, C=Cb, kayip=m.converged_, gamma=m.g_)
    if sicaklik:  # sıcaklık kalibrasyonu: P^(1/T) normalize; T iç OOF tahminlerinden (yalnızca eğitim kullanıcıları)
        oof = np.zeros((len(ytr), NK))
        for a, v in ic:
            fi = Ozellik(**ozel_par).fit(Xtr[a], ytr[a])
            Ti = fi.transform(Xtr[a])
            oof[v] = MaskedSoftmax(C=Cb, n_alt=fi.n_alt_).fit(Ti, ytr[a]).predict_proba(fi.transform(Xtr[v]))
        out["T"] = T_bul(oof, ytr)
        out["P_cal"] = guc(P, out["T"])
    return out


def guc(P, T):
    L = np.log(P) / T
    L -= L.max(1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(1, keepdims=True)


def T_bul(P, y):
    ar = np.arange(len(y))
    f = lambda t: -np.log(guc(P, t)[ar, y]).mean()
    ts = np.exp(np.linspace(np.log(0.4), np.log(4.0), 61))
    t0 = ts[np.argmin([f(t) for t in ts])]
    from scipy.optimize import minimize_scalar
    return float(minimize_scalar(f, bounds=(t0 / 1.1, t0 * 1.1), method="bounded").x)


def cv_model(X, y, users, ozel_par, n_rep, n_jobs, sicaklik=False, seed0=SEED):
    gorev = []
    for rep in range(n_rep):
        for f, (tr, te) in enumerate(GroupKFold(5, shuffle=True, random_state=seed0 + rep).split(X, groups=users)):
            gorev.append((rep, tr, te))
    sonuc = Parallel(n_jobs=n_jobs)(
        delayed(kat_calistir)(X[tr], y[tr], users[tr], X[te], ozel_par, seed0 + 100 * rep + 1, 3, sicaklik) for rep, tr, te in gorev)
    P = np.zeros((n_rep, len(y), NK))
    Pc = np.zeros_like(P) if sicaklik else None
    Cs, Ts = [], []
    for (rep, tr, te), s in zip(gorev, sonuc):
        P[rep, te] = s["P"]
        Cs.append(s["C"])
        if sicaklik:
            Pc[rep, te] = s["P_cal"]
            Ts.append(s["T"])
    return P, Pc, Cs, Ts


# ----------------------------------------------------------------------------- referanslar
def referans_olasiliklari(X, y, users, n_rep, seed0=SEED):
    """R0 tekdüze, R1 genel sıklık, R2 maske+tekdüze, R3 maske+popülerlik(MLE)  - hepsi OOF."""
    out = {k: np.zeros((n_rep, len(y), NK)) for k in ("R0 tekdüze(16)", "R1 genel sıklık", "R2 maske+tekdüze", "R3 maske+popülerlik")}
    b, r = X[:, I_B].astype(int), X[:, I_R].astype(int)
    for rep in range(n_rep):
        for tr, te in GroupKFold(5, shuffle=True, random_state=seed0 + rep).split(X, groups=users):
            out["R0 tekdüze(16)"][rep, te] = 1.0 / NK
            cnt = np.bincount(y[tr], minlength=NK) + 0.5
            out["R1 genel sıklık"][rep, te] = cnt / cnt.sum()
            m = MaskedSoftmax(C=1.0)
            Xt = np.column_stack([np.zeros((len(tr), 0)), b[tr], r[tr]])
            m.fit(Xt, y[tr])
            ok = m.avail_b_[b[te]] & m.avail_r_[r[te]]
            P2 = np.where(ok, 1.0, m.eps)
            out["R2 maske+tekdüze"][rep, te] = P2 / P2.sum(1, keepdims=True)
            out["R3 maske+popülerlik"][rep, te] = m.predict_proba(np.column_stack([np.zeros((len(te), 0)), b[te], r[te]]))
    return out


# ----------------------------------------------------------------------------- öz-sınama
def oz_sinama(X, y, users):
    print("== ÖZ-SINAMA ==")
    from scipy.optimize import check_grad
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(0)
    # 1) türev kontrolü (sonlu farklar), maske açık
    n, p = 60, 4
    Xs = np.column_stack([rng.normal(size=(n, p)), rng.integers(0, 3, n), rng.integers(0, 5, n)])
    ys = rng.integers(0, NK, n)
    m = MaskedSoftmax(C=0.7, intercept_pen=0.3).fit(Xs, ys)
    Xf, b, r = Xs[:, :-2], Xs[:, -2].astype(int), Xs[:, -1].astype(int)
    off = m._offset(b, r)
    Y = np.zeros((n, NK)); Y[np.arange(n), ys] = 1

    def fun(t):
        W = t[:p * NK].reshape(p, NK); b0 = t[p * NK:]
        Z = Xf @ W + b0 + off
        return -0.7 * (Z[np.arange(n), ys] - logsumexp(Z, axis=1)).sum() + 0.5 * (W ** 2).sum() + 0.15 * (b0 ** 2).sum()

    def jac(t):
        W = t[:p * NK].reshape(p, NK); b0 = t[p * NK:]
        Z = Xf @ W + b0 + off
        Pm = np.exp(Z - logsumexp(Z, axis=1, keepdims=True))
        G = 0.7 * (Pm - Y)
        return np.concatenate([(Xf.T @ G + W).ravel(), G.sum(0) + 0.3 * b0])

    t0 = rng.normal(size=p * NK + NK) * 0.1
    gerr = check_grad(fun, jac, t0)
    print(f"1) analitik türev vs sonlu fark: ||fark|| = {gerr:.2e} (≈1e-6 ve altı beklenir)")
    assert gerr < 1e-4
    # 1b) alternatife özgü ortak katsayılar: çözümde sonlu-fark gradyanı ≈ 0 ve predict_proba bağımsız yeniden hesapla aynı mı
    A = 3
    Zq = rng.normal(size=(n, A, NK))
    Xa = np.column_stack([Xs[:, :p], Zq.reshape(n, -1), Xs[:, -2:]])
    C0, ip, gp = 0.7, 0.3, 0.2
    ma = MaskedSoftmax(C=C0, intercept_pen=ip, gamma_pen=gp, n_alt=A, floor=0.0).fit(Xa, ys)
    offa = ma._offset(Xa[:, -2].astype(int), Xa[:, -1].astype(int))

    def fun_a(t):
        W = t[:p * NK].reshape(p, NK); b0 = t[p * NK:p * NK + NK]; g = t[p * NK + NK:]
        Z = Xa[:, :p] @ W + b0 + offa + np.einsum("nam,a->nm", Zq, g)
        return (-C0 * (Z[np.arange(n), ys] - logsumexp(Z, axis=1)).sum() + 0.5 * (W ** 2).sum() + 0.5 * ip * (b0 ** 2).sum() + 0.5 * gp * (g ** 2).sum())

    th = np.concatenate([ma.W_.ravel(), ma.b_, ma.g_])
    ng = np.array([(fun_a(th + 1e-6 * e) - fun_a(th - 1e-6 * e)) / 2e-6 for e in np.eye(len(th))])
    Zc = Xa[:, :p] @ ma.W_ + ma.b_ + offa + np.einsum("nam,a->nm", Zq, ma.g_)
    Pc = np.exp(Zc - logsumexp(Zc, axis=1, keepdims=True))
    print(f"1b) alt-özellikli çözümde ||∇|| (sonlu fark) = {np.abs(ng).max():.2e} (≈0 beklenir); predict_proba vs bağımsız hesap: maks |ΔP| = {np.abs(ma.predict_proba(Xa) - Pc).max():.2e}; γ = {ma.g_.round(3).tolist()}")
    assert np.abs(ng).max() < 1e-3 and np.abs(ma.predict_proba(Xa) - Pc).max() < 1e-9
    # 2) sklearn LogisticRegression ile eşdeğerlik (maske kapalı, kesişim cezasız, tüm sınıflar mevcut)
    n2 = 400
    Xl = rng.normal(size=(n2, 3))
    yl = np.concatenate([np.arange(NK), rng.integers(0, NK, n2 - NK)])
    Xl_ = np.column_stack([Xl, np.zeros(n2), np.zeros(n2)])
    mine = MaskedSoftmax(C=0.5, use_mask=False, intercept_pen=0.0, floor=0.0).fit(Xl_, yl)
    sk = LogisticRegression(C=0.5, max_iter=10000, tol=1e-10).fit(Xl, yl)
    fark = np.abs(mine.predict_proba(Xl_) - sk.predict_proba(Xl)).max()
    print(f"2) MaskedSoftmax(maske kapalı) vs sklearn LogisticRegression: maks |ΔP| = {fark:.2e} (≈0 beklenir)")
    assert fark < 1e-4
    # 3) maske: eğitimde hiç görülmeyen (bütçe, yemek) çiftine eps ağırlığı
    Xm = np.column_stack([np.zeros((30, 0)), np.zeros(30), np.zeros(30)])
    ym = np.array([0, 1, 2] * 10)
    mm = MaskedSoftmax(C=10).fit(Xm, ym)
    pm = mm.predict_proba(Xm[:1])[0]
    print(f"3) maske: görülen sınıflar P={pm[:3].round(3).tolist()}, görülmeyen ort P={pm[3:].mean():.2e}")
    assert pm[:3].min() > 0.3 and pm[3:].max() < 1e-2
    # 4) etiket-karıştırma boş modeli: sızıntı varsa log-loss, tekdüze referansın (ln16) belirgin altına iner
    yp = np.random.default_rng(1).permutation(y)  # etiketler tüm satırlar arasında karıştırılır
    for ad_, par in (("vec+gmm", dict(vec=True, gmm=True)), ("tercih+kademe×(b,r,V)", dict(pref="duz", tier="user")),
                     ("tercih×neden", dict(pref="r"))):
        P, _, _, _ = cv_model(X, yp, users, par, 1, 4)
        ll = metrikler(P[0], yp)["logloss"]
        print(f"4) etiket-karıştırma boş modeli [{ad_}]: OOF log-loss = {ll:.3f} (sızıntı yoksa ≳ sınıf entropisi ≈ 2.55; ln16 = {np.log(16):.3f})")
        assert ll > 2.5
    print("== ÖZ-SINAMA TAMAM ==\n")


# ----------------------------------------------------------------------------- ana akış
def kullanici_kaybi(P, y, users, ulist):
    """Her kullanıcı için ortalama log-loss (tekrarlar üzerinden ortalama) -> eşleştirilmiş karşılaştırma birimi."""
    l = -np.log(P[:, np.arange(len(y)), y])  # (rep, n)
    l = l.mean(0)
    return np.array([l[users == u].mean() for u in ulist])


def boot_ci(x, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    return np.percentile(rng.choice(x, (B, len(x))).mean(1), [2.5, 97.5])


# ----------------------------------------------------------------------------- kalibrasyon
KAL_MODELLER = ["ctx", "ctx(çift)", "A1 ctx+kademe×(b,r)"]


def top3_kalibrasyon(P, y, n_bins=10):
    """Top-3 kümesi için: tahmin edilen toplam kütle (en büyük 3 olasılığın toplamı) vs isabet oranı; eşit kütleli kutular."""
    kut = np.sort(P, 1)[:, -3:].sum(1)
    isabet = (np.argsort(-P, 1)[:, :3] == y[:, None]).any(1).astype(float)
    bins = np.array_split(np.argsort(kut), n_bins)
    ece3 = float(sum(len(i) / len(y) * abs(isabet[i].mean() - kut[i].mean()) for i in bins))
    return ece3, bins, kut, isabet


def ece_null(P, kind="top1", n_sim=300, seed=0):
    """Model MÜKEMMEL kalibre olsaydı (etiket ~ modelin kendi P'si) beklenen ECE: sonlu örneklem yanlılığı tabanı."""
    rng = np.random.default_rng(seed)
    cum = P.cumsum(1)
    v = []
    for _ in range(n_sim):
        ys = np.minimum((rng.random((len(P), 1)) > cum).sum(1), NK - 1)
        v.append(ece_topluk(P, ys)[0] if kind == "top1" else top3_kalibrasyon(P, ys)[0])
    return float(np.mean(v)), float(np.std(v, ddof=1))


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    m = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return m - h, m + h


def kal_sekli(path, y, Ph, Pk, ad, T):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BG, TXT, TXT2, GRID = "#191919", "#efefef", "#9c9c9c", "#2e2e2e"
    C1, C2 = "#338ced", "#e76624"
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8), facecolor=BG)
    for ax, kind in zip(axs, ("top1", "top3")):
        ax.set_facecolor(BG)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID)
        ax.tick_params(colors=TXT2)
        ax.grid(color=GRID, lw=0.6, alpha=0.8)
        lim = (0.0, 1.0) if kind == "top3" else (0.0, 0.8)
        ax.plot(lim, lim, color=TXT2, lw=1, ls="--", label="mükemmel kalibrasyon")
        for P, col, et in ((Ph, C1, "ham"), (Pk, C2, f"sıcaklık ölçekli (T={T:.2f})")):
            if kind == "top1":
                e, bins, conf, acc = ece_topluk(P, y)
            else:
                e, bins, conf, acc = top3_kalibrasyon(P, y)
            xs = np.array([conf[i].mean() for i in bins])
            ys = np.array([acc[i].mean() for i in bins])
            ci = np.array([wilson(acc[i].sum(), len(i)) for i in bins])
            ax.errorbar(xs, ys, yerr=[ys - ci[:, 0], ci[:, 1] - ys], fmt="o-", color=col, ms=5, lw=1.4, elinewidth=0.9,
                        capsize=2, label=f"{et}; ECE={e:.3f}")
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_xlabel("tahmin edilen olasılık (kutu ortalaması)", color=TXT2)
        ax.set_ylabel("gözlenen isabet oranı", color=TXT2)
        ax.set_title("En olası yemek (Top-1) güvenilirliği" if kind == "top1" else "Top-3 kümesi güvenilirliği", color=TXT, fontsize=11, loc="left")
        ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TXT, fontsize=8, loc="upper left")
    fig.suptitle(f"{ad}: dış-örnek (OOF, tekrar 0) güvenilirlik; eşit kütleli 10 kutu, Wilson %95 GA", color=TXT, fontsize=10, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=200, facecolor=BG)
    plt.close(fig)


def _gamma_boot(X, y, users, C, b_seed):
    rng = np.random.default_rng(b_seed)
    ul = np.unique(users)
    sec = rng.choice(ul, len(ul))
    idx = np.concatenate([np.where(users == u)[0] for u in sec])
    f = Ozellik(pref="duz").fit(X[idx], y[idx])
    T = f.transform(X[idx])  # n_alt_ transform içinde belirlenir
    return MaskedSoftmax(C=C, n_alt=f.n_alt_).fit(T, y[idx]).g_


def gamma_tani(X, y, users, C, n_boot=200, n_jobs=4):
    f = Ozellik(pref="duz").fit(X, y)
    T = f.transform(X)
    g0 = MaskedSoftmax(C=C, n_alt=f.n_alt_).fit(T, y).g_
    gb = np.array(Parallel(n_jobs=n_jobs)(delayed(_gamma_boot)(X, y, users, C, 1000 + i) for i in range(n_boot)))
    return g0, np.percentile(gb, [2.5, 97.5], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long-csv", required=True)
    ap.add_argument("--out-dir", default="cikti")
    ap.add_argument("--n-rep", type=int, default=3)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    X, y, users, bilgi = veri_hazirla(a.long_csv)
    oz_sinama(X, y, users)
    if a.self_test:
        return
    L = []
    P_ = lambda s="": (print(s), L.append(s))
    ulist = np.unique(users)
    P_("# FastMood Aşama 2 - OOF log-loss, Top-3, kalibrasyon\n")
    P_(f"{len(y)} satır = {bilgi['oturum']} oturum x 5 senaryo; {len(ulist)} kullanıcı; {a.n_rep} x 5-katlı GroupKFold (kullanıcıya göre).")

    t0 = time.time()
    tum = referans_olasiliklari(X, y, users, a.n_rep)
    ayrinti = {}
    for ad, par in MODELLER.items():
        P, _, Cs, _ = cv_model(X, y, users, par, a.n_rep, a.n_jobs)
        tum[ad] = P
        ayrinti[ad] = Cs
    P_(f"(model eğitim süresi {time.time() - t0:.0f} sn)\n")

    ref = "R3 maske+popülerlik"
    ukl = {k: kullanici_kaybi(P, y, users, ulist) for k, P in tum.items()}
    P_("## Tablo 1 - dış-örnek (OOF) metrikler; tekrarlar üzerinden ortalama ± sd")
    P_(f"Δ = log-loss farkı, referans '{ref}' (negatif = daha iyi); eşleştirilmiş birim = kullanıcı. Wilcoxon ve bootstrap GA yaklaşık (aynı bölünmelerden tekrar).\n")
    P_("| model | log-loss | Top-1 | Top-3 | Brier | ECE | Δ log-loss vs ref [%95 GA] | Wilcoxon p |")
    P_("|---|---|---|---|---|---|---|---|")
    satirlar = {}
    for k, P in tum.items():
        M = [metrikler(P[i], y) for i in range(a.n_rep)]
        mm = {m: (np.mean([q[m] for q in M]), np.std([q[m] for q in M], ddof=1) if a.n_rep > 1 else np.nan) for m in M[0]}
        d = ukl[k] - ukl[ref]
        if k == ref:
            dtxt, pw = "–", np.nan
        else:
            lo, hi = boot_ci(d)
            try:
                pw = stats.wilcoxon(d).pvalue
            except ValueError:
                pw = np.nan
            dtxt = f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
        satirlar[k] = mm
        P_(f"| {k} | {mm['logloss'][0]:.3f}±{mm['logloss'][1]:.3f} | {mm['top1'][0]:.3f} | {mm['top3'][0]:.3f} | {mm['brier'][0]:.3f} | {mm['ece'][0]:.3f} | {dtxt} | {pw:.3g} |")
    P_("\nSeçilen C (dış katlar boyunca medyan): " + "; ".join(f"{k}: {np.median(v):g}" for k, v in ayrinti.items()))

    # ------------------------------------------------------------ kalibrasyon bölümü
    P_("\n## Tablo 2 - kalibrasyon: ham vs sıcaklık ölçekli (T yalnızca eğitim kullanıcılarının iç-OOF tahminlerinden)")
    P_("ECE: eşit kütleli 10 kutu. 'taban' = model mükemmel kalibre olsaydı (etiket ~ kendi P'si) beklenen ECE (n=1245'te sonlu-örneklem yanlılığı; 300 benzetim, ort ± sd). "
       "Ham ECE tabanın yanında yorumlanmalı.\n")
    P_("| model | durum | log-loss | Top-3 | ECE (Top-1) | ECE taban (Top-1) | ECE (Top-3 kümesi) | ECE taban (Top-3) | T medyan [min, maks] |")
    P_("|---|---|---|---|---|---|---|---|---|")
    kal_sonuc = {}
    for ad in KAL_MODELLER:
        P, Pc, Cs, Ts = cv_model(X, y, users, MODELLER[ad], a.n_rep, a.n_jobs, sicaklik=True)
        fark = np.abs(P - tum[ad]).max()
        print(f"   [{ad}] ham tahmin, 1. çalıştırma ile aynı mı? maks |ΔP| = {fark:.1e}")
        kal_sonuc[ad] = (P, Pc, Ts)
        for dur, Q in (("ham", P), ("sıcaklık", Pc)):
            M = [metrikler(Q[i], y) for i in range(a.n_rep)]
            e3 = [top3_kalibrasyon(Q[i], y)[0] for i in range(a.n_rep)]
            n1 = ece_null(Q[0], "top1")
            n3 = ece_null(Q[0], "top3")
            tt = f"{np.median(Ts):.2f} [{min(Ts):.2f}, {max(Ts):.2f}]" if dur == "sıcaklık" else "–"
            P_(f"| {ad} | {dur} | {np.mean([m['logloss'] for m in M]):.3f} | {np.mean([m['top3'] for m in M]):.3f} | "
               f"{np.mean([m['ece'] for m in M]):.3f} | {n1[0]:.3f}±{n1[1]:.3f} | {np.mean(e3):.3f} | {n3[0]:.3f}±{n3[1]:.3f} | {tt} |")
        d = kullanici_kaybi(Pc, y, users, ulist) - kullanici_kaybi(P, y, users, ulist)
        lo, hi = boot_ci(d)
        P_(f"|  | Δ log-loss (sıcaklık − ham), kullanıcı bazlı | {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] | | | | | | |")
    ad0 = KAL_MODELLER[0]
    kal_sekli(os.path.join(a.out_dir, "asama2_kalibrasyon.png"), y, kal_sonuc[ad0][0][0], kal_sonuc[ad0][1][0], ad0, float(np.median(kal_sonuc[ad0][2])))

    P_("\n## Tablo 3 - ctx ailesi içinde eşleştirilmiş fark (log-loss; negatif = sağdaki model daha iyi)")
    for k in ("ctx(çift)", "A1 ctx+kademe×(b,r)", "B1 ctx+tercih(4)"):
        d = ukl[k] - ukl["ctx"]
        lo, hi = boot_ci(d)
        P_(f"- ctx → {k}: {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")

    P_("\n## Tanı - anket yemek tercihi ortak katsayıları (B1 modeli; tüm veri, C=0.1; bağlam ve maske kontrol altında)")
    P_("γ = o yemek kullanıcının tercih ettiği kümedeyken log-oran artışı; exp(γ) = çarpan. Aralık: kullanıcı bazlı bootstrap (200), %95. Örneklem-içi tahmin; bağımsız doğrulama değil.\n")
    g0, gci = gamma_tani(X, y, users, 0.1, 200, a.n_jobs)
    for i, nm in enumerate(["D08-D10 (geçen hafta, sayı/3)", "D12 şampiyon", "D13 finalist", "D18 plan (sayı/5)"]):
        P_(f"- {nm}: γ={g0[i]:+.2f} [{gci[0, i]:+.2f}, {gci[1, i]:+.2f}]  (exp: x{np.exp(g0[i]):.2f})")

    pd.DataFrame({k: {m: v[0] for m, v in s.items()} for k, s in satirlar.items()}).T.to_csv(os.path.join(a.out_dir, "asama2_metrikler.csv"), encoding="utf-8-sig")
    open(os.path.join(a.out_dir, "asama2_raporu.md"), "w", encoding="utf-8").write("\n".join(L))
    os.makedirs(os.path.join(a.out_dir, "_oof"), exist_ok=True)
    np.save(os.path.join(a.out_dir, "_oof", "asama2_oof.npy"), {k: v for k, v in tum.items()}, allow_pickle=True)


if __name__ == "__main__":
    main()
