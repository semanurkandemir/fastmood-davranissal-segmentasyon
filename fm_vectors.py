"""FastMood - 4 davranış vektörü (kodlanmış son revizyon) + oturum düzeyine indirme.

compute_4_vectors() kullanıcının kodundan DEĞİŞTİRİLMEDEN alınmıştır (clip yok; katsayı
toplamı 1.00; assert ile [0, 1] doğrulaması).

Eklenenler:
  * oturum_duzeyine_indir(): uzun format her oturumu 5 senaryo satırıyla tekrarlar
    (SCENARIO_SPECS). Vektör girdilerinin hepsi oturum düzeyindedir; kümelemeye 5x tekrarlı
    satır verilirse Silhouette/küme boyutları yapay etkilenir. Bu fonksiyon satırların
    oturum içinde gerçekten özdeş olduğunu doğrular ve oturum başına 1 satır bırakır.
  * top5_tutarlilik(): compute_4_vectors Top-5 sayısını yemek ADINA bakarak (slug) bulur;
    D18 adları görünen ad (örn. "Gurme Bowl") olarak gelirse sayım eksik çıkar. Ad bazlı
    sayımı kod bazlı sayımla karşılaştırır.
"""
import numpy as np
import pandas as pd

D18_YEMEK_COLS = ["D18_Pzt_Yemek", "D18_Sal_Yemek", "D18_Car_Yemek", "D18_Per_Yemek", "D18_Cum_Yemek"]
D18_KOD_COLS = [c + "_kod" for c in D18_YEMEK_COLS]
TOP5_KODLARI = {1, 4, 5, 6, 9}  # bowl, kebap, lahmacun, makarna, pizza (fm_data.MEAL_TO_CODE)

VEKTOR_COLS = ["V_sure_kisiti", "V_butce_darligi", "V_lezzet_doyuruculuk", "V_konfor_sosyal"]

# Oturum içinde sabit olması gereken girdi / dış-geçerlilik sütunları
OTURUM_SABIT_COLS = [
    "D00_Kullanici_ID", "D01_Oturum_ID",
    "D06_Ders_Arasi_Dk", "D07_Gunluk_Butce_TL", "D15_Haftalik_Harcanan_TL",
    "D11_Grup_Kurali", "D19_En_Onemli_Kriter", "D21_Maks_Bekleme_Dk",
    "D22_Durum1_Stres_Neden", "D23_Durum1_Stres_Butce",
    "D25_Durum2_Yorgun_Neden", "D26_Durum2_Yorgun_Butce",
    "D28_Durum3_Kutlama_Neden",
    "D08_Gecen_Hafta_1_kod", "D08_Gecen_Hafta_1_TL",
    "D09_Gecen_Hafta_2_kod", "D09_Gecen_Hafta_2_TL",
    "D10_Gecen_Hafta_3_kod", "D10_Gecen_Hafta_3_TL",
] + D18_YEMEK_COLS + D18_KOD_COLS


def compute_4_vectors(df: pd.DataFrame) -> pd.DataFrame:
    """Kağıttaki x_max/x_min sınırları ve if-senaryo kurallarıyla clip'siz [0, 1]
    aralığında 4 davranış vektörü hesaplar. (Kullanıcı kodu - değiştirilmedi.)"""
    d06_norm = (df["D06_Ders_Arasi_Dk"] - 90.0) / (30.0 - 90.0)
    d07_norm = (df["D07_Gunluk_Butce_TL"] - 500.0) / (120.0 - 500.0)
    d15_ort = df["D15_Haftalik_Harcanan_TL"] / 5.0
    d15_norm = (d15_ort - 380.0) / (60.0 - 380.0)

    g_sb = (df["D11_Grup_Kurali"] == "TIME_BUDGET_INTERSECT").astype(float)
    g_common = (df["D11_Grup_Kurali"] == "CLUSTER_COMMON_TABLE").astype(float)
    g_menu = (df["D11_Grup_Kurali"] == "MENU_DIVERSITY").astype(float)

    k_hiz = (df["D19_En_Onemli_Kriter"] == "speed_near").astype(float)
    k_fiyat = (df["D19_En_Onemli_Kriter"] == "low_price").astype(float)
    k_lezzet = (df["D19_En_Onemli_Kriter"] == "max_taste").astype(float)
    k_konfor = (df["D19_En_Onemli_Kriter"] == "comfy_seat").astype(float)

    d21_5 = (df["D21_Maks_Bekleme_Dk"] == 5).astype(float)
    d21_10 = (df["D21_Maks_Bekleme_Dk"] == 10).astype(float)
    d21_15 = (df["D21_Maks_Bekleme_Dk"] == 15).astype(float)

    if_stres_konfor = (df["D22_Durum1_Stres_Neden"] == "comfy_seat").astype(float)
    if_yorgun_konfor = (df["D25_Durum2_Yorgun_Neden"] == "comfy_seat").astype(float)
    if_stres_fs_tight = ((df["D22_Durum1_Stres_Neden"] == "low_price") & (df["D23_Durum1_Stres_Butce"] == "TIGHT")).astype(float)
    if_stres_fs_standard = ((df["D22_Durum1_Stres_Neden"] == "low_price") & (df["D23_Durum1_Stres_Butce"] == "NORMAL")).astype(float)
    if_yorgun_fs_tight = ((df["D25_Durum2_Yorgun_Neden"] == "low_price") & (df["D26_Durum2_Yorgun_Butce"] == "TIGHT")).astype(float)
    if_yorgun_fs_standard = ((df["D25_Durum2_Yorgun_Neden"] == "low_price") & (df["D26_Durum2_Yorgun_Butce"] == "NORMAL")).astype(float)
    if_yorgun_lezzet = (df["D25_Durum2_Yorgun_Neden"] == "max_taste").astype(float)
    if_stres_lezzet = (df["D22_Durum1_Stres_Neden"] == "max_taste").astype(float)

    if_kutlama_hiz = (df["D28_Durum3_Kutlama_Neden"] == "speed_near").astype(float)
    if_kutlama_f = (df["D28_Durum3_Kutlama_Neden"] == "low_price").astype(float)

    d18_yemek_cols = [
        "D18_Pzt_Yemek", "D18_Sal_Yemek", "D18_Car_Yemek",
        "D18_Per_Yemek", "D18_Cum_Yemek",
    ]
    quizei_top5 = {"kebap", "makarna", "lahmacun", "pizza", "bowl"}
    top5_sayisi = df[d18_yemek_cols].apply(lambda col: col.astype(str).str.strip().str.lower().isin(quizei_top5)).sum(axis=1)
    top5_ek_puan_haritasi = {0: 0.000, 1: 0.015, 2: 0.0375, 3: 0.0675, 4: 0.105, 5: 0.150}
    d18_top5_ek_puan = top5_sayisi.map(top5_ek_puan_haritasi).astype(float)

    v_sure = (
        0.34 * d06_norm + 0.28 * k_hiz + 0.16 * g_sb
        + 0.12 * d21_5 + 0.08 * d21_10 + 0.04 * d21_15
        + 0.10 * if_kutlama_hiz
    )
    v_butce = (
        0.25 * d15_norm + 0.15 * d07_norm + 0.20 * k_fiyat + 0.10 * g_sb
        + 0.10 * if_stres_fs_tight + 0.05 * if_stres_fs_standard
        + 0.10 * if_yorgun_fs_tight + 0.05 * if_yorgun_fs_standard
        + 0.10 * if_kutlama_f
    )
    v_lezzet = (
        0.48 * k_lezzet + 0.22 * g_common + d18_top5_ek_puan
        + 0.10 * if_stres_lezzet + 0.05 * if_yorgun_lezzet
    )
    v_konfor = (
        0.39 * g_menu + 0.26 * g_sb + 0.13 * g_common
        + 0.36 * k_konfor + 0.15 * if_stres_konfor + 0.10 * if_yorgun_konfor
    )

    out = pd.DataFrame({
        "V_sure_kisiti": v_sure.round(4),
        "V_butce_darligi": v_butce.round(4),
        "V_lezzet_doyuruculuk": v_lezzet.round(4),
        "V_konfor_sosyal": v_konfor.round(4),
    }, index=df.index)

    assert ((out >= 0.0) & (out <= 1.0)).all().all(), "Teorik [0, 1] sınır ihlali!"
    return out


def oturum_duzeyine_indir(df_long: pd.DataFrame):
    """Uzun formattan oturum başına 1 satır. Dönüş: (oturum_df, bilgi_sozlugu)."""
    eksik = [c for c in OTURUM_SABIT_COLS if c not in df_long.columns]
    if eksik:
        raise KeyError(f"Uzun formatta beklenen sütunlar yok: {eksik}")
    nun = df_long.groupby("db_id")[OTURUM_SABIT_COLS].nunique(dropna=False).max()
    degisen = nun[nun > 1]
    if len(degisen):
        raise ValueError(f"Oturum içinde sabit olması gereken sütunlar değişiyor: {degisen.to_dict()}")
    ses = df_long.drop_duplicates("db_id", keep="first").sort_values("db_id").reset_index(drop=True)
    bilgi = {
        "uzun_satir": int(len(df_long)),
        "oturum": int(ses["db_id"].nunique()),
        "benzersiz_kullanici": int(ses["D00_Kullanici_ID"].nunique()),
        "satir_per_oturum": sorted(df_long.groupby("db_id").size().unique().tolist()),
    }
    return ses, bilgi


def top5_tutarlilik(ses: pd.DataFrame) -> dict:
    """Ad-bazlı (compute_4_vectors'ın kullandığı) ve kod-bazlı Top-5 sayımını karşılaştırır."""
    ad = ses[D18_YEMEK_COLS].apply(
        lambda c: c.astype(str).str.strip().str.lower().isin({"kebap", "makarna", "lahmacun", "pizza", "bowl"})
    ).sum(axis=1)
    kod = ses[D18_KOD_COLS].isin(TOP5_KODLARI).sum(axis=1)
    uyusmayan = int((ad != kod).sum())
    return {"uyusmayan_oturum": uyusmayan, "ad_bazli_ort": float(ad.mean()), "kod_bazli_ort": float(kod.mean())}


def vektor_tablosu(df_long: pd.DataFrame):
    ses, bilgi = oturum_duzeyine_indir(df_long)
    V = compute_4_vectors(ses)
    tab = pd.concat([ses, V], axis=1)
    return tab, bilgi, top5_tutarlilik(ses)
