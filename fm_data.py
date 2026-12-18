"""FastMood - Supabase'ten çekme + 71 sütunlu uzun formata dönüştürme.

Kabul edilmiş dönüşüm mantığı (MEAL_TO_CODE, D18 ayrıştırma, D20/D21 normalizasyonu,
senaryo uzun formatı) AYNEN korunmuştur. Farklar:
  1. SUPABASE_URL ve SUPABASE_KEY koda gömülmez; ortam değişkenlerinden okunur.
  2. Sayfalamada PostgREST için "Range-Unit: items" başlığı eklendi (tablo 1000
     satırı aşarsa Range başlığının yok sayılmaması için; N=248'de etkisizdir).
  3. --raw-json ile çevrimdışı (ham JSON) çalıştırma ve --save-raw ile ham çıktıyı
     kaydetme seçeneği.

Kullanım:
  SUPABASE_URL=... SUPABASE_KEY=... python fm_data.py --out veri/fastmood_senaryo_uzun_format_canli.csv
  python fm_data.py --raw-json ham.json --out uzun.csv
"""
import argparse
import json
import os
import re

import pandas as pd

SUPABASE_URL = os.environ.get("SUPABASE_URL")  # örn. https://<proje>.supabase.co (koda gömülmez)
SUPABASE_TABLE = os.environ.get("SUPABASE_TABLE", "ema_genel_kayitlar")


def fetch_all_from_supabase(url, api_key, table, batch_size=1000):
    import requests

    endpoint = f"{url.rstrip('/')}/rest/v1/{table}"
    headers = {
        "apikey": api_key,
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
        "Range-Unit": "items",
    }
    params = {"select": "id,created_at,user_id,veri_paketi", "order": "id.asc"}

    all_rows, start = [], 0
    while True:
        req_headers = {**headers, "Range": f"{start}-{start + batch_size - 1}"}
        resp = requests.get(endpoint, headers=req_headers, params=params, timeout=30)
        if resp.status_code not in (200, 206):
            raise RuntimeError(f"Supabase isteği başarısız (HTTP {resp.status_code}): {resp.text[:300]}")
        batch = resp.json()
        if not batch:
            break
        all_rows.extend(batch)
        if len(batch) < batch_size:
            break
        start += batch_size

    if not all_rows:
        raise ValueError("Supabase'ten 0 satır döndü. Tablo adını veya RLS (SELECT) yetkisini kontrol edin.")
    return pd.DataFrame(all_rows)


MEAL_TO_CODE = {
    "borek": 0, "Börek": 0, "Börek / Kır Pidesi": 0, "Su / Kol Böreği": 0,
    "bowl": 1, "Bowl": 1, "Gurme Bowl": 1,
    "cig_kofte": 2, "Çiğ Köfte": 2, "Dürüm Çiğ Köfte": 2, "Çiğ Köfte Dürüm": 2,
    "ev_yemekleri": 3, "Ev Yemekleri": 3, "Geleneksel Ev Yemekleri": 3,
    "kebap": 4, "Kebap": 4, "Porsiyon Izgara Kebap": 4,
    "lahmacun": 5, "Lahmacun": 5, "Çıtır Lahmacun": 5,
    "makarna": 6, "Makarna": 6, "Soslu Sıcak Makarna": 6,
    "patso": 7, "Patso": 7, "Bol Patatesli Patso": 7,
    "pide": 8, "Pide": 8, "Taş Fırın Pide": 8,
    "pizza": 9, "Pizza": 9, "Karışık Dilim Pizza": 9,
    "sandvic": 10, "Sandviç": 10,
    "tantuni": 11, "Tantuni": 11,
    "tavuk_doner": 12, "Tavuk Döner": 12,
    "tavuk_pilav": 13, "Tavuk Pilav": 13, "Nohutlu Tavuk Pilav": 13,
    "tost": 14, "Tost": 14,
    "yemekhane": 15, "Yemekhane": 15, "Yemekhane Menüsü": 15,
}

D20_NORM_MAP = {"ONCE_WEEK": 0.0, "GAP_3_4": round(1 / 3, 4), "GAP_1_2": round(2 / 3, 4), "EVERY_DAY": 1.0}
D21_NORM_MAP = {5: 0.0, 10: round(1 / 3, 4), 15: round(2 / 3, 4), 25: 1.0}
DAY_MAP = {"PAZARTESİ": "Pzt", "SALI": "Sal", "ÇARŞAMBA": "Car", "PERŞEMBE": "Per", "CUMA": "Cum"}

SCENARIO_SPECS = [
    ("Stres",  "D22_Durum1_Stres_Neden",   "D23_Durum1_Stres_Butce",   "D24_Durum1_Stres_Yemek"),
    ("Yorgun", "D25_Durum2_Yorgun_Neden",  "D26_Durum2_Yorgun_Butce",  "D27_Durum2_Yorgun_Yemek"),
    ("Keyif",  "D28_Durum3_Kutlama_Neden", "D29_Durum3_Kutlama_Butce", "D30_Durum3_Kutlama_Yemek"),
    ("Yagmur", "D31_Durum4_Yagmur_Neden",  "D32_Durum4_Yagmur_Butce",  "D33_Durum4_Yagmur_Yemek"),
    ("Lab",    "D34_Durum5_Lab_Neden",     "D35_Durum5_Lab_Butce",     "D36_Durum5_Lab_Yemek"),
]


def encode_meal(series):
    mapped = series.astype(str).str.strip().map(MEAL_TO_CODE)
    if mapped.isna().any():
        missing = series[mapped.isna()].unique().tolist()
        raise ValueError(f"Eşleşmeyen yemek adı bulundu: {missing}")
    return mapped.astype(int)


def parse_d18_plan(plan_series):
    records = []
    for text in plan_series.astype(str):
        row_dict = {}
        for part in text.split("|"):
            m = re.match(r"^([^:]+):([^(]+)\((\d+)TL\)$", part.strip())
            if m:
                day_tr, meal_name, tl = m.group(1).strip(), m.group(2).strip(), int(m.group(3))
                dcode = DAY_MAP.get(day_tr)
                if dcode:
                    row_dict[f"D18_{dcode}_Yemek"] = meal_name
                    row_dict[f"D18_{dcode}_TL"] = tl
        records.append(row_dict)
    return pd.DataFrame(records, index=plan_series.index)


def transform_raw_df(raw_df):
    df = pd.DataFrame([json.loads(x) if isinstance(x, str) else x for x in raw_df["veri_paketi"]])
    df.insert(0, "db_id", raw_df["id"].values)
    df.insert(1, "db_created_at", raw_df["created_at"].values)

    d18_df = parse_d18_plan(df["D18_Haftalik_Harcama_Plani"])
    df = pd.concat([df, d18_df], axis=1)

    df["D08_Gecen_Hafta_1_kod"] = encode_meal(df["D08_Gecen_Hafta_1"])
    df["D09_Gecen_Hafta_2_kod"] = encode_meal(df["D09_Gecen_Hafta_2"])
    df["D10_Gecen_Hafta_3_kod"] = encode_meal(df["D10_Gecen_Hafta_3"])
    df["D12_Quizei_Sampiyon_kod"] = encode_meal(df["D12_Quizei_Sampiyon"])
    df["D13_Quizei_Finalist_kod"] = encode_meal(df["D13_Quizei_Finalist"])
    for dcode in ["Pzt", "Sal", "Car", "Per", "Cum"]:
        df[f"D18_{dcode}_Yemek_kod"] = encode_meal(df[f"D18_{dcode}_Yemek"])

    df["D15_Haftalik_Harcanan_ortalama"] = (df["D15_Haftalik_Harcanan_TL"].astype(float) / 5.0).round(2)

    df["D11_Ortak_Masa"] = (df["D11_Grup_Kurali"] == "CLUSTER_COMMON_TABLE").astype(int)
    df["D11_Tek_Mekan"] = (df["D11_Grup_Kurali"] == "MENU_DIVERSITY").astype(int)
    df["D11_Bireysel"] = (df["D11_Grup_Kurali"] == "PURE_INDIVIDUAL").astype(int)
    df["D11_Sure_Butce"] = (df["D11_Grup_Kurali"] == "TIME_BUDGET_INTERSECT").astype(int)

    df["D19_Konfor"] = (df["D19_En_Onemli_Kriter"] == "comfy_seat").astype(int)
    df["D19_Fiyat"] = (df["D19_En_Onemli_Kriter"] == "low_price").astype(int)
    df["D19_Lezzet"] = (df["D19_En_Onemli_Kriter"] == "max_taste").astype(int)
    df["D19_Hiz"] = (df["D19_En_Onemli_Kriter"] == "speed_near").astype(int)
    df["D19_Yenilik"] = (df["D19_En_Onemli_Kriter"] == "try_new").astype(int)

    df["D20_Tekrar_Yeme_Suresi"] = df["D20_Tekrar_Yeme_Suresi"].map(D20_NORM_MAP)
    if df["D20_Tekrar_Yeme_Suresi"].isna().any():
        raise ValueError("D20_Tekrar_Yeme_Suresi içinde tanınmayan değer var.")

    # D21: ham değerler (5, 10, 15, 25) korunur; normalize hali ayrı sütuna alınır
    d21_num = pd.to_numeric(df["D21_Maks_Bekleme_Dk"], errors="coerce")
    if d21_num.isna().any() or not d21_num.isin(D21_NORM_MAP.keys()).all():
        raise ValueError("D21_Maks_Bekleme_Dk içinde {5, 10, 15, 25} dışında tanınmayan değer var.")
    df["D21_Maks_Bekleme_Dk"] = d21_num.astype(int)
    df["D21_Maks_Bekleme_Dk_norm"] = df["D21_Maks_Bekleme_Dk"].map(D21_NORM_MAP)

    for col in ["D22_Durum1_Stres_Neden", "D25_Durum2_Yorgun_Neden", "D28_Durum3_Kutlama_Neden"]:
        df[col] = df[col].astype(str).str.strip()

    base_cols = [
        "db_id", "db_created_at", "D00_Kaynak_Tipi", "D00_Kullanici_ID",
        "D01_Oturum_ID", "D02_Tarih", "D03_Sure_Sn", "D04_Mod_Valence",
        "D05_Mod_Arousal", "D06_Ders_Arasi_Dk", "D07_Gunluk_Butce_TL",
        "D08_Gecen_Hafta_1", "D08_Gecen_Hafta_1_kod", "D08_Gecen_Hafta_1_TL",
        "D09_Gecen_Hafta_2", "D09_Gecen_Hafta_2_kod", "D09_Gecen_Hafta_2_TL",
        "D10_Gecen_Hafta_3", "D10_Gecen_Hafta_3_kod", "D10_Gecen_Hafta_3_TL",
        "D10_Gecen_Hafta_Ort_Fiyat",
        "D11_Grup_Kurali", "D11_Ortak_Masa", "D11_Tek_Mekan", "D11_Bireysel", "D11_Sure_Butce",
        "D12_Quizei_Sampiyon", "D12_Quizei_Sampiyon_kod",
        "D13_Quizei_Finalist", "D13_Quizei_Finalist_kod",
        "D13_Quizei_Shuffle_Sayisi",
        "D14_Haftalik_Toplam_Butce", "D15_Haftalik_Harcanan_TL",
        "D15_Haftalik_Harcanan_ortalama", "D17_Yukseltilen_Gun_Sayisi",
        "D18_Pzt_Yemek", "D18_Pzt_Yemek_kod", "D18_Pzt_TL",
        "D18_Sal_Yemek", "D18_Sal_Yemek_kod", "D18_Sal_TL",
        "D18_Car_Yemek", "D18_Car_Yemek_kod", "D18_Car_TL",
        "D18_Per_Yemek", "D18_Per_Yemek_kod", "D18_Per_TL",
        "D18_Cum_Yemek", "D18_Cum_Yemek_kod", "D18_Cum_TL",
        "D19_En_Onemli_Kriter", "D19_Konfor", "D19_Fiyat", "D19_Lezzet", "D19_Hiz", "D19_Yenilik",
        "D20_Tekrar_Yeme_Suresi",
        "D21_Maks_Bekleme_Dk",
        "D21_Maks_Bekleme_Dk_norm",
        "D22_Durum1_Stres_Neden",
        "D25_Durum2_Yorgun_Neden",
        "D28_Durum3_Kutlama_Neden",
        "D23_Durum1_Stres_Butce",
        "D26_Durum2_Yorgun_Butce",
    ]

    long_parts = []
    for scen_name, r_col, b_col, m_col in SCENARIO_SPECS:
        part = df[base_cols].copy()
        part["Stres"] = int(scen_name == "Stres")
        part["Lab"] = int(scen_name == "Lab")
        part["Keyif"] = int(scen_name == "Keyif")
        part["Yorgun"] = int(scen_name == "Yorgun")
        part["Yagmur"] = int(scen_name == "Yagmur")

        r_ser = df[r_col]
        part["Senaryo_Neden"] = r_ser
        part["Hiz"] = (r_ser == "speed_near").astype(int)
        part["Rahat"] = (r_ser == "comfy_seat").astype(int)
        part["Uygun_Fiyat"] = (r_ser == "low_price").astype(int)
        part["Lezzet"] = (r_ser == "max_taste").astype(int)
        part["Yenilik"] = (r_ser == "try_new").astype(int)

        b_ser = df[b_col]
        part["Senaryo_Butce"] = b_ser
        part["Eko"] = (b_ser == "TIGHT").astype(int)
        part["Normal"] = (b_ser == "NORMAL").astype(int)
        part["Esnek"] = (b_ser == "FLEXIBLE").astype(int)

        part["Senaryo_Yemek"] = df[m_col]
        part["Senaryo_Yemek_Kod"] = encode_meal(df[m_col])
        long_parts.append(part)

    df_long = pd.concat(long_parts, ignore_index=True)
    df_long = df_long.sort_values(
        by=["db_id", "Stres", "Yorgun", "Keyif", "Yagmur", "Lab"],
        ascending=[True, False, False, False, False, False],
    ).reset_index(drop=True)
    return df_long


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="fastmood_senaryo_uzun_format_canli.csv")
    ap.add_argument("--raw-json", help="Supabase yerine ham satırlar (id, created_at, user_id, veri_paketi) içeren JSON")
    ap.add_argument("--save-raw", help="Çekilen ham tabloyu JSON olarak kaydet")
    a = ap.parse_args()

    if a.raw_json:
        raw_df = pd.DataFrame(json.load(open(a.raw_json, encoding="utf-8")))
    else:
        key = os.environ.get("SUPABASE_KEY")
        if not key or not SUPABASE_URL:
            raise SystemExit("SUPABASE_URL ve SUPABASE_KEY ortam değişkenleri tanımlı olmalı.")
        raw_df = fetch_all_from_supabase(SUPABASE_URL, key, SUPABASE_TABLE)
    if a.save_raw:
        raw_df.to_json(a.save_raw, orient="records", force_ascii=False)
    print(f"Ham katılımcı (oturum) sayısı: {len(raw_df)}")

    df_sonuc = transform_raw_df(raw_df)
    df_sonuc.to_csv(a.out, index=False, encoding="utf-8-sig")
    print(f"Dönüştürülmüş tablo boyutu: {df_sonuc.shape}")
    print(f"Benzersiz db_id: {df_sonuc['db_id'].nunique()} | benzersiz D00_Kullanici_ID: {df_sonuc['D00_Kullanici_ID'].nunique()}")
    print(f"Eksik değer sayısı: {df_sonuc.isna().sum().sum()}")
    print(f"Kaydedildi: {a.out}")
