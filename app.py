# -*- coding: utf-8 -*-
"""
PilahPintar · Dashboard Klasifikasi Sampah MWCD_2502
Kelompok 4 ASML · Rahma Ulya Adilla (6003252003) & Muhammad Fikry Al Farizi (6003252019)

Jalankan:  streamlit run app.py

Prediksi memakai pipeline yang sama dengan notebook (bagian 9 dan 30):
  DINOv2 ViT-S/14 beku (torch.hub) -> Resize 224 bicubic -> CenterCrop 224 -> Normalize ImageNet
  -> fitur 384-d dinormalisasi L2 -> regresi logistik (predict_proba).
  M3: z = a*fitur_RGB + (1-a)*fitur_grayscale.  M1: ResNet-18 (Resize 256, CenterCrop 224).
File model diletakkan di folder  models/  di samping app.py (lihat README_JALANKAN.md).
"""
import io
import json
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

warnings.filterwarnings("ignore")

# Ganti nama dashboard cukup di sini
NAMA_APP = "PilahPintar"

st.set_page_config(page_title=f"{NAMA_APP} · Klasifikasi Sampah MWCD", page_icon="♻️",
                   layout="wide", initial_sidebar_state="expanded")

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"

# ======================================================================
# 1. DATA HASIL (dari paper final; sumber: notebook bagian 17, 20, 21, 27, 28)
# ======================================================================
CLASSES = ["battery", "cardboard", "glass", "metal", "organic", "paper", "plastic", "textile", "trash"]
DINO_MODEL_NAME, DINO_IMG_SIZE = "dinov2_vits14", 224
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

SKEN4 = ["10%", "25%", "50%", "100%"]
LABEL4 = [198, 504, 999, 1998]
UTAMA = {  # Macro-F1 rerata, SB, Accuracy % (Tabel 3)
    "M1 ResNet-18": ([0.4681, 0.6167, 0.5830, 0.6868], [0.0462, 0.0361, 0.0337, 0.0435], [49.47, 61.97, 59.19, 69.38]),
    "M2 DINOv2 RGB": ([0.9513, 0.9689, 0.9742, 0.9755], [0.0114, 0.0058, 0.0041, 0.0012], [95.11, 96.89, 97.42, 97.55]),
    "M3 Fusi adaptif": ([0.9500, 0.9682, 0.9742, 0.9755], [0.0123, 0.0053, 0.0041, 0.0012], [94.97, 96.83, 97.42, 97.55]),
    "Kontrol fusi 50:50": ([0.9435, 0.9655, 0.9709, 0.9762], [0.0105, 0.0030, 0.0051, 0.0000], [None] * 4),
}
ACUAN_M1 = 0.6868

SKEN6 = ["2/kelas", "5/kelas", "10%", "25%", "50%", "100%"]
LABEL6 = [18, 45, 198, 504, 999, 1998]
PL = {  # Tabel 6
    "M2 DINOv2 RGB": ([0.8013, 0.9037, 0.9539, 0.9675, 0.9742, 0.9742], [0.0170, 0.0222, 0.0107, 0.0050, 0.0041, 0.0]),
    "M4 Pseudo-label konsensus": ([0.8552, 0.9130, 0.9526, 0.9669, 0.9742, 0.9742], [0.0418, 0.0314, 0.0069, 0.0042, 0.0060, 0.0]),
    "Ablasi tanpa konsensus": ([0.8553, 0.9098, 0.9577, 0.9682, 0.9755, 0.9742], [0.0401, 0.0294, 0.0100, 0.0053, 0.0065, 0.0]),
}
M4_MINUS_M2 = [5.39, 0.93, -0.14, -0.06, 0.00, 0.00]
M4_MSK = ["3/0/0", "2/0/1", "1/0/2", "0/2/1", "2/0/1", "0/3/0"]
M4_PRESISI = ["93,4–98,0%", "93,7–100%", "100%", "100%", "98,4–100%", "tanpa U"]
SEED_2KELAS = pd.DataFrame({  # notebook bagian 27, skenario 2/kelas
    "seed": ["42", "123", "2026"], "M2": [0.8155, 0.8060, 0.7824], "M4": [0.8253, 0.9029, 0.8374],
    "pseudo": [495, 978, 936], "presisi": [0.980, 0.960, 0.934], "q": [0.25, 0.5, 0.5]})

ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
CV_ALPHA = np.array([[0.9264, 0.9349, 0.9415, 0.9451, 0.9535],
                     [0.9629, 0.9656, 0.9669, 0.9715, 0.9728],
                     [0.9703, 0.9713, 0.9742, 0.9766, 0.9803],
                     [0.9752, 0.9771, 0.9783, 0.9791, 0.9804]])
ALPHA_PILIH = pd.DataFrame({"42": [0.75, 1, 1, 1], "123": [1, 1, 1, 1], "2026": [1, 0.75, 1, 1]}, index=SKEN4)
M3_RINGKAS = pd.DataFrame({  # Tabel 5
    "Skenario": SKEN4, "α* = 1": ["2 dari 3", "2 dari 3", "3 dari 3", "3 dari 3"],
    "M3 − M2 (pp)": [-0.13, -0.07, 0.00, 0.00], "M/S/K vs M2": ["0/2/1", "0/2/1", "0/3/0", "0/3/0"],
    "M3 − 50:50 (pp)": [0.66, 0.27, 0.34, -0.06], "M/S/K vs 50:50": ["2/0/1", "3/0/0", "3/0/0", "2/0/1"]})

F1_KELAS = pd.DataFrame({  # Tabel 7, skenario 25% seed 42
    "M1 ResNet-18": [0.586, 0.683, 0.593, 0.289, 0.560, 0.553, 0.628, 0.553, 0.737],
    "M2 = M3": [0.991, 0.953, 0.973, 0.931, 0.982, 0.930, 0.935, 0.991, 0.973]}, index=CLASSES)

INFO = {
    "battery":   ("🔋", "Baterai", "B3 (Bahan Berbahaya & Beracun)", "#dc2626", "Merah",
                  "Jangan dicampur sampah rumah. Kumpulkan di wadah tertutup lalu setor ke dropbox limbah B3 atau e-waste."),
    "cardboard": ("📦", "Kardus", "Kertas (daur ulang)", "#2563eb", "Biru",
                  "Lipat pipih, pastikan kering dan bebas minyak, lalu setor ke bank sampah."),
    "glass":     ("🍾", "Kaca", "Anorganik (daur ulang)", "#ca8a04", "Kuning",
                  "Bilas dan lepas tutupnya. Bungkus pecahan kaca dengan kertas tebal agar petugas tidak terluka."),
    "metal":     ("🥫", "Logam", "Anorganik (daur ulang)", "#ca8a04", "Kuning",
                  "Bilas kaleng lalu penyokkan supaya hemat tempat. Logam bernilai jual tinggi di pengepul."),
    "organic":   ("🍌", "Organik", "Organik (mudah terurai)", "#16a34a", "Hijau",
                  "Olah jadi kompos, maggot, atau eco-enzyme. Jangan dicampur plastik."),
    "paper":     ("📰", "Kertas", "Kertas (daur ulang)", "#2563eb", "Biru",
                  "Simpan tetap kering. Kertas basah atau berminyak masuk residu."),
    "plastic":   ("🧴", "Plastik", "Anorganik (daur ulang)", "#ca8a04", "Kuning",
                  "Kosongkan dan bilas, remas botolnya, lalu cek kode daur ulang di bagian bawah."),
    "textile":   ("👕", "Tekstil", "Anorganik (guna ulang)", "#ca8a04", "Kuning",
                  "Donasikan pakaian layak pakai. Kain rusak bisa jadi lap, isian bantal, atau kerajinan."),
    "trash":     ("🗑️", "Residu", "Residu (sulit didaur ulang)", "#64748b", "Abu-abu",
                  "Sisa yang tak bisa didaur ulang. Kurangi pemakaiannya dan buang ke tempat residu."),
}

KUTIPAN = [
    "Sampah yang dipilah adalah sumber daya; sampah yang dicampur hanyalah masalah.",
    "Pilah dari rumah, selamatkan bumi dari tumpukan.",
    "Satu botol yang kamu pisahkan hari ini bisa menjadi barang baru esok hari.",
    "Hijau untuk organik, kuning untuk anorganik, merah untuk B3: tiga warna, satu masa depan.",
    "Memilah sampah adalah kebiasaan kecil dengan dampak besar.",
    "Jangan wariskan tumpukan sampah, wariskan kebiasaan memilah.",
    "Baterai bekas bukan sampah biasa; pisahkan agar racunnya tidak meresap ke tanah.",
    "Kebersihan dimulai dari tangan yang mau memilah.",
]

WARNA = {"M1 ResNet-18": "#94a3b8", "M2 DINOv2 RGB": "#2563eb", "M3 Fusi adaptif": "#16a34a",
         "Kontrol fusi 50:50": "#f59e0b", "M4 Pseudo-label konsensus": "#db2777", "Ablasi tanpa konsensus": "#a855f7"}
NAMA_METODE = {"M1": "M1 ResNet-18", "M2": "M2 DINOv2 RGB", "M3": "M3 Fusi adaptif", "M4": "M4 Pseudo-label konsensus"}

# ======================================================================
# 2. GAYA: latar animasi sampah, kutipan berputar, kartu kaca
# ======================================================================
def suntik_gaya():
    ikon = ["🧴", "🥫", "📦", "🍌", "📰", "🔋", "👕", "🍾", "♻️", "🍃", "🗑️", "🥤", "🍎", "🧃", "📄", "🌱", "🧻", "🍂"]
    rng = np.random.RandomState(7)
    partikel = "".join(
        f'<span class="eco-p" style="left:{rng.randint(1, 97)}%;font-size:{rng.randint(22, 46)}px;'
        f'animation-duration:{rng.randint(16, 34)}s;animation-delay:-{rng.randint(0, 30)}s;">{ikon[i % len(ikon)]}</span>'
        for i in range(28))
    n = len(KUTIPAN)
    siklus = n * 6
    kutip = "".join(f'<div class="eco-q" style="animation-delay:{i * 6}s">“{q}”</div>' for i, q in enumerate(KUTIPAN))
    ticker = " ♻️ ".join(KUTIPAN)
    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input {{ font-family: 'Plus Jakarta Sans', sans-serif; }}
.stApp {{ background: linear-gradient(135deg, #ecfdf5 0%, #f0f9ff 45%, #fefce8 100%); background-attachment: fixed; }}
[data-testid="stHeader"] {{ background: transparent; height: 2.8rem; }}
.block-container {{ padding-top: 3.4rem; padding-bottom: 1rem; padding-left: 2rem; padding-right: 2rem; max-width: 100% !important; position: relative; z-index: 2; }}
section[data-testid="stSidebar"] {{ z-index: 3; }}
section[data-testid="stSidebar"] > div {{ background: linear-gradient(180deg, #064e3b 0%, #065f46 55%, #0f766e 100%); }}
section[data-testid="stSidebar"] * {{ color: #ecfdf5 !important; }}
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {{ padding: .4rem 1rem 0; height: auto; min-height: 2rem; }}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{ padding-top: .2rem; padding-bottom: 1.5rem; }}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{ gap: .55rem; }}
section[data-testid="stSidebar"] hr {{ margin: .35rem 0; border-color: rgba(236,253,245,.14); }}
/* kotak pilihan: gelap transparan, teks terang (dulu teks tak terlihat) */
section[data-testid="stSidebar"] [data-baseweb="select"] > div {{ background: rgba(255,255,255,.10) !important;
  border: 1px solid rgba(236,253,245,.30) !important; border-radius: 12px !important; min-height: 2.6rem; }}
section[data-testid="stSidebar"] [data-baseweb="select"] > div:hover {{ border-color: #6ee7b7 !important; }}
section[data-testid="stSidebar"] [data-baseweb="select"] *, section[data-testid="stSidebar"] [data-baseweb="select"] input {{
  color: #f0fdf4 !important; -webkit-text-fill-color: #f0fdf4 !important; font-weight: 600; opacity: 1 !important; }}
section[data-testid="stSidebar"] [data-baseweb="select"] svg {{ fill: #a7f3d0 !important; }}
section[data-testid="stSidebar"] label p {{ font-size: .74rem !important; font-weight: 700 !important; letter-spacing: .08em;
  text-transform: uppercase; color: #a7f3d0 !important; }}
/* pilihan model sebagai kartu */
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {{ gap: .4rem; }}
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"][aria-orientation="horizontal"] > label {{ width: auto; }}
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label {{ width: 100%; margin: 0;
  padding: .5rem .7rem; border-radius: 12px; background: rgba(255,255,255,.06); border: 1px solid rgba(236,253,245,.16);
  transition: all .2s ease; }}
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label:hover {{ background: rgba(255,255,255,.12); }}
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked) {{
  background: rgba(110,231,183,.18); border-color: #6ee7b7; box-shadow: 0 0 0 1px #6ee7b7 inset; }}
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label p {{ font-size: .9rem !important;
  text-transform: none !important; letter-spacing: 0 !important; color: #ecfdf5 !important; }}
.sb-brand {{ display: flex; align-items: center; gap: .75rem; padding: .85rem .9rem; border-radius: 16px;
  background: rgba(255,255,255,.08); border: 1px solid rgba(236,253,245,.16); }}
.sb-logo {{ width: 44px; height: 44px; border-radius: 12px; display: grid; place-items: center; font-size: 1.5rem;
  background: linear-gradient(135deg,#34d399,#0ea5e9); box-shadow: 0 6px 14px rgba(0,0,0,.18); flex-shrink: 0; }}
.sb-brand b {{ display: block; font-size: 1.15rem; font-weight: 800; line-height: 1.15; }}
.sb-brand span {{ font-size: .78rem; opacity: .8; }}
.sb-stats {{ display: grid; grid-template-columns: repeat(3,1fr); gap: .4rem; }}
.sb-stats div {{ text-align: center; padding: .45rem .2rem; border-radius: 12px; background: rgba(255,255,255,.06);
  border: 1px solid rgba(236,253,245,.12); }}
.sb-stats b {{ display: block; font-size: 1.05rem; font-weight: 800; }}
.sb-stats span {{ font-size: .68rem; opacity: .75; }}
.sb-judul {{ font-size: .74rem; font-weight: 800; letter-spacing: .1em; text-transform: uppercase; color: #a7f3d0 !important;
  margin: .5rem 0 .1rem; }}
.sb-chips {{ display: flex; flex-wrap: wrap; gap: .3rem; }}
.sb-chip {{ font-size: .72rem; font-weight: 700; padding: .18rem .55rem; border-radius: 999px; background: rgba(110,231,183,.16);
  border: 1px solid rgba(110,231,183,.45); }}
.sb-note {{ font-size: .76rem; opacity: .72; line-height: 1.4; }}
.sb-bins {{ display: grid; grid-template-columns: 1fr 1fr; gap: .35rem; }}
.sb-bin {{ display: flex; align-items: center; gap: .45rem; font-size: .78rem; padding: .35rem .5rem; border-radius: 10px;
  background: rgba(255,255,255,.06); }}
.sb-bin i {{ width: 12px; height: 12px; border-radius: 4px; flex-shrink: 0; border: 1px solid rgba(255,255,255,.7); }}
.sb-team {{ padding: .7rem .8rem; border-radius: 14px; background: rgba(255,255,255,.06); border: 1px solid rgba(236,253,245,.12);
  font-size: .8rem; line-height: 1.55; }}
.sb-team small {{ opacity: .7; }}
.sb-quote {{ font-size: .8rem; font-style: italic; line-height: 1.5; padding: .65rem .8rem; border-left: 3px solid #6ee7b7;
  background: rgba(255,255,255,.05); border-radius: 0 12px 12px 0; }}

/* ---------- latar: sampah melayang ---------- */
.eco-bg {{ position: fixed; inset: 0; pointer-events: none; z-index: 0; overflow: hidden; }}
.eco-p {{ position: absolute; bottom: -80px; opacity: .16; animation-name: eco-naik; animation-timing-function: linear;
          animation-iteration-count: infinite; filter: saturate(1.2); }}
@keyframes eco-naik {{
  0%   {{ transform: translateY(0) rotate(0deg) translateX(0); }}
  50%  {{ transform: translateY(-55vh) rotate(180deg) translateX(30px); }}
  100% {{ transform: translateY(-115vh) rotate(360deg) translateX(-20px); }}
}}
.eco-blob {{ position: fixed; border-radius: 50%; filter: blur(60px); opacity: .35; pointer-events: none; z-index: 0;
            animation: eco-gerak 18s ease-in-out infinite alternate; }}
@keyframes eco-gerak {{ from {{ transform: translate(0,0) scale(1); }} to {{ transform: translate(60px,-40px) scale(1.15); }} }}

/* ---------- pita kutipan berjalan ---------- */
.eco-ticker {{ overflow: hidden; white-space: nowrap; border-radius: 14px; margin-bottom: .8rem;
              background: linear-gradient(90deg,#065f46,#0f766e,#0369a1); color: #ecfdf5; box-shadow: 0 6px 18px rgba(6,78,59,.18); }}
.eco-ticker span {{ display: inline-block; padding: .55rem 0; padding-left: 100%; font-weight: 600; letter-spacing: .2px;
                   animation: eco-jalan 95s linear infinite; }}
@keyframes eco-jalan {{ from {{ transform: translateX(0); }} to {{ transform: translateX(-100%); }} }}

/* ---------- hero ---------- */
.eco-hero {{ position: relative; overflow: hidden; border-radius: 26px; padding: 1.6rem 2rem; color: #fff;
            background: radial-gradient(circle at 85% 20%, rgba(250,204,21,.35), transparent 40%),
                        linear-gradient(120deg, #047857 0%, #0d9488 45%, #0284c7 100%);
            box-shadow: 0 18px 40px rgba(4,120,87,.25); }}
.eco-hero h1 {{ font-size: 2.35rem; line-height: 1.15; margin: 0 0 .35rem 0; font-weight: 800; color: #fff; }}
.eco-hero p {{ margin: 0; max-width: calc(100% - 9rem); font-size: 1.02rem; opacity: .95; }}
.eco-hero .badge {{ display: inline-block; background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35);
                   padding: .2rem .7rem; border-radius: 999px; font-size: .78rem; margin: 0 .35rem .6rem 0; font-weight: 600; }}
.eco-hero .bin {{ position: absolute; right: 2rem; bottom: -6px; font-size: 6.2rem; animation: eco-goyang 3s ease-in-out infinite; }}
@keyframes eco-goyang {{ 0%,100% {{ transform: rotate(-6deg); }} 50% {{ transform: rotate(6deg) translateY(-6px); }} }}
.eco-quotebox {{ position: relative; height: 3.2rem; margin-top: .9rem; max-width: 78%; }}
.eco-q {{ position: absolute; inset: 0; opacity: 0; font-style: italic; font-size: 1.05rem; font-weight: 600;
          animation: eco-kutip {siklus}s infinite; }}
@keyframes eco-kutip {{ 0% {{ opacity: 0; transform: translateY(10px); }} 2% {{ opacity: 1; transform: none; }}
  {100 / n - 2:.2f}% {{ opacity: 1; transform: none; }} {100 / n:.2f}% {{ opacity: 0; transform: translateY(-8px); }} 100% {{ opacity: 0; }} }}

/* ---------- kartu ---------- */
.eco-card {{ background: rgba(255,255,255,.78); backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
            border: 1px solid rgba(16,185,129,.18); border-radius: 20px; padding: 1rem 1.15rem;
            box-shadow: 0 8px 24px rgba(15,46,29,.07); height: 100%; transition: transform .2s ease, box-shadow .2s ease; }}
.eco-card:hover {{ transform: translateY(-3px); box-shadow: 0 14px 30px rgba(15,46,29,.12); }}
.eco-kpi .ikon {{ font-size: 1.7rem; }}
.eco-kpi .nilai {{ font-size: 1.95rem; font-weight: 800; color: #065f46; line-height: 1.1; }}
.eco-kpi .judul {{ font-size: .82rem; font-weight: 700; text-transform: uppercase; letter-spacing: .6px; color: #0f766e; }}
.eco-kpi .ket {{ font-size: .84rem; color: #335; margin-top: .15rem; }}
.eco-title {{ font-weight: 800; font-size: 1.12rem; color: #064e3b; margin: 0 0 .4rem 0; }}
.eco-small {{ font-size: .88rem; color: #1e3a2f; }}
.eco-chip {{ display: inline-flex; align-items: center; gap: .35rem; padding: .32rem .7rem; margin: .18rem;
            border-radius: 999px; font-size: .86rem; font-weight: 600; color: #fff; }}
.eco-hasil {{ border-radius: 24px; padding: 1.2rem 1.4rem; color: #fff; position: relative; overflow: hidden;
             box-shadow: 0 14px 34px rgba(0,0,0,.15); }}
.eco-hasil .emo {{ font-size: 4.2rem; position: absolute; right: 1.2rem; top: .6rem; animation: eco-goyang 2.6s ease-in-out infinite; }}
.eco-hasil .lbl {{ font-size: 2.1rem; font-weight: 800; line-height: 1.1; }}
.eco-hasil .sub {{ opacity: .95; font-weight: 600; }}
.eco-bar {{ height: 12px; border-radius: 999px; background: rgba(255,255,255,.3); overflow: hidden; margin-top: .6rem; }}
.eco-bar > div {{ height: 100%; background: #fff; border-radius: 999px; }}
.eco-langkah {{ counter-reset: l; padding-left: 0; list-style: none; margin: 0; }}
.eco-langkah li {{ counter-increment: l; margin: .4rem 0; padding-left: 2.1rem; position: relative; font-size: .92rem; }}
.eco-langkah li:before {{ content: counter(l); position: absolute; left: 0; top: -1px; width: 1.55rem; height: 1.55rem;
                         border-radius: 50%; background: #10b981; color: #fff; font-weight: 700; text-align: center; line-height: 1.55rem; }}
.stTabs [data-baseweb="tab-list"] {{ gap: .4rem; background: rgba(255,255,255,.65); padding: .35rem; border-radius: 16px; }}
.stTabs [data-baseweb="tab"] {{ border-radius: 12px; padding: .45rem 1rem; font-weight: 700; }}
.stTabs [aria-selected="true"] {{ background: linear-gradient(120deg,#10b981,#0ea5e9) !important; color: #fff !important; }}
.stTabs [aria-selected="true"] p {{ color: #fff !important; }}
div[data-testid="stPlotlyChart"] {{ background: rgba(255,255,255,.78); border-radius: 20px; padding: .4rem .5rem;
                                    border: 1px solid rgba(16,185,129,.18); box-shadow: 0 8px 24px rgba(15,46,29,.07); }}
div[data-testid="stFileUploader"] section, div[data-testid="stCameraInput"] {{ border-radius: 18px; }}
div[data-testid="stFileUploader"] section {{ background: rgba(255,255,255,.8); border: 2px dashed #10b981; }}

.eco-banding .m {{ font-size: .78rem; font-weight: 700; color: #0f766e; min-height: 2.3em; }}
.eco-banding .k {{ font-size: 1.2rem; font-weight: 800; color: #064e3b; margin-top: .1rem; }}
.eco-banding .bb {{ height: 8px; border-radius: 999px; background: rgba(15,46,29,.08); overflow: hidden; margin: .45rem 0 .3rem; }}
.eco-banding .bb > div {{ height: 100%; border-radius: 999px; }}
.eco-banding .p {{ font-size: .82rem; color: #335; }}
.eco-banding .tag {{ font-size: .76rem; font-weight: 700; margin-top: .3rem; color: #0f766e; }}
.eco-banding.utama {{ box-shadow: 0 0 0 2px #10b981, 0 8px 24px rgba(15,46,29,.1); }}
.eco-footer {{ text-align: center; font-size: .82rem; color: #335; padding: .6rem; }}
</style>
<div class="eco-bg">{partikel}</div>
<div class="eco-blob" style="width:420px;height:420px;background:#34d399;top:-120px;left:-100px;"></div>
<div class="eco-blob" style="width:380px;height:380px;background:#38bdf8;bottom:-140px;right:-80px;animation-delay:-6s;"></div>
<div class="eco-ticker"><span>♻️ {ticker} ♻️</span></div>
""", unsafe_allow_html=True)
    return kutip


def kartu(html, kelas=""):
    st.markdown(f'<div class="eco-card {kelas}">{html}</div>', unsafe_allow_html=True)


def kpi(ikon, judul, nilai, ket):
    kartu(f'<div class="ikon">{ikon}</div><div class="judul">{judul}</div><div class="nilai">{nilai}</div>'
          f'<div class="ket">{ket}</div>', "eco-kpi")


def gaya_plot(fig, tinggi=360, judul=None):
    fig.update_layout(height=tinggi, margin=dict(l=10, r=10, t=50 if judul else 20, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Plus Jakarta Sans, sans-serif", color="#0f2e1d", size=13),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0.0, bgcolor="rgba(0,0,0,0)"),
                      hoverlabel=dict(font_family="Plus Jakarta Sans"))
    if judul:
        fig.update_layout(title=dict(text=judul, x=0.02, font=dict(size=16)),
                          legend=dict(orientation="h", yanchor="top", y=-0.18, x=0.0))
    fig.update_xaxes(gridcolor="rgba(15,46,29,.08)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(15,46,29,.08)", zeroline=False)
    return fig


def chip_kelas():
    return "".join(f'<span class="eco-chip" style="background:{INFO[c][3]}">{INFO[c][0]} {INFO[c][1]}</span>' for c in CLASSES)

# ======================================================================
# 3. MODEL: cari file, muat, dan prediksi (sama dengan notebook bagian 30)
# ======================================================================
POLA = re.compile(r"^(resnet|dino_rgb|dino_fusion|m4_konsensus|m2pl)_s(\d+)_(.+)\.(pt|joblib)$")
JENIS = {"resnet": "M1", "dino_rgb": "M2", "dino_fusion": "M3", "m4_konsensus": "M4", "m2pl": "M2pl"}


def tag_ke_skenario(tag):
    return tag.replace("pct", "%").replace("_", "/")


def urut_skenario(s):
    return SKEN6.index(s) if s in SKEN6 else 99


URUT_JENIS = ["M1", "M2", "M3", "M4"]


def label_skenario(sk):
    return {"2/kelas": "18 label", "5/kelas": "45 label", "100%": "label penuh"}.get(sk, f"{sk} label")


def label_entri(e):
    return f"{NAMA_METODE[e['jenis']]} · {label_skenario(e['skenario'])}"


@st.cache_data(show_spinner=False)
def pindai_model(folder: str, _stamp: float):
    """Daftar file model: [{jenis, seed, skenario, path}], terurut untuk perbandingan."""
    ent = []
    for p in sorted(Path(folder).glob("*")):
        m = POLA.match(p.name)
        if not m:
            continue
        jenis, seed, tag, _ = m.groups()
        ent.append({"jenis": JENIS[jenis], "seed": int(seed), "skenario": tag_ke_skenario(tag), "path": str(p)})
    ada = {(e["jenis"], e["seed"], e["skenario"]) for e in ent}
    hasil = []
    for e in ent:  # M2 dari eksperimen pseudo-label dipakai bila M2 bagian 16 tidak ada
        if e["jenis"] == "M2pl":
            if ("M2", e["seed"], e["skenario"]) in ada:
                continue
            e = dict(e, jenis="M2")
        hasil.append(e)
    hasil.sort(key=lambda e: (e["seed"] != 42, e["seed"], -urut_skenario(e["skenario"]), URUT_JENIS.index(e["jenis"])))
    return hasil


def baca_meta():
    f = MODEL_DIR / "meta.json"
    if f.exists():
        try:
            return json.loads(f.read_text())
        except Exception:
            return {}
    return {}


@st.cache_resource(show_spinner=False)
def muat_dino(nama=DINO_MODEL_NAME):
    import torch
    model = torch.hub.load("facebookresearch/dinov2", nama, trust_repo=True, skip_validation=True)
    return model.eval()


@st.cache_resource(show_spinner=False)
def transformasi():
    import torchvision.transforms as T
    dino_tf = T.Compose([T.Resize(DINO_IMG_SIZE, interpolation=T.InterpolationMode.BICUBIC),
                         T.CenterCrop(DINO_IMG_SIZE), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    resnet_eval_tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return dino_tf, resnet_eval_tf


@st.cache_resource(show_spinner=False)
def muat_satu_model(path: str, jenis: str, _mtime: float):
    if jenis == "M1":
        import torch
        import torch.nn as nn
        from torchvision.models import resnet18
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        net = resnet18(weights=None)
        net.fc = nn.Linear(net.fc.in_features, len(CLASSES))
        net.load_state_dict(ckpt["state_dict"])
        return net.eval()
    import joblib
    obj = joblib.load(path)
    if jenis == "M3":
        return (obj["clf"], float(obj["alpha"]))
    return obj["clf"]


def proba_penuh(clf, X):
    out = np.zeros((len(X), len(CLASSES)))
    out[:, np.asarray(clf.classes_).astype(int)] = clf.predict_proba(X)
    return out


def fitur_dino(img, grayscale=False):
    import torch
    dino_tf, _ = transformasi()
    if grayscale:
        img = img.convert("L").convert("RGB")
    with torch.no_grad():
        f = muat_dino()(dino_tf(img).unsqueeze(0))
        f = f / f.norm(dim=1, keepdim=True)
    return f.cpu().numpy()


def prediksi(img, daftar):
    """img: PIL RGB. daftar: entri model. Kembali: {label_entri: vektor peluang 9 kelas}."""
    proba = {}
    r = g = None
    for e in daftar:
        jenis, path = e["jenis"], e["path"]
        model = muat_satu_model(path, jenis, Path(path).stat().st_mtime)
        if jenis == "M1":
            import torch
            _, resnet_tf = transformasi()
            with torch.no_grad():
                proba[label_entri(e)] = torch.softmax(model(resnet_tf(img).unsqueeze(0)), dim=1).cpu().numpy()[0]
            continue
        if r is None:
            r = fitur_dino(img)
        if jenis == "M3":
            clf, a = model
            if g is None:
                g = fitur_dino(img, grayscale=True)
            proba[label_entri(e)] = proba_penuh(clf, a * r + (1 - a) * g)[0]
        else:
            proba[label_entri(e)] = proba_penuh(model, r)[0]
    return proba


def cek_pustaka():
    kurang = []
    for nama in ["torch", "torchvision", "sklearn", "joblib"]:
        try:
            __import__(nama)
        except Exception:
            kurang.append(nama)
    return kurang

# ======================================================================
# 4. TAMPILAN
# ======================================================================
kutip_html = suntik_gaya()
st.session_state.setdefault("riwayat", [])

# Unduh otomatis file model yang terlalu besar untuk repo (ResNet .pt)
# dari GitHub Release terbaru repo ini. File yang sudah ada tidak diunduh ulang.
GITHUB_REPO = "rahmaulyaadilla12-max/dashboard_sampah"
FILE_RELEASE = ["resnet_s42_100pct.pt"]


def unduh_model_release(repo: str, nama_file: list) -> list:
    import urllib.request
    gagal = []
    MODEL_DIR.mkdir(exist_ok=True)
    for nama in nama_file:
        tujuan = MODEL_DIR / nama
        if tujuan.exists() and tujuan.stat().st_size > 0:
            continue
        sementara = tujuan.with_suffix(tujuan.suffix + ".part")
        try:
            with st.spinner(f"Mengunduh {nama} dari GitHub Release..."):
                urllib.request.urlretrieve(
                    f"https://github.com/{repo}/releases/latest/download/{nama}", sementara)
            sementara.replace(tujuan)
        except Exception as e:
            sementara.unlink(missing_ok=True)
            gagal.append(f"{nama}: {e}")
    return gagal


_gagal_unduh = unduh_model_release(GITHUB_REPO, FILE_RELEASE)
if _gagal_unduh:
    st.warning("Model dari GitHub Release belum terunduh: " + "; ".join(_gagal_unduh))
stamp = max([p.stat().st_mtime for p in MODEL_DIR.glob("*")] + [0.0]) if MODEL_DIR.exists() else 0.0
tersedia = pindai_model(str(MODEL_DIR), stamp) if MODEL_DIR.exists() else {}
meta = baca_meta()

# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown(f"""
<div class="sb-brand"><div class="sb-logo">♻️</div>
  <div><b>{NAMA_APP}</b><span>Klasifikasi Sampah Hemat Label</span></div></div>
<div class="sb-stats" style="margin-top:.55rem">
  <div><b>9</b><span>kelas</span></div><div><b>2.502</b><span>citra</span></div><div><b>18</b><span>label minimum</span></div>
</div>""", unsafe_allow_html=True)
    st.markdown('<div class="sb-judul">Pengaturan model</div>', unsafe_allow_html=True)
    if tersedia:
        seeds = sorted({e["seed"] for e in tersedia}, key=lambda x: (x != 42, x))
        seed_pilih = st.radio("Seed", seeds, horizontal=True) if len(seeds) > 1 else seeds[0]
        model_seed = [e for e in tersedia if e["seed"] == seed_pilih]
        lbl = [label_entri(e) for e in model_seed]
        bawaan = next((i for i, e in enumerate(model_seed) if e["jenis"] == "M2" and e["skenario"] == "100%"), 0)
        i_utama = st.radio("Model utama", range(len(model_seed)), index=bawaan, format_func=lambda i: lbl[i])
        utama = model_seed[i_utama]
        chips = "".join(f'<span class="sb-chip">{m}</span>' for m in URUT_JENIS if any(e["jenis"] == m for e in model_seed))
        st.markdown(f'<div class="sb-note">Terpasang: <span class="sb-chips" style="display:inline-flex">{chips}</span><br>'
                    f'Semua model ikut memprediksi agar hasilnya bisa dibandingkan.</div>', unsafe_allow_html=True)
    else:
        model_seed, utama = [], None
        st.warning("Belum ada file model di folder `models/`. Lihat langkah di tab Deteksi Sampah.")
    st.markdown("---")
    st.markdown('<div class="sb-judul">Warna tempat sampah</div>', unsafe_allow_html=True)
    bins = "".join(f'<div class="sb-bin"><i style="background:{w}"></i>{n}</div>' for w, n in
                   [("#16a34a", "Organik"), ("#ca8a04", "Anorganik"), ("#dc2626", "B3"),
                    ("#2563eb", "Kertas"), ("#64748b", "Residu")])
    st.markdown(f'<div class="sb-bins">{bins}</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown('<div class="sb-judul">Kelompok 4 · ASML</div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-team"><b>Rahma Ulya Adilla</b> <small>6003252003</small><br>'
                '<b>Muhammad Fikry Al Farizi</b> <small>6003252019</small><br>'
                '<small>Magister Statistika ITS · 2026</small></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sb-quote">“{KUTIPAN[int(time.time() // 30) % len(KUTIPAN)]}”</div>',
                unsafe_allow_html=True)

# ---------------- Hero + KPI ----------------
st.markdown(f"""
<div class="eco-hero">
  <span class="badge">DINOv2 ViT-S/14</span><span class="badge">Fusi adaptif RGB + Grayscale</span>
  <span class="badge">Pseudo-label konsensus</span><span class="badge">MWCD_2502 · 9 kelas</span>
  <h1>Efisiensi Label Klasifikasi Sampah</h1>
  <p>Cukup 18 foto berlabel untuk mengalahkan ResNet-18 yang dilatih dengan 1.998 foto. Unggah atau potret sampahmu, biar AI yang memilahkan.</p>
  <div class="eco-quotebox">{kutip_html}</div>
  <div class="bin">🗑️</div>
</div>""", unsafe_allow_html=True)
st.write("")
k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    kpi("🏆", "Macro-F1 terbaik", "0,9755", "M2 DINOv2 RGB, 100% label")
with k2:
    kpi("🏷️", "Reduksi label", "99,10%", "18 label sudah melampaui M1 berlabel penuh")
with k3:
    kpi("🚀", "Lonjakan M4", "+5,39 pp", "M4 vs M2 pada 18 label, menang di 3/3 seed")
with k4:
    kpi("🎯", "Akurasi uji", "97,55%", "504 foto uji tetap, rerata 3 seed")
with k5:
    kpi("🧮", "Parameter dilatih", "3.465", "Hanya regresi logistik 384 × 9 + 9")
st.write("")

tab_det, tab_eff, tab_fusi, tab_pl, tab_kelas, tab_ttg = st.tabs(
    ["📸 Deteksi Sampah", "📈 Efisiensi Label", "🧪 Fusi Adaptif (M3)", "🤝 Pseudo-label (M4)",
     "🧩 Per Kelas", "📚 Tentang Penelitian"])

# ======================================================================
# TAB 1: DETEKSI
# ======================================================================
def tampil_hasil(img, sumber):
    kurang = cek_pustaka()
    if kurang:
        st.error(f"Pustaka belum terpasang: {', '.join(kurang)}. Jalankan `pip install -r requirements.txt`.")
        return
    try:
        with st.spinner("Menghitung peluang dengan semua model... (pemakaian pertama mengunduh DINOv2)"):
            t0 = time.time()
            proba = prediksi(img, model_seed)
            durasi = time.time() - t0
    except Exception as e:
        st.error(f"Prediksi gagal: {e}")
        st.caption("Periksa koneksi internet untuk unduhan DINOv2 pertama kali, dan versi scikit-learn (lihat README).")
        return
    lu = label_entri(utama)
    P = proba[lu]
    urut = np.argsort(P)[::-1]
    kelas = CLASSES[urut[0]]
    emo, nama, tong, warna, nama_warna, tips = INFO[kelas]
    yakin = float(P[urut[0]])
    st.markdown(f"""
<div class="eco-hasil" style="background:linear-gradient(130deg,{warna} 0%, #0f766e 140%);">
  <div class="emo">{emo}</div>
  <div class="sub">Model utama: {lu} · seed {utama['seed']}</div>
  <div class="lbl">{nama} <span style="font-size:1.1rem;opacity:.85">({kelas})</span></div>
  <div class="sub">Buang ke tempat sampah <b>{nama_warna}</b> · {tong}</div>
  <div class="eco-bar"><div style="width:{yakin * 100:.1f}%"></div></div>
  <div class="sub" style="margin-top:.3rem">Keyakinan {yakin * 100:.1f}% · {len(proba)} model · {durasi:.1f} detik</div>
</div>""", unsafe_allow_html=True)
    if yakin < 0.5:
        st.warning("Keyakinan model rendah. Coba foto ulang dengan satu objek, latar polos, dan cahaya cukup.")
    st.write("")
    c1, c2 = st.columns([1.15, 1])
    with c1:
        top = urut[:5][::-1]
        fig = go.Figure(go.Bar(x=[P[i] * 100 for i in top], y=[f"{INFO[CLASSES[i]][0]} {INFO[CLASSES[i]][1]}" for i in top],
                               orientation="h", marker_color=[INFO[CLASSES[i]][3] for i in top],
                               text=[f"{P[i] * 100:.1f}%" for i in top], textposition="outside"))
        fig.update_xaxes(range=[0, 115], title="Peluang (%)")
        st.plotly_chart(gaya_plot(fig, 300, "5 kelas teratas"), width="stretch")
    with c2:
        kartu(f'<div class="eco-title">💡 Cara memilah {nama.lower()}</div><div class="eco-small">{tips}</div>'
              f'<hr style="margin:.6rem 0;border-color:rgba(16,185,129,.25)">'
              f'<div class="eco-title" style="font-size:.95rem">Kandidat berikutnya</div>'
              + "".join(f'<div class="eco-small">{INFO[CLASSES[i]][0]} {INFO[CLASSES[i]][1]} · {P[i] * 100:.1f}%</div>'
                        for i in urut[1:3]))
    if len(proba) > 1:
        st.markdown('<div class="eco-title" style="margin-top:.8rem">🤖 Perbandingan antarmodel</div>', unsafe_allow_html=True)
        per_baris = min(len(proba), 5)
        for mulai in range(0, len(proba), per_baris):
            kol = st.columns(per_baris)
            for k, (m, Pm) in zip(kol, list(proba.items())[mulai:mulai + per_baris]):
                j = int(np.argmax(Pm))
                cj = CLASSES[j]
                sama = cj == kelas
                tanda = "⭐ Model utama" if m == lu else ("✅ Sama" if sama else "⚠️ Berbeda")
                with k:
                    st.markdown(
                        f'<div class="eco-card eco-banding{" utama" if m == lu else ""}" style="border-top:5px solid {INFO[cj][3]}">'
                        f'<div class="m">{m}</div><div class="k">{INFO[cj][0]} {INFO[cj][1]}</div>'
                        f'<div class="bb"><div style="width:{Pm[j] * 100:.1f}%;background:{INFO[cj][3]}"></div></div>'
                        f'<div class="p">Keyakinan {Pm[j] * 100:.1f}%</div><div class="tag">{tanda}</div></div>',
                        unsafe_allow_html=True)
        st.write("")
        nama_m = list(proba)
        z = np.array([proba[m] for m in nama_m]) * 100
        fig = go.Figure(go.Heatmap(z=z, x=[f"{INFO[c][0]} {INFO[c][1]}" for c in CLASSES], y=nama_m, colorscale="Greens",
                                   zmin=0, zmax=100, text=[[f"{v:.0f}" for v in row] for row in z], texttemplate="%{text}",
                                   colorbar=dict(title="%")))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(gaya_plot(fig, 110 + 46 * len(nama_m), "Peluang tiap kelas menurut setiap model (%)"),
                        width="stretch")
    thumb = img.copy()
    thumb.thumbnail((160, 160))
    buf = io.BytesIO()
    thumb.save(buf, format="PNG")
    sidik = (sumber, img.size, float(np.asarray(thumb).mean()))
    if st.session_state.get("terakhir") != sidik:  # catat sekali per foto
        st.session_state["terakhir"] = sidik
        st.session_state["riwayat"].insert(0, {"img": buf.getvalue(), "kelas": kelas, "yakin": yakin,
                                               "sumber": sumber, "waktu": time.strftime("%H:%M:%S")})
        st.session_state["riwayat"] = st.session_state["riwayat"][:8]


def panel_tanpa_model():
    kartu("""<div class="eco-title">🔧 Pasang model dulu (sekali saja)</div>
<ol class="eco-langkah">
<li>Di Kaggle, tempel isi <code>sel_ekspor_model_kaggle.py</code> sebagai sel terakhir notebook, lalu jalankan.</li>
<li>Unduh <code>model_dashboard.zip</code> dari tab Output Kaggle.</li>
<li>Ekstrak isinya ke folder <code>models/</code> di samping <code>app.py</code>.</li>
<li>Muat ulang halaman ini, lalu pilih model utama di panel kiri.</li>
</ol>
<div class="eco-small" style="margin-top:.5rem">Jalur cepat: file <code>dino_rgb_s42_100pct.joblib</code> dari folder
<code>models</code> output notebook sudah cukup untuk M2 (model terbaik).</div>""")


with tab_det:
    kiri, kanan = st.columns([1, 1.25], gap="large")
    with kiri:
        mode_up, mode_cam = st.tabs(["📤 Unggah foto (JPG/PNG)", "📷 Kamera langsung"])
        img_up = img_cam = None
        with mode_up:
            f = st.file_uploader("Pilih foto sampah", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
            if f is not None:
                img_up = Image.open(f).convert("RGB")
                st.image(img_up, caption=f.name, width="stretch")
        with mode_cam:
            st.caption("Izinkan akses kamera di browser, arahkan ke satu benda, lalu tekan tombol ambil foto.")
            cam = st.camera_input("Ambil foto", label_visibility="collapsed")
            if cam is not None:
                img_cam = Image.open(cam).convert("RGB")
        kartu(f'<div class="eco-title">🗂️ Sembilan kelas yang dikenali</div>{chip_kelas()}')
        st.write("")
        kartu('<div class="eco-title">📷 Tips foto yang bagus</div><div class="eco-small">'
              '• Satu benda per foto, isi sebagian besar bingkai<br>• Latar polos dan cahaya cukup<br>'
              '• Hindari bayangan tebal dan foto buram</div>')
    with kanan:
        sumber_img = img_cam if img_cam is not None else img_up
        sumber_nama = "kamera" if img_cam is not None else "unggahan"
        if not tersedia:
            panel_tanpa_model()
            st.write("")
            kartu('<div class="eco-title">🔬 Cara kerja prediksi</div><div class="eco-small">Foto → DINOv2 ViT-S/14 beku '
                  '(resize 224 bikubik, center crop, normalisasi ImageNet) → vektor 384 dimensi dinormalisasi L2 → '
                  'regresi logistik → peluang 9 kelas. Sama persis dengan notebook bagian 30.</div>')
        elif sumber_img is None:
            kartu('<div class="eco-title">👋 Siap memilah!</div><div class="eco-small">Unggah foto atau buka kamera di '
                  'sebelah kiri. Hasil, peluang tiap kelas, dan cara membuangnya akan muncul di sini.</div>')
            st.write("")
            g1, g2, g3 = st.columns(3)
            for kol, c in zip([g1, g2, g3, g1, g2, g3, g1, g2, g3], CLASSES):
                with kol:
                    e, n, t, w, nw, _ = INFO[c]
                    st.markdown(f'<div class="eco-card" style="border-left:6px solid {w};margin-bottom:.6rem">'
                                f'<div style="font-size:1.8rem">{e}</div><b>{n}</b><div class="eco-small">{nw} · {t}</div></div>',
                                unsafe_allow_html=True)
        else:
            tampil_hasil(sumber_img, sumber_nama)
    st.markdown('<div class="eco-title" style="margin-top:1rem">🕘 Riwayat deteksi sesi ini</div>', unsafe_allow_html=True)
    riw = st.session_state["riwayat"]
    if riw:
        kol = st.columns(8)
        for i, r in enumerate(riw[:8]):
            with kol[i]:
                st.image(r["img"], width="stretch")
                st.caption(f'{INFO[r["kelas"]][0]} {INFO[r["kelas"]][1]} · {r["yakin"] * 100:.0f}% · {r["sumber"]} {r["waktu"]}')
    else:
        kartu(f'<div class="eco-small">Belum ada deteksi. Setiap foto yang kamu prediksi akan tersimpan di sini selama '
              f'halaman terbuka.</div>{chip_kelas()}')

# ======================================================================
# TAB 2: EFISIENSI LABEL
# ======================================================================
with tab_eff:
    a, b = st.columns([1.35, 1])
    with a:
        fig = go.Figure()
        for m in ["M1 ResNet-18", "M2 DINOv2 RGB", "M3 Fusi adaptif", "Kontrol fusi 50:50"]:
            mu, sd, _ = UTAMA[m]
            fig.add_trace(go.Scatter(x=LABEL4, y=mu, error_y=dict(type="data", array=sd, visible=True), name=m,
                                     mode="lines+markers", line=dict(color=WARNA[m], width=3,
                                                                     dash="dot" if "50:50" in m else "solid"),
                                     marker=dict(size=9)))
        fig.add_hline(y=ACUAN_M1, line_dash="dash", line_color="#dc2626",
                      annotation_text="Acuan M1 berlabel penuh (0,6868)", annotation_position="bottom right")
        fig.update_xaxes(type="log", title="Jumlah citra berlabel (skala log)", tickvals=LABEL4,
                         ticktext=[f"{n} ({s})" for n, s in zip(LABEL4, SKEN4)])
        fig.update_yaxes(title="Macro-F1", range=[0.35, 1.0])
        st.plotly_chart(gaya_plot(fig, 450, "Kurva efisiensi label: M1 sampai M3"), width="stretch")
    with b:
        fig = go.Figure()
        for m in ["M2 DINOv2 RGB", "M4 Pseudo-label konsensus", "Ablasi tanpa konsensus"]:
            mu, sd = PL[m]
            fig.add_trace(go.Scatter(x=LABEL6, y=mu, error_y=dict(type="data", array=sd, visible=True), name=m,
                                     mode="lines+markers", line=dict(color=WARNA[m], width=3), marker=dict(size=8)))
        fig.add_hline(y=ACUAN_M1, line_dash="dash", line_color="#dc2626", annotation_text="Acuan M1")
        fig.update_xaxes(type="log", title="Jumlah label", tickvals=LABEL6, ticktext=[str(n) for n in LABEL6])
        fig.update_yaxes(title="Macro-F1", range=[0.6, 1.0])
        st.plotly_chart(gaya_plot(fig, 450, "Enam skenario, termasuk 18 dan 45 label"), width="stretch")
    c1, c2, c3 = st.columns([1, 1, 1.1])
    with c1:
        kpi("🔻", "Label minimum M2/M4", "18", "2 per kelas, sudah di atas acuan M1 di ketiga seed")
    with c2:
        kpi("📉", "Selisih M2 − M1 di 10%", "+48,32 pp", "Menyempit jadi +28,87 pp di 100%")
    with c3:
        kpi("🧷", "SB antar-seed M2", "0,0012–0,0114", "M1 jauh lebih goyah: 0,0337–0,0462")
    st.write("")
    tab = pd.DataFrame({"Metode": list(UTAMA)})
    for i, s in enumerate(SKEN4):
        tab[f"Macro-F1 {s}"] = [f"{UTAMA[m][0][i]:.4f} ± {UTAMA[m][1][i]:.4f}" for m in UTAMA]
    for i, s in enumerate(SKEN4):
        tab[f"Akurasi {s}"] = [("—" if UTAMA[m][2][i] is None else f"{UTAMA[m][2][i]:.2f}%") for m in UTAMA]
    st.markdown('<div class="eco-title">📋 Kinerja pada 504 foto uji (rerata ± SB, 3 seed)</div>', unsafe_allow_html=True)
    st.dataframe(tab, hide_index=True, width="stretch")
    kebutuhan = pd.DataFrame({"Metode": ["M2 DINOv2 RGB", "M3 Fusi adaptif", "M4 Pseudo-label konsensus"],
                              "Skenario minimum": ["2/kelas", "10%", "2/kelas"], "Jumlah label": [18, 198, 18],
                              "Macro-F1": [0.8013, 0.9500, 0.8552], "Selisih vs acuan": ["+11,45 pp", "+26,32 pp", "+16,84 pp"],
                              "Reduksi label": ["99,10%", "90,09%", "99,10%"]})
    st.markdown('<div class="eco-title">🏷️ Label yang dibutuhkan untuk menyamai ResNet-18 berlabel penuh</div>',
                unsafe_allow_html=True)
    st.dataframe(kebutuhan, hide_index=True, width="stretch")

# ======================================================================
# TAB 3: FUSI ADAPTIF
# ======================================================================
with tab_fusi:
    a, b = st.columns([1.2, 1])
    with a:
        fig = go.Figure(go.Heatmap(z=CV_ALPHA, x=[f"α = {x}" for x in ALPHAS], y=SKEN4, colorscale="YlGn",
                                   text=[[f"{v:.4f}" for v in r] for r in CV_ALPHA], texttemplate="%{text}",
                                   colorbar=dict(title="CV F1")))
        fig.update_yaxes(autorange="reversed", title="Skenario")
        st.plotly_chart(gaya_plot(fig, 400, "Rerata Macro-F1 validasi silang per α (naik monoton ke α = 1)"),
                        width="stretch")
    with b:
        fig = go.Figure()
        for s, warna in zip(["42", "123", "2026"], ["#0ea5e9", "#10b981", "#f59e0b"]):
            fig.add_trace(go.Bar(x=SKEN4, y=ALPHA_PILIH[s], name=f"seed {s}", marker_color=warna,
                                 text=ALPHA_PILIH[s], textposition="outside"))
        fig.update_yaxes(range=[0, 1.2], title="α terpilih (porsi RGB)")
        st.plotly_chart(gaya_plot(fig, 400, "α* = 1 pada 10 dari 12 kombinasi"), width="stretch")
    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.markdown('<div class="eco-title">⚖️ Ringkasan berpasangan M3 (Macro-F1, 3 seed)</div>', unsafe_allow_html=True)
        st.dataframe(M3_RINGKAS, hide_index=True, width="stretch")
    with c2:
        kartu('<div class="eco-title">🧠 Cara membaca</div><div class="eco-small">'
              'M3 menggabungkan fitur RGB dan grayscale: <b>z = α·RGB + (1 − α)·Gray</b>, dengan α dipilih lewat '
              'validasi silang 5 lipatan. Skor CV naik terus menuju α = 1, jadi informasi warna paling berguna. '
              'M3 mengalahkan fusi tetap 50:50 di 3 dari 4 skenario, tetapi tidak melampaui RGB saja (M2).</div>')

# ======================================================================
# TAB 4: PSEUDO-LABEL
# ======================================================================
with tab_pl:
    a, b = st.columns([1, 1])
    with a:
        fig = go.Figure(go.Bar(x=SKEN6, y=M4_MINUS_M2, marker_color=["#db2777" if v > 0 else "#94a3b8" for v in M4_MINUS_M2],
                               text=[f"{v:+.2f} pp<br>{w}" for v, w in zip(M4_MINUS_M2, M4_MSK)], textposition="outside"))
        fig.update_yaxes(title="M4 − M2 (poin persentase)", range=[-1.5, 7])
        fig.update_xaxes(title="Skenario (label menang/seri/kalah per seed)")
        st.plotly_chart(gaya_plot(fig, 400, "Semakin sedikit label, semakin besar manfaat M4"), width="stretch")
    with b:
        fig = go.Figure()
        for _, r in SEED_2KELAS.iterrows():
            fig.add_trace(go.Scatter(x=[r.M2, r.M4], y=[f"seed {r.seed}"] * 2, mode="lines",
                                     line=dict(color="#f9a8d4", width=8), showlegend=False))
        fig.add_trace(go.Scatter(x=SEED_2KELAS.M2, y="seed " + SEED_2KELAS.seed, mode="markers", name="M2",
                                 marker=dict(size=16, color="#2563eb")))
        fig.add_trace(go.Scatter(x=SEED_2KELAS.M4, y="seed " + SEED_2KELAS.seed, mode="markers+text", name="M4",
                                 marker=dict(size=16, color="#db2777"), text=[f"{v:.4f}" for v in SEED_2KELAS.M4],
                                 textposition="middle right"))
        fig.update_xaxes(title="Macro-F1 pada 18 label", range=[0.76, 0.94])
        st.plotly_chart(gaya_plot(fig, 400, "18 label: M4 naik di ketiga seed"), width="stretch")
    c1, c2, c3 = st.columns(3)
    with c1:
        kpi("🎯", "Ketepatan pseudo-label", "93,4–100%", "Dihitung dengan label asli U, hanya untuk pelaporan")
    with c2:
        kpi("📦", "Pseudo-label pada 18 label", "495–978", "Kuota q terpilih 0,25–0,5 lewat CV")
    with c3:
        kpi("🔁", "Bisa kembali ke M2", "q = mati", "Jika pseudo-label tidak membantu, CV mematikannya")
    st.write("")
    tab6 = pd.DataFrame({"Skenario": SKEN6, "Label": LABEL6})
    for m in PL:
        tab6[m] = [f"{u:.4f} ± {s:.4f}" for u, s in zip(*PL[m])]
    tab6["M4 − M2 (pp)"] = [f"{v:+.2f}" for v in M4_MINUS_M2]
    tab6["M/S/K"] = M4_MSK
    tab6["Ketepatan pseudo-label"] = M4_PRESISI
    st.markdown('<div class="eco-title">📋 M4 dibandingkan M2 dan ablasi tanpa konsensus</div>', unsafe_allow_html=True)
    st.dataframe(tab6, hide_index=True, width="stretch")
    kartu('<div class="eco-title">🤝 Ide M4 dalam satu kalimat</div><div class="eco-small">Model M2 yang dilatih dengan '
          'sedikit label menebak foto tak berlabel; hanya tebakan yang disepakati versi RGB dan grayscale, dengan kuota '
          'seimbang per kelas, yang ikut dipakai melatih ulang. Ablasi tanpa konsensus hasilnya setara, jadi yang paling '
          'berperan adalah kuota seimbangnya.</div>')

# ======================================================================
# TAB 5: PER KELAS
# ======================================================================
with tab_kelas:
    a, b = st.columns([1, 1.1])
    with a:
        lab = [f"{INFO[c][0]} {INFO[c][1]}" for c in CLASSES]
        fig = go.Figure()
        for m, warna in [("M2 = M3", "#2563eb"), ("M1 ResNet-18", "#94a3b8")]:
            vals = F1_KELAS[m].tolist()
            fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=lab + lab[:1], fill="toself", name=m,
                                          line=dict(color=warna, width=2), opacity=.75))
        fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1], gridcolor="rgba(15,46,29,.1)"),
                                     bgcolor="rgba(0,0,0,0)"))
        st.plotly_chart(gaya_plot(fig, 450, "F1 per kelas · skenario 25%, seed 42"), width="stretch")
    with b:
        fig = go.Figure()
        for m, warna in [("M1 ResNet-18", "#94a3b8"), ("M2 = M3", "#2563eb")]:
            fig.add_trace(go.Bar(x=[f"{INFO[c][0]} {c}" for c in CLASSES], y=F1_KELAS[m], name=m, marker_color=warna,
                                 text=[f"{v:.2f}" for v in F1_KELAS[m]], textposition="outside"))
        fig.update_yaxes(range=[0, 1.12], title="F1")
        st.plotly_chart(gaya_plot(fig, 450, "Kelas tersulit M1: metal (0,289)"), width="stretch")
    c1, c2, c3 = st.columns(3)
    with c1:
        kpi("🥫", "Kelas tersulit M1", "metal · 0,289", "F1 terendah di antara 9 kelas")
    with c2:
        kpi("🔋", "Terbaik M2", "battery & textile", "F1 0,991 pada keduanya")
    with c3:
        kpi("🖼️", "Foto baru (5 foto)", "5/5 benar", "M2, M3, M4 model seed 42 skenario 100%")
    st.write("")
    kartu('<div class="eco-title">🗂️ Panduan memilah tiap kelas</div>' + "".join(
        f'<div class="eco-small" style="margin:.35rem 0"><span class="eco-chip" style="background:{INFO[c][3]}">'
        f'{INFO[c][0]} {INFO[c][1]}</span> {INFO[c][5]}</div>' for c in CLASSES))

# ======================================================================
# TAB 6: TENTANG
# ======================================================================
with tab_ttg:
    a, b, c = st.columns(3)
    with a:
        kartu('<div class="eco-title">❓ Masalah</div><div class="eco-small">Melatih CNN dari awal untuk klasifikasi '
              'citra sampah butuh ribuan label, padahal anotasi mahal. Pertanyaan kami: berapa label yang benar-benar '
              'dibutuhkan?</div>')
    with b:
        kartu('<div class="eco-title">🧰 Data</div><div class="eco-small">MWCD_2502: 2.502 citra, 9 kelas × 278. '
              'Dibagi 222 latih dan 56 uji per kelas (504 foto uji tetap). Subset label bersarang 18 sampai 1.998 citra, '
              'diulang dengan seed 42, 123, 2026.</div>')
    with c:
        kartu('<div class="eco-title">📌 Kesimpulan</div><div class="eco-small">Fitur beku DINOv2 + regresi logistik '
              'jauh mengungguli ResNet-18 dari awal. M4 paling membantu saat label sangat sedikit (18–45). M3 lebih aman '
              'dibanding fusi 50:50, tetapi tidak melampaui RGB saja.</div>')
    st.write("")
    metode = pd.DataFrame({
        "Metode": ["M1 ResNet-18", "M2 DINOv2 RGB", "M3 Fusi adaptif", "M4 Pseudo-label konsensus"],
        "Cara kerja": ["CNN dilatih dari awal", "Fitur DINOv2 beku + regresi logistik",
                       "z = α·RGB + (1−α)·Gray, α dari CV", "Pseudo-label kuota seimbang + konsensus RGB/Gray"],
        "Macro-F1 (10%–100%)": ["0,4681–0,6868", "0,9513–0,9755", "0,9500–0,9755", "0,9526–0,9742"],
        "Macro-F1 (18 label)": ["tidak diuji", "0,8013", "tidak diuji", "0,8552"],
        "Kelebihan": ["Tanpa model eksternal", "Akurat dan stabil", "Lebih aman dari fusi 50:50", "Unggul saat label sangat sedikit"],
        "Kekurangan": ["Butuh banyak label", "Bergantung prapelatihan", "Tidak melampaui RGB", "Tambahan komputasi CV kuota"]})
    st.dataframe(metode, hide_index=True, width="stretch")
    d1, d2 = st.columns([1.2, 1])
    with d1:
        kartu('<div class="eco-title">🔬 Alur prediksi di dashboard ini</div><ol class="eco-langkah">'
              '<li>Foto dari unggahan atau kamera diubah ke RGB.</li>'
              '<li>Resize 224 bikubik, center crop 224, normalisasi ImageNet.</li>'
              '<li>DINOv2 ViT-S/14 beku menghasilkan vektor 384 dimensi, lalu dinormalisasi L2.</li>'
              '<li>Regresi logistik hasil Kaggle menghitung peluang 9 kelas (M3 memakai fusi α).</li></ol>')
    with d2:
        info_meta = (f"scikit-learn Kaggle: {meta.get('sklearn', '?')} · PyTorch Kaggle: {meta.get('torch', '?')}"
                     if meta else "meta.json belum ada (opsional).")
        kartu(f'<div class="eco-title">📁 Status model</div><div class="eco-small">'
              f'{len(tersedia)} file model ditemukan di <code>models/</code>.<br>{info_meta}<br>'
              f'Keterbatasan: uji 5 foto baru hanya indikatif, dan paper tidak memuat uji signifikansi formal.</div>')

st.markdown(f'<div class="eco-footer">♻️ {NAMA_APP} · Kelompok 4 ASML · Magister Statistika ITS 2026 · '
            'Pilah sampah dari rumah, mulai hari ini.</div>', unsafe_allow_html=True)
