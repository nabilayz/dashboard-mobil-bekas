from pathlib import Path

import streamlit as st

from bagian import keputusan, pasar, persiapan
from compact import eksplorasi as eksplorasi_compact, model as model_compact
from theme import footer, halaman_awal, muat_tema, navigasi, tajuk_halaman
from utilitas import baca_data


st.set_page_config(page_title="Di Balik Harga Mobil Bekas", page_icon="🚗", layout="wide", initial_sidebar_state="expanded")
ROOT = Path(__file__).resolve().parent
muat_tema(ROOT)

try:
    df = baca_data()
except (FileNotFoundError, ValueError) as error:
    st.error(f"Dataset belum bisa dibaca: {error}")
    st.stop()

halaman = navigasi(ROOT)
if halaman == "Beranda":
    halaman_awal(ROOT)
    pasar.tampilkan_pasar(df)
elif halaman == "Eksplorasi Harga":
    tajuk_halaman("Eksplorasi Harga", "Baca pola harga melalui merek, spesifikasi kendaraan, dan faktor yang saling berhubungan.", "02 / PRICE EXPLORATION")
    eksplorasi_compact(df)
elif halaman == "Pemodelan":
    tajuk_halaman("Model Intelligence", "Tinjau kualitas data, variabel prediktor, dan ketelitian model tanpa mengubah hasil pelatihan.", "03 / MODEL INTELLIGENCE")
    tab_ringkas, tab_data = st.tabs(["Ringkasan Model", "Kualitas Data"])
    with tab_ringkas: model_compact()
    with tab_data:
        persiapan.audit(df)
        persiapan.seleksi()
else:
    tajuk_halaman("Smart Estimator", "Perkirakan harga penawaran, bandingkan kendaraan serupa, dan cari pilihan sesuai anggaran.", "04 / SMART ESTIMATOR")
    keputusan.tampilkan(df)

footer()
