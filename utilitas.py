from pathlib import Path
import pandas as pd
import streamlit as st
ROOT = Path(__file__).resolve().parent
WARNA = ["#657754", "#B64B39", "#C58D54", "#29372F", "#8099AE"]
@st.cache_data
def baca_data(sheet="Data_EDA"):
    return pd.read_excel(ROOT / "Carmudi_Final_Dataset.xlsx", sheet_name=sheet)
@st.cache_data
def baca_laporan(nama, sheet):
    return pd.read_excel(ROOT / nama, sheet_name=sheet)
def angka(x, desimal=0):
    return f"{x:,.{desimal}f}".replace(",", "_").replace(".", ",").replace("_", ".")
def rupiah_juta(x, desimal=0):
    return "Rp " + angka(x / 1e6, desimal) + " juta"
def ruang(judul, isi):
    st.subheader(judul)
    st.info(isi)
