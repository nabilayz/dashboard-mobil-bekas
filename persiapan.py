import streamlit as st
import plotly.express as px
from utilitas import baca_laporan, angka
# Anggota 6: proses audit dan seleksi yang sudah dikerjakan.
def audit(df):
    st.subheader("Ringkasan kualitas data")
    a,b,c = st.columns(3)
    a.metric("Listing setelah pengolahan", angka(len(df)))
    b.metric("Dimensi ditandai", angka(df.flag_dimensi.sum()))
    c.metric("Kendaraan listrik", angka(df.tipe_bahan_bakar.eq("Electric").sum()))
    st.write("Data awal hasil pengumpulan: 1.980 observasi (berdasarkan infografis). Dataset hasil pembersihan sebelumnya: 1.460 observasi. Tidak ada penghapusan baris dalam pengolahan lanjutan.")
    st.write("Kapasitas mesin dan tangki kendaraan listrik ditandai tidak berlaku untuk eksplorasi. Dimensi yang tidak wajar diberi penanda, bukan langsung dihapus.")
def seleksi():
    st.subheader("Hubungan numerik dengan harga")
    hasil = baca_laporan("Hasil_Feature_Selection.xlsx", "Seleksi_Numerik")
    nama = {"lebar_mm":"Lebar kendaraan", "veld_belakang_inci":"Velg belakang", "velg_depan_inci":"Velg depan", "engine_cc_clean":"Kapasitas mesin", "panjang_mm":"Panjang kendaraan", "tangki_clean":"Kapasitas tangki", "jarak_roda_mm":"Jarak roda", "mileage_km":"Jarak tempuh", "pintu":"Jumlah pintu", "year":"Tahun produksi", "kapasitas_kursi":"Kapasitas kursi", "tinggi_mm":"Tinggi kendaraan"}
    hasil["Variabel"] = hasil.variabel.replace(nama)
    hasil["Arah"] = hasil.korelasi.map(lambda x: "Positif" if x >= 0 else "Negatif")
    fig = px.bar(hasil.sort_values("abs_korelasi"), x="korelasi", y="Variabel", color="Arah", orientation="h", color_discrete_map={"Positif":"#657754", "Negatif":"#B64B39"}, labels={"korelasi":"Korelasi Spearman"})
    st.plotly_chart(fig, width="stretch")
    st.caption("Dihitung pada data pelatihan. Korelasi bukan bukti sebab-akibat maupun ukuran performa prediksi.")
