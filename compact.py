
"""Komponen ringkas untuk halaman eksplorasi dan pemodelan."""

from pathlib import Path
import html

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from bagian.bivariat import _overlapping_density
from utilitas import WARNA, angka


ROOT = Path(__file__).resolve().parent


# =========================================================
# 1. HELPER VISUALISASI
# =========================================================

def _layout_chart(fig, height=340):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=15, r=15, t=55, b=25),
        font=dict(family="Poppins, sans-serif", size=11),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend_title_text="",
    )
    return fig


def _format_rupiah_juta(nilai, desimal=1):
    if pd.isna(nilai):
        return "N/A"

    return f"Rp {angka(nilai, desimal)} juta"


def _kartu_kpi(label, nilai, keterangan, warna):
    label = html.escape(str(label))
    nilai = html.escape(str(nilai))
    keterangan = html.escape(str(keterangan))

    st.markdown(
        f"""
        <div class="kpi-card {warna}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{nilai}</div>
            <div class="kpi-description">{keterangan}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _pesan_kosong(pesan):
    st.info(pesan)


# =========================================================
# 2. HALAMAN EKSPLORASI HARGA
# =========================================================

def eksplorasi(df):
    st.markdown("### Eksplorasi Pola Harga")

    st.caption(
        "Bandingkan distribusi harga kendaraan berdasarkan merek, "
        "jarak tempuh, dan karakteristik kendaraan."
    )

    data = df.copy()

    kolom_wajib = ["brand", "price", "mileage_km"]

    if not all(kolom in data.columns for kolom in kolom_wajib):
        st.warning(
            "Dataset belum memiliki kolom yang diperlukan "
            "untuk eksplorasi harga."
        )
        return

    data["price"] = pd.to_numeric(
        data["price"],
        errors="coerce"
    )

    data["mileage_km"] = pd.to_numeric(
        data["mileage_km"],
        errors="coerce"
    )

    data = data.dropna(
        subset=["brand", "price"]
    )

    data = data[data["price"] > 0].copy()

    if data.empty:
        _pesan_kosong("Tidak ada data harga yang dapat ditampilkan.")
        return

    data["price_juta"] = data["price"] / 1_000_000

    # -----------------------------------------------------
    # FILTER
    # -----------------------------------------------------

    with st.expander("Filter eksplorasi", expanded=False):
        daftar_merek = sorted(
            data["brand"].dropna().unique().tolist()
        )

        merek_awal = (
            data["brand"]
            .value_counts()
            .head(min(8, len(daftar_merek)))
            .index.tolist()
        )

        pilihan_merek = st.multiselect(
            "Pilih merek kendaraan",
            options=daftar_merek,
            default=merek_awal,
            key="compact_merek",
        )

        if "tipe_bahan_bakar" in data.columns:
            daftar_bahan = sorted(
                data["tipe_bahan_bakar"].dropna().unique().tolist()
            )

            pilihan_bahan = st.multiselect(
                "Jenis bahan bakar",
                options=daftar_bahan,
                default=daftar_bahan,
                key="compact_bahan",
            )
        else:
            pilihan_bahan = None

    if not pilihan_merek:
        _pesan_kosong("Pilih minimal satu merek untuk melihat eksplorasi.")
        return

    data = data[
        data["brand"].isin(pilihan_merek)
    ].copy()

    if pilihan_bahan is not None:
        data = data[
            data["tipe_bahan_bakar"].isin(pilihan_bahan)
        ].copy()

    if data.empty:
        _pesan_kosong("Tidak ada data untuk kombinasi filter tersebut.")
        return

    # -----------------------------------------------------
    # KPI
    # -----------------------------------------------------

    jumlah_listing = len(data)
    jumlah_merek = data["brand"].nunique()
    median_harga = data["price_juta"].median()
    median_jarak = data["mileage_km"].median()

    st.markdown("#### Ringkasan Data")

    k1, k2, k3, k4 = st.columns(4, gap="small")

    with k1:
        _kartu_kpi(
            "TOTAL LISTING",
            angka(jumlah_listing),
            "Kendaraan dalam filter",
            "blue",
        )

    with k2:
        _kartu_kpi(
            "JUMLAH MEREK",
            angka(jumlah_merek),
            "Merek terpilih",
            "purple",
        )

    with k3:
        _kartu_kpi(
            "MEDIAN HARGA",
            _format_rupiah_juta(median_harga),
            "Harga penawaran",
            "pink",
        )

    with k4:
        _kartu_kpi(
            "MEDIAN JARAK TEMPUH",
            f"{angka(median_jarak)} km",
            "Jarak tempuh kendaraan",
            "green",
        )

    st.divider()

    # -----------------------------------------------------
    # DISTRIBUSI HARGA BERDASARKAN MEREK
    # -----------------------------------------------------

    st.markdown("#### Distribusi Harga Berdasarkan Merek")

    urutan_merek = (
        data.groupby("brand")["price_juta"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )

    fig_harga = _overlapping_density(
        data=data,
        kolom="price_juta",
        kategori="brand",
        urutan=urutan_merek,
        log_y=False,
        judul="Kepadatan Harga per Merek",
        judul_x="Harga penawaran (juta rupiah)",
    )

    st.plotly_chart(
        fig_harga,
        use_container_width=True,
    )

    st.caption(
        "Kurva menunjukkan pola distribusi harga pada setiap merek. "
        "Garis vertikal putus-putus menunjukkan median harga."
    )

    # -----------------------------------------------------
    # JARAK TEMPUH VS HARGA
    # -----------------------------------------------------

    st.markdown("#### Hubungan Jarak Tempuh dengan Harga")

    data_jarak = data.dropna(
        subset=["mileage_km", "price_juta"]
    )

    data_jarak = data_jarak[
        (data_jarak["mileage_km"] >= 0)
        & (data_jarak["price_juta"] > 0)
    ]

    if len(data_jarak) >= 3:
        warna = (
            "tipe_bahan_bakar"
            if "tipe_bahan_bakar" in data_jarak.columns
            else "brand"
        )

        hover_cols = [
            kolom
            for kolom in ["brand", "model_clean", "year"]
            if kolom in data_jarak.columns
        ]

        fig_jarak = px.scatter(
            data_jarak,
            x="mileage_km",
            y="price_juta",
            color=warna,
            hover_data=hover_cols,
            opacity=0.6,
            color_discrete_sequence=WARNA,
            labels={
                "mileage_km": "Jarak tempuh (km)",
                "price_juta": "Harga (juta rupiah)",
                "tipe_bahan_bakar": "Bahan bakar",
                "brand": "Merek",
            },
            title="Harga vs Jarak Tempuh",
        )

        fig_jarak.update_traces(
            marker=dict(size=6)
        )

        _layout_chart(fig_jarak, 350)

        st.plotly_chart(
            fig_jarak,
            use_container_width=True,
        )

        korelasi = data_jarak[
            ["mileage_km", "price_juta"]
        ].corr(method="spearman").iloc[0, 1]

        st.info(
            f"Korelasi Spearman antara jarak tempuh dan harga "
            f"sebesar **{korelasi:.3f}**. "
            "Nilai ini menggambarkan arah dan kekuatan hubungan "
            "monotonik, bukan hubungan sebab-akibat."
        )

    else:
        _pesan_kosong(
            "Data jarak tempuh belum cukup untuk membuat scatter plot."
        )

    st.divider()

    # -----------------------------------------------------
    # KORELASI FAKTOR NUMERIK
    # -----------------------------------------------------

    st.markdown("#### Korelasi Faktor Kendaraan dengan Harga")

    kandidat = [
        "year",
        "mileage_km",
        "engine_cc_clean",
        "kapasitas_kursi",
        "velg_depan_inci",
    ]

    numerik = []

    for kolom in kandidat:
        if kolom in data.columns:
            data[kolom] = pd.to_numeric(
                data[kolom],
                errors="coerce"
            )

            if data[kolom].notna().sum() >= 3:
                numerik.append(kolom)

    if numerik:
        korelasi_data = data[
            ["price"] + numerik
        ].corr(method="spearman")

        korelasi = (
            korelasi_data["price"]
            .drop("price")
            .dropna()
            .sort_values()
        )

        if not korelasi.empty:
            nama_faktor = {
                "year": "Tahun produksi",
                "mileage_km": "Jarak tempuh",
                "engine_cc_clean": "Kapasitas mesin",
                "kapasitas_kursi": "Kapasitas kursi",
                "velg_depan_inci": "Velg depan",
            }

            ringkasan = (
                korelasi.rename(index=nama_faktor)
                .rename_axis("Faktor")
                .reset_index(name="Korelasi")
            )

            fig_corr = px.bar(
                ringkasan,
                x="Korelasi",
                y="Faktor",
                orientation="h",
                color="Korelasi",
                color_continuous_scale=[
                    WARNA[3],
                    "#EDEEF5",
                    WARNA[0],
                ],
                range_color=[-1, 1],
                title="Korelasi Spearman dengan Harga",
                labels={
                    "Korelasi": "Koefisien Spearman",
                    "Faktor": "",
                },
            )

            fig_corr.add_vline(
                x=0,
                line_color="#777777",
                line_dash="dash",
            )

            _layout_chart(fig_corr, 320)
            fig_corr.update_layout(
                coloraxis_showscale=False
            )

            kiri, kanan = st.columns([1.25, 0.9])

            with kiri:
                st.plotly_chart(
                    fig_corr,
                    use_container_width=True,
                )

            with kanan:
                st.markdown("#### Insight Cepat")

                terkuat = korelasi.abs().idxmax()
                nilai_terkuat = korelasi.loc[terkuat]

                nama_terkuat = nama_faktor.get(
                    terkuat,
                    terkuat
                )

                arah = (
                    "positif"
                    if nilai_terkuat > 0
                    else "negatif"
                    if nilai_terkuat < 0
                    else "netral"
                )

                st.metric(
                    "Faktor dengan korelasi terkuat",
                    nama_terkuat,
                    f"{nilai_terkuat:.3f}",
                )

                st.write(
                    f"Hubungan faktor tersebut dengan harga "
                    f"memiliki arah **{arah}**."
                )

                st.caption(
                    "Korelasi menunjukkan pola hubungan, "
                    "bukan bukti sebab-akibat."
                )

        else:
            _pesan_kosong(
                "Belum terdapat korelasi yang dapat dihitung."
            )

    else:
        _pesan_kosong(
            "Tidak tersedia variabel numerik yang cukup "
            "untuk analisis korelasi."
        )


# =========================================================
# 3. HALAMAN PEMODELAN
# =========================================================

def model():
    path = ROOT / "hasil_pemodelan.joblib"

    if not path.exists():
        st.warning(
            "File hasil_pemodelan.joblib belum ditemukan."
        )
        return

    try:
        hasil = joblib.load(path)
    except Exception as error:
        st.error(
            f"File hasil pemodelan gagal dibaca: {error}"
        )
        return

    if not isinstance(hasil, dict):
        st.error(
            "Format hasil pemodelan tidak sesuai. "
            "File harus berisi dictionary."
        )
        return

    kunci_wajib = [
        "model_terbaik",
        "evaluasi_testing",
        "cv",
        "prediksi_testing",
        "feature_importance",
    ]

    kunci_hilang = [
        kunci
        for kunci in kunci_wajib
        if kunci not in hasil
    ]

    if kunci_hilang:
        st.error(
            "Komponen hasil pemodelan tidak lengkap: "
            + ", ".join(kunci_hilang)
        )
        return

    evaluasi = hasil["evaluasi_testing"]

    st.markdown("### Ringkasan Performa Model")

    # -----------------------------------------------------
    # KPI MODEL
    # -----------------------------------------------------

    col1, col2, col3, col4 = st.columns(4, gap="small")

    with col1:
        _kartu_kpi(
            "MODEL TERBAIK",
            hasil["model_terbaik"],
            "Berdasarkan MAE cross-validation",
            "blue",
        )

    with col2:
        _kartu_kpi(
            "MAE TESTING",
            _format_rupiah_juta(
                evaluasi.get("MAE", np.nan)
            ),
            "Rata-rata kesalahan absolut",
            "purple",
        )

    with col3:
        _kartu_kpi(
            "RMSE TESTING",
            _format_rupiah_juta(
                evaluasi.get("RMSE", np.nan)
            ),
            "Kesalahan dengan penalti lebih besar",
            "pink",
        )

    with col4:
        r2 = evaluasi.get("R2", np.nan)

        _kartu_kpi(
            "R² TESTING",
            f"{r2:.3f}" if pd.notna(r2) else "N/A",
            "Koefisien determinasi",
            "green",
        )

    st.caption(
        "MAE dan RMSE ditampilkan dalam juta rupiah. "
        "Evaluasi menunjukkan performa model pada data testing."
    )

    st.divider()

    # -----------------------------------------------------
    # PERBANDINGAN MODEL
    # -----------------------------------------------------

    st.markdown("### Perbandingan Performa Model")

    cv = pd.DataFrame(hasil["cv"]).copy()

    kolom_cv = ["Model", "CV MAE"]

    if not all(k in cv.columns for k in kolom_cv):
        st.warning(
            "Data cross-validation tidak memiliki kolom "
            "Model dan CV MAE."
        )
    elif cv.empty:
        _pesan_kosong("Data cross-validation masih kosong.")
    else:
        kiri, kanan = st.columns([1, 1.15], gap="medium")

        with kiri:
            tabel = cv.rename(
                columns={
                    "CV MAE": "MAE CV (Rp)",
                    "CV RMSE": "RMSE CV (Rp)",
                    "CV R²": "R² CV",
                }
            )

            format_kolom = {}

            if "MAE CV (Rp)" in tabel.columns:
                format_kolom["MAE CV (Rp)"] = "Rp {:,.0f}"

            if "RMSE CV (Rp)" in tabel.columns:
                format_kolom["RMSE CV (Rp)"] = "Rp {:,.0f}"

            if "R² CV" in tabel.columns:
                format_kolom["R² CV"] = "{:.3f}"

            st.dataframe(
                tabel.style.format(format_kolom),
                use_container_width=True,
                hide_index=True,
            )

        with kanan:
            fig_cv = px.bar(
                cv,
                x="Model",
                y="CV MAE",
                color="Model",
                text_auto=".2s",
                title="Perbandingan MAE Cross-validation",
                labels={
                    "CV MAE": "MAE (rupiah)",
                    "Model": "",
                },
                color_discrete_sequence=WARNA,
            )

            fig_cv.update_traces(
                textposition="outside",
                cliponaxis=False,
            )

            _layout_chart(fig_cv, 350)
            fig_cv.update_layout(
                showlegend=False,
            )

            st.plotly_chart(
                fig_cv,
                use_container_width=True,
            )

    st.divider()

    # -----------------------------------------------------
    # AKTUAL VS PREDIKSI
    # -----------------------------------------------------

    st.markdown("### Evaluasi Prediksi")

    pred = pd.DataFrame(
        hasil["prediksi_testing"]
    ).copy()

    kolom_pred = [
        "Harga Aktual",
        "Harga Prediksi",
    ]

    if not all(k in pred.columns for k in kolom_pred):
        st.warning(
            "Data prediksi tidak memiliki kolom "
            "Harga Aktual dan Harga Prediksi."
        )
    elif pred.empty:
        _pesan_kosong("Data prediksi testing masih kosong.")
    else:
        pred["Harga Aktual"] = pd.to_numeric(
            pred["Harga Aktual"],
            errors="coerce"
        )

        pred["Harga Prediksi"] = pd.to_numeric(
            pred["Harga Prediksi"],
            errors="coerce"
        )

        pred = pred.dropna(
            subset=kolom_pred
        )

        if not pred.empty:
            pred["Aktual (juta Rp)"] = (
                pred["Harga Aktual"] / 1_000_000
            )

            pred["Prediksi (juta Rp)"] = (
                pred["Harga Prediksi"] / 1_000_000
            )

            fig_pred = px.scatter(
                pred,
                x="Aktual (juta Rp)",
                y="Prediksi (juta Rp)",
                opacity=0.6,
                title="Harga Aktual vs Harga Prediksi",
                labels={
                    "Aktual (juta Rp)": "Harga aktual (juta Rp)",
                    "Prediksi (juta Rp)": "Harga prediksi (juta Rp)",
                },
                color_discrete_sequence=[WARNA[0]],
            )

            batas = [
                min(
                    pred["Aktual (juta Rp)"].min(),
                    pred["Prediksi (juta Rp)"].min(),
                ),
                max(
                    pred["Aktual (juta Rp)"].max(),
                    pred["Prediksi (juta Rp)"].max(),
                ),
            ]

            fig_pred.add_trace(
                go.Scatter(
                    x=batas,
                    y=batas,
                    mode="lines",
                    name="Prediksi ideal",
                    line=dict(
                        color=WARNA[3],
                        dash="dash",
                        width=2,
                    ),
                )
            )

            _layout_chart(fig_pred, 390)

            fig_pred.update_layout(
                xaxis_title="Harga aktual (juta Rp)",
                yaxis_title="Harga prediksi (juta Rp)",
            )

            st.plotly_chart(
                fig_pred,
                use_container_width=True,
            )

            st.caption(
                "Titik yang semakin dekat dengan garis prediksi ideal "
                "menunjukkan hasil prediksi yang semakin mendekati "
                "harga aktual."
            )
        else:
            _pesan_kosong(
                "Tidak ada pasangan harga aktual dan prediksi "
                "yang valid."
            )

    st.divider()

    # -----------------------------------------------------
    # FEATURE IMPORTANCE
    # -----------------------------------------------------

    st.markdown("### Fitur yang Paling Membantu Prediksi")

    imp = pd.DataFrame(
        hasil["feature_importance"]
    ).copy()

    kolom_imp = [
        "Fitur",
        "Penurunan Skor",
    ]

    if not all(k in imp.columns for k in kolom_imp):
        st.warning(
            "Data feature importance tidak memiliki kolom "
            "Fitur dan Penurunan Skor."
        )
    elif imp.empty:
        _pesan_kosong("Data feature importance masih kosong.")
    else:
        imp["Penurunan Skor"] = pd.to_numeric(
            imp["Penurunan Skor"],
            errors="coerce"
        )

        imp = imp.dropna(
            subset=["Penurunan Skor"]
        ).sort_values(
            "Penurunan Skor",
            ascending=True,
        )

        if not imp.empty:
            fig_imp = px.bar(
                imp,
                x="Penurunan Skor",
                y="Fitur",
                orientation="h",
                title="Permutation Feature Importance",
                color_discrete_sequence=[WARNA[0]],
                labels={
                    "Penurunan Skor": "Penurunan skor negatif-MAE",
                    "Fitur": "",
                },
            )

            _layout_chart(
                fig_imp,
                max(300, 38 * len(imp) + 100)
            )

            st.plotly_chart(
                fig_imp,
                use_container_width=True,
            )

            st.caption(
                "Semakin besar penurunan skor ketika suatu fitur "
                "diacak, semakin besar kontribusi prediktif fitur "
                "tersebut pada model. Hasil ini bukan hubungan "
                "sebab-akibat."
            )
        else:
            _pesan_kosong(
                "Tidak ada nilai feature importance yang valid."
            )

    st.divider()

    # -----------------------------------------------------
    # CARA MEMBACA
    # -----------------------------------------------------

    with st.container(border=True):
        st.markdown("#### Cara Membaca Hasil Evaluasi")

        kiri, kanan = st.columns(2)

        with kiri:
            st.markdown(
                "- **MAE:** rata-rata selisih absolut antara "
                "prediksi dan harga aktual."
            )

            st.markdown(
                "- **RMSE:** lebih sensitif terhadap kesalahan "
                "prediksi yang besar."
            )

        with kanan:
            st.markdown(
                "- **R²:** menunjukkan proporsi variasi harga "
                "yang dapat dijelaskan model."
            )

            st.markdown(
                "- **Feature importance:** menunjukkan fitur "
                "yang membantu model dalam melakukan prediksi."
            )

        st.caption(
            "Estimasi model merupakan acuan awal, bukan jaminan "
            "harga transaksi kendaraan."
        )
