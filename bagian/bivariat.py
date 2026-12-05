
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from scipy.stats import gaussian_kde, spearmanr

from utilitas import WARNA, angka, rupiah_juta


# =========================================================
# 1. KONFIGURASI
# =========================================================

LABEL_TRANSMISI = {
    "Automatic": "Otomatis",
    "Manual": "Manual",
}

LABEL_BAHAN_BAKAR = {
    "Petrol": "Bensin",
    "Hybrid": "Hibrida",
    "Diesel": "Diesel",
    "Electric": "Listrik",
}

PALET_KURVA = WARNA


# =========================================================
# 2. HELPER DATA
# =========================================================

def _siapkan_data(df):
    data = df.copy()

    kolom_numerik = [
        "price_juta",
        "mileage_km",
        "engine_cc_clean",
        "year",
    ]

    for kolom in kolom_numerik:
        if kolom in data.columns:
            data[kolom] = pd.to_numeric(
                data[kolom],
                errors="coerce"
            )

    if "tipe_transmisi" in data.columns:
        data["tipe_transmisi"] = (
            data["tipe_transmisi"]
            .replace(LABEL_TRANSMISI)
        )

    if "tipe_bahan_bakar" in data.columns:
        data["tipe_bahan_bakar"] = (
            data["tipe_bahan_bakar"]
            .replace(LABEL_BAHAN_BAKAR)
        )

    return data


def _korelasi_spearman(data, x, y):
    pasangan = data[[x, y]].dropna()

    if len(pasangan) < 3:
        return np.nan, np.nan, len(pasangan)

    if pasangan[x].nunique() < 2 or pasangan[y].nunique() < 2:
        return np.nan, np.nan, len(pasangan)

    hasil = spearmanr(pasangan[x], pasangan[y])

    return hasil.statistic, hasil.pvalue, len(pasangan)


def _kekuatan_korelasi(nilai):
    if pd.isna(nilai):
        return "belum dapat ditentukan"

    absolut = abs(nilai)

    if absolut < 0.20:
        return "sangat lemah"
    elif absolut < 0.40:
        return "lemah"
    elif absolut < 0.60:
        return "sedang"
    elif absolut < 0.80:
        return "kuat"
    else:
        return "sangat kuat"


def _interpretasi_korelasi(nilai, x_label, y_label):
    if pd.isna(nilai):
        return (
            f"Hubungan antara {x_label} dan {y_label} "
            "belum dapat disimpulkan dari data yang tersedia."
        )

    if nilai > 0:
        arah = "positif"
        penjelasan = (
            f"Ketika {x_label} meningkat, {y_label} "
            "cenderung ikut meningkat."
        )
    elif nilai < 0:
        arah = "negatif"
        penjelasan = (
            f"Ketika {x_label} meningkat, {y_label} "
            "cenderung menurun."
        )
    else:
        arah = "tidak menunjukkan arah hubungan"
        penjelasan = (
            f"Tidak terlihat kecenderungan hubungan monoton "
            f"antara {x_label} dan {y_label}."
        )

    kekuatan = _kekuatan_korelasi(nilai)

    return (
        f"Koefisien Spearman sebesar {nilai:.3f} menunjukkan "
        f"hubungan {arah} dengan kekuatan {kekuatan}. "
        f"{penjelasan}"
    )


def _format_juta(nilai):
    return f"Rp {angka(nilai, 1)} juta"


def _warna_kategori(kategori, index=0):
    kategori = str(kategori)

    if kategori == "Otomatis":
        return PALET_KURVA[0]
    if kategori == "Manual":
        return PALET_KURVA[1]
    if kategori == "Bensin":
        return PALET_KURVA[0]
    if kategori == "Diesel":
        return PALET_KURVA[1]
    if kategori == "Hibrida":
        return PALET_KURVA[2]
    if kategori == "Listrik":
        return PALET_KURVA[3]

    return PALET_KURVA[index % len(PALET_KURVA)]


# =========================================================
# 3. HELPER VISUALISASI
# =========================================================

def _overlapping_density(
    data,
    kolom,
    kategori,
    urutan=None,
    log_y=False,
    judul="Distribusi",
    judul_x="Harga (juta rupiah)",
):
    fig = go.Figure()

    if urutan is None:
        urutan = sorted(data[kategori].dropna().unique())

    for i, nama in enumerate(urutan):
        subset = data.loc[
            data[kategori] == nama,
            kolom
        ].dropna()

        subset = subset[np.isfinite(subset)]

        if log_y:
            subset = subset[subset > 0]

        if len(subset) < 3 or subset.nunique() < 2:
            continue

        warna = _warna_kategori(nama, i)

        try:
            kde = gaussian_kde(subset)
            x_min = subset.min()
            x_max = subset.max()

            x = np.linspace(x_min, x_max, 200)
            y = kde(x)

            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    mode="lines",
                    name=str(nama),
                    line=dict(
                        color=warna,
                        width=2.2
                    ),
                    fill="tozeroy",
                    fillcolor=warna.replace(
                        "#",
                        "rgba("
                    ) if False else None,
                    hovertemplate=(
                        f"{nama}<br>"
                        "Nilai: %{x:,.1f}<br>"
                        "Kepadatan: %{y:.4f}"
                        "<extra></extra>"
                    ),
                )
            )

            median = subset.median()

            fig.add_vline(
                x=median,
                line_dash="dot",
                line_color=warna,
                opacity=0.7,
            )

        except (ValueError, np.linalg.LinAlgError):
            continue

    fig.update_layout(
        title=dict(
            text=judul,
            font=dict(size=15)
        ),
        xaxis_title=judul_x,
        yaxis_title="Kepadatan",
        template="plotly_white",
        height=330,
        margin=dict(l=15, r=15, t=55, b=15),
        legend_title_text="Kategori",
        font=dict(family="Poppins, sans-serif"),
        hovermode="x unified",
    )

    if log_y:
        fig.update_xaxes(type="log")

    return fig


def _scatter_plot(
    data,
    x,
    y,
    judul,
    label_x,
    label_y,
    warna,
    tampilkan_tren=True,
    log_y=False,
):
    fig = px.scatter(
        data,
        x=x,
        y=y,
        opacity=0.55,
        color_discrete_sequence=[warna],
        trendline="ols" if tampilkan_tren else None,
        trendline_color_override=PALET_KURVA[3],
        hover_data={
            "brand": True,
            "model": True,
            "year": True,
            x: ":,.0f",
            y: ":,.1f",
        },
    )

    fig.update_traces(
        marker=dict(size=6),
        selector=dict(mode="markers"),
    )

    fig.update_layout(
        title=dict(
            text=judul,
            font=dict(size=15)
        ),
        xaxis_title=label_x,
        yaxis_title=label_y,
        template="plotly_white",
        height=350,
        margin=dict(l=15, r=15, t=55, b=15),
        font=dict(family="Poppins, sans-serif"),
    )

    if log_y:
        fig.update_yaxes(type="log")

    return fig


def _tampilkan_korelasi(data, x, y, label_x, label_y):
    nilai, p_value, jumlah = _korelasi_spearman(data, x, y)

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Korelasi Spearman",
            f"{nilai:.3f}" if pd.notna(nilai) else "N/A"
        )

    with col2:
        st.metric(
            "Jumlah observasi",
            angka(jumlah)
        )

    st.info(
        _interpretasi_korelasi(
            nilai,
            label_x,
            label_y
        )
    )

    if pd.notna(p_value):
        if p_value < 0.05:
            st.caption(
                f"Uji signifikansi: p-value = {p_value:.4f} "
                "(signifikan pada taraf 5%)."
            )
        else:
            st.caption(
                f"Uji signifikansi: p-value = {p_value:.4f} "
                "(tidak signifikan pada taraf 5%)."
            )


# =========================================================
# 4. ANALISIS HARGA BERDASARKAN MEREK
# =========================================================

def merek(df):
    st.subheader("Analisis Harga Berdasarkan Merek")

    data = _siapkan_data(df)

    kolom_wajib = [
        "brand",
        "price_juta",
        "tipe_transmisi",
        "tipe_bahan_bakar",
    ]

    if not all(k in data.columns for k in kolom_wajib):
        st.warning(
            "Kolom yang diperlukan untuk analisis merek "
            "belum tersedia pada dataset."
        )
        return

    data = data.dropna(
        subset=["brand", "price_juta"]
    )

    data = data[data["price_juta"] > 0]

    if data.empty:
        st.warning("Tidak ada data harga yang dapat dianalisis.")
        return

    # -------------------------------------
    # Filter
    # -------------------------------------

    with st.expander("Filter analisis", expanded=False):
        col1, col2 = st.columns(2)

        daftar_merek = sorted(
            data["brand"].dropna().unique().tolist()
        )

        with col1:
            top_n = st.slider(
                "Jumlah merek yang ditampilkan",
                min_value=5,
                max_value=min(20, len(daftar_merek)),
                value=min(10, len(daftar_merek)),
                key="biv_top_n",
            )

        with col2:
            log_y = st.checkbox(
                "Gunakan skala logaritmik",
                value=True,
                key="biv_log_merek",
            )

        merek_terpilih = (
            data.groupby("brand")["price_juta"]
            .median()
            .sort_values(ascending=False)
            .head(top_n)
            .index.tolist()
        )

        pilihan_merek = st.multiselect(
            "Pilih merek",
            options=daftar_merek,
            default=merek_terpilih,
            key="biv_merek",
        )

    if not pilihan_merek:
        st.info("Pilih minimal satu merek untuk menampilkan analisis.")
        return

    data_merek = data[
        data["brand"].isin(pilihan_merek)
    ].copy()

    if data_merek.empty:
        st.warning("Tidak ada data untuk pilihan merek tersebut.")
        return

    # -------------------------------------
    # Distribusi harga per merek
    # -------------------------------------

    statistik = (
        data_merek.groupby("brand")["price_juta"]
        .agg(
            jumlah="count",
            median="median",
            minimum="min",
            maksimum="max",
            q1=lambda x: x.quantile(0.25),
            q3=lambda x: x.quantile(0.75),
        )
        .reset_index()
    )

    statistik["iqr"] = statistik["q3"] - statistik["q1"]

    urutan = (
        statistik.sort_values(
            "median",
            ascending=False
        )["brand"]
        .tolist()
    )

    fig = _overlapping_density(
        data=data_merek,
        kolom="price_juta",
        kategori="brand",
        urutan=urutan,
        log_y=log_y,
        judul="Distribusi Harga Berdasarkan Merek",
        judul_x="Harga (juta rupiah)",
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # -------------------------------------
    # Statistik harga merek
    # -------------------------------------

    st.markdown("#### Ringkasan Harga per Merek")

    statistik_tampil = statistik.sort_values(
        "median",
        ascending=False
    ).copy()

    statistik_tampil["median"] = statistik_tampil["median"].apply(
        _format_juta
    )

    statistik_tampil["iqr"] = statistik_tampil["iqr"].apply(
        _format_juta
    )

    statistik_tampil = statistik_tampil.rename(
        columns={
            "brand": "Merek",
            "jumlah": "Jumlah Data",
            "median": "Median Harga",
            "iqr": "Rentang IQR",
        }
    )

    st.dataframe(
        statistik_tampil[
            ["Merek", "Jumlah Data", "Median Harga", "Rentang IQR"]
        ],
        use_container_width=True,
        hide_index=True,
    )

    merek_termahal = statistik.loc[
        statistik["median"].idxmax()
    ]

    merek_termurah = statistik.loc[
        statistik["median"].idxmin()
    ]

    st.info(
        f"Berdasarkan median harga pada merek yang dipilih, "
        f"{merek_termahal['brand']} memiliki median tertinggi "
        f"({_format_juta(merek_termahal['median'])}), sedangkan "
        f"{merek_termurah['brand']} memiliki median terendah "
        f"({_format_juta(merek_termurah['median'])}). "
        "Perbandingan ini menggambarkan harga listing dalam dataset."
    )

    # -------------------------------------
    # Transmisi dan bahan bakar
    # -------------------------------------

    st.markdown("#### Perbandingan Berdasarkan Spesifikasi")

    col1, col2 = st.columns(2)

    with col1:
        data_transmisi = data_merek.dropna(
            subset=["tipe_transmisi"]
        )

        if not data_transmisi.empty:
            fig_transmisi = _overlapping_density(
                data_transmisi,
                "price_juta",
                "tipe_transmisi",
                judul="Harga Berdasarkan Transmisi",
                judul_x="Harga (juta rupiah)",
            )

            st.plotly_chart(
                fig_transmisi,
                use_container_width=True
            )
        else:
            st.info("Data transmisi belum tersedia.")

    with col2:
        data_bahan = data_merek.dropna(
            subset=["tipe_bahan_bakar"]
        )

        if not data_bahan.empty:
            fig_bahan = _overlapping_density(
                data_bahan,
                "price_juta",
                "tipe_bahan_bakar",
                judul="Harga Berdasarkan Bahan Bakar",
                judul_x="Harga (juta rupiah)",
            )

            st.plotly_chart(
                fig_bahan,
                use_container_width=True
            )
        else:
            st.info("Data bahan bakar belum tersedia.")

    # -------------------------------------
    # Ringkasan transmisi dan bahan bakar
    # -------------------------------------

    col1, col2 = st.columns(2)

    with col1:
        if not data_transmisi.empty:
            ringkasan = (
                data_transmisi.groupby("tipe_transmisi")["price_juta"]
                .agg(["count", "median"])
                .sort_values("median", ascending=False)
            )

            st.caption("Median harga berdasarkan transmisi")

            for nama, baris in ringkasan.iterrows():
                st.write(
                    f"**{nama}:** {_format_juta(baris['median'])} "
                    f"({angka(baris['count'])} listing)"
                )

    with col2:
        if not data_bahan.empty:
            ringkasan = (
                data_bahan.groupby("tipe_bahan_bakar")["price_juta"]
                .agg(["count", "median"])
                .sort_values("median", ascending=False)
            )

            st.caption("Median harga berdasarkan bahan bakar")

            for nama, baris in ringkasan.iterrows():
                st.write(
                    f"**{nama}:** {_format_juta(baris['median'])} "
                    f"({angka(baris['count'])} listing)"
                )


# =========================================================
# 5. ANALISIS SPESIFIKASI KENDARAAN
# =========================================================

def spesifikasi(df):
    st.subheader("Analisis Spesifikasi Kendaraan")

    data = _siapkan_data(df)

    kolom_wajib = [
        "price_juta",
        "mileage_km",
        "engine_cc_clean",
        "tipe_bahan_bakar",
    ]

    if not all(k in data.columns for k in kolom_wajib):
        st.warning(
            "Kolom yang diperlukan untuk analisis spesifikasi "
            "belum tersedia pada dataset."
        )
        return

    data = data.dropna(
        subset=["price_juta"]
    )

    data = data[data["price_juta"] > 0]

    if data.empty:
        st.warning("Tidak ada data harga yang dapat dianalisis.")
        return

    # -------------------------------------
    # Filter
    # -------------------------------------

    with st.expander("Filter analisis", expanded=False):
        bahan_bakar = sorted(
            data["tipe_bahan_bakar"].dropna().unique().tolist()
        )

        pilihan_bahan = st.multiselect(
            "Jenis bahan bakar",
            options=bahan_bakar,
            default=bahan_bakar,
            key="biv_spesifikasi_bahan",
        )

        col1, col2 = st.columns(2)

        with col1:
            tampilkan_tren = st.checkbox(
                "Tampilkan garis tren",
                value=True,
                key="biv_trend",
            )

        with col2:
            log_y = st.checkbox(
                "Gunakan skala logaritmik pada harga",
                value=False,
                key="biv_log_spesifikasi",
            )

    if not pilihan_bahan:
        st.info("Pilih minimal satu jenis bahan bakar.")
        return

    data = data[
        data["tipe_bahan_bakar"].isin(pilihan_bahan)
    ].copy()

    if data.empty:
        st.warning("Tidak ada data untuk filter yang dipilih.")
        return

    # -------------------------------------
    # Mileage vs harga
    # -------------------------------------

    st.markdown("#### Jarak Tempuh dan Harga")

    data_mileage = data.dropna(
        subset=["mileage_km", "price_juta"]
    )

    data_mileage = data_mileage[
        (data_mileage["mileage_km"] >= 0)
        & (data_mileage["price_juta"] > 0)
    ]

    if len(data_mileage) >= 3:
        fig_mileage = _scatter_plot(
            data=data_mileage,
            x="mileage_km",
            y="price_juta",
            judul="Hubungan Jarak Tempuh dengan Harga",
            label_x="Jarak Tempuh (km)",
            label_y="Harga (juta rupiah)",
            warna=PALET_KURVA[0],
            tampilkan_tren=tampilkan_tren,
            log_y=log_y,
        )

        st.plotly_chart(
            fig_mileage,
            use_container_width=True
        )

        _tampilkan_korelasi(
            data_mileage,
            "mileage_km",
            "price_juta",
            "jarak tempuh",
            "harga",
        )
    else:
        st.info("Data jarak tempuh belum cukup untuk dianalisis.")

    st.divider()

    # -------------------------------------
    # Engine CC vs harga
    # -------------------------------------

    st.markdown("#### Kapasitas Mesin dan Harga")

    data_mesin = data.dropna(
        subset=["engine_cc_clean", "price_juta"]
    )

    data_mesin = data_mesin[
        (data_mesin["engine_cc_clean"] > 0)
        & (data_mesin["price_juta"] > 0)
    ]

    if len(data_mesin) >= 3:
        fig_mesin = _scatter_plot(
            data=data_mesin,
            x="engine_cc_clean",
            y="price_juta",
            judul="Hubungan Kapasitas Mesin dengan Harga",
            label_x="Kapasitas Mesin (CC)",
            label_y="Harga (juta rupiah)",
            warna=PALET_KURVA[1],
            tampilkan_tren=tampilkan_tren,
            log_y=log_y,
        )

        st.plotly_chart(
            fig_mesin,
            use_container_width=True
        )

        _tampilkan_korelasi(
            data_mesin,
            "engine_cc_clean",
            "price_juta",
            "kapasitas mesin",
            "harga",
        )
    else:
        st.info("Data kapasitas mesin belum cukup untuk dianalisis.")

    st.divider()

    # -------------------------------------
    # Distribusi harga per kelas mesin
    # -------------------------------------

    st.markdown("#### Distribusi Harga Berdasarkan Kapasitas Mesin")

    data_kelas = data_mesin.copy()

    if not data_kelas.empty:
        data_kelas["kelas_mesin"] = pd.cut(
            data_kelas["engine_cc_clean"],
            bins=[0, 1000, 1500, 2000, np.inf],
            labels=[
                "≤ 1.000 CC",
                "1.001–1.500 CC",
                "1.501–2.000 CC",
                "> 2.000 CC",
            ],
            include_lowest=True,
        )

        data_kelas = data_kelas.dropna(
            subset=["kelas_mesin"]
        )

        if not data_kelas.empty:
            fig_kelas = _overlapping_density(
                data=data_kelas,
                kolom="price_juta",
                kategori="kelas_mesin",
                urutan=[
                    "≤ 1.000 CC",
                    "1.001–1.500 CC",
                    "1.501–2.000 CC",
                    "> 2.000 CC",
                ],
                judul="Distribusi Harga Menurut Kelas Mesin",
                judul_x="Harga (juta rupiah)",
            )

            st.plotly_chart(
                fig_kelas,
                use_container_width=True
            )

            ringkasan_kelas = (
                data_kelas.groupby(
                    "kelas_mesin",
                    observed=False
                )["price_juta"]
                .agg(
                    jumlah="count",
                    median="median",
                )
                .dropna()
                .reset_index()
            )

            ringkasan_kelas["median"] = (
                ringkasan_kelas["median"]
                .apply(_format_juta)
            )

            ringkasan_kelas = ringkasan_kelas.rename(
                columns={
                    "kelas_mesin": "Kelas Mesin",
                    "jumlah": "Jumlah Listing",
                    "median": "Median Harga",
                }
            )

            st.dataframe(
                ringkasan_kelas,
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Tidak ada data yang masuk ke kelas mesin.")
    else:
        st.info("Data kapasitas mesin belum tersedia.")
