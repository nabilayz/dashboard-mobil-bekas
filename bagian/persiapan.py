
import html

import pandas as pd
import plotly.express as px
import streamlit as st

from utilitas import WARNA, baca_laporan, angka


# =========================================================
# 1. HELPER
# =========================================================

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


def _layout_chart(fig, height=380):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=15, r=15, t=50, b=25),
        font=dict(
            family="Poppins, sans-serif",
            size=11,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend_title_text="",
    )

    return fig


# =========================================================
# 2. AUDIT KUALITAS DATA
# =========================================================

def audit(df):

    st.markdown("### Ringkasan Kualitas Data")

    st.caption(
        "Tinjauan jumlah observasi, penanda kualitas data, "
        "dan karakteristik kendaraan setelah proses pengolahan."
    )

    data = df.copy()

    jumlah_listing = len(data)

    # Menghitung dimensi yang ditandai
    if "flag_dimensi" in data.columns:
        flag = data["flag_dimensi"]

        if flag.dtype == bool:
            jumlah_dimensi = int(flag.fillna(False).sum())
        else:
            jumlah_dimensi = int(
                flag.astype(str)
                .str.lower()
                .isin(["true", "1", "yes"])
                .sum()
            )
    else:
        jumlah_dimensi = 0

    # Menghitung kendaraan listrik
    if "tipe_bahan_bakar" in data.columns:
        jumlah_listrik = int(
            data["tipe_bahan_bakar"]
            .astype(str)
            .str.lower()
            .eq("electric")
            .sum()
        )
    else:
        jumlah_listrik = 0

    st.markdown("#### Indikator Kualitas Data")

    k1, k2, k3 = st.columns(3, gap="small")

    with k1:
        _kartu_kpi(
            "LISTING SETELAH PENGOLAHAN",
            angka(jumlah_listing),
            "Observasi dalam dataset",
            "blue",
        )

    with k2:
        _kartu_kpi(
            "DIMENSI DITANDAI",
            angka(jumlah_dimensi),
            "Memiliki penanda dimensi tidak wajar",
            "pink",
        )

    with k3:
        _kartu_kpi(
            "KENDARAAN LISTRIK",
            angka(jumlah_listrik),
            "Berdasarkan jenis bahan bakar",
            "green",
        )

    st.divider()

    # -----------------------------------------------------
    # INFORMASI PROSES PENGOLAHAN
    # -----------------------------------------------------

    st.markdown("#### Riwayat Pengolahan Data")

    col1, col2 = st.columns(2, gap="medium")

    with col1:
        with st.container(border=True):
            st.markdown("**Data awal**")
            st.markdown(
                '<div style="font-size:30px;font-weight:700;">1.980</div>',
                unsafe_allow_html=True,
            )
            st.caption(
                "Observasi hasil pengumpulan data, "
                "berdasarkan infografis proyek."
            )

    with col2:
        with st.container(border=True):
            st.markdown("**Dataset setelah pembersihan**")
            st.markdown(
                '<div style="font-size:30px;font-weight:700;">1.460</div>',
                unsafe_allow_html=True,
            )
            st.caption(
                "Observasi setelah proses pembersihan sebelumnya."
            )

    st.info(
        "Tidak ada penghapusan baris dalam pengolahan lanjutan. "
        "Kapasitas mesin dan tangki kendaraan listrik ditandai "
        "tidak berlaku untuk eksplorasi. Dimensi yang tidak wajar "
        "diberi penanda, bukan langsung dihapus."
    )

    # -----------------------------------------------------
    # RINCIAN PENANDA
    # -----------------------------------------------------

    with st.expander("Lihat rincian penanganan data"):

        st.markdown(
            """
            - **Kapasitas mesin dan tangki:** ditandai tidak berlaku
              untuk kendaraan listrik.
            - **Dimensi kendaraan:** nilai yang tidak wajar diberi
              penanda agar dapat ditinjau dalam analisis.
            - **Penghapusan observasi:** tidak dilakukan pada tahap
              pengolahan lanjutan.
            """
        )

        if "flag_dimensi" in data.columns:
            st.caption(
                f"Jumlah observasi dengan penanda dimensi: "
                f"{angka(jumlah_dimensi)}."
            )

        if "tipe_bahan_bakar" in data.columns:
            komposisi = (
                data["tipe_bahan_bakar"]
                .value_counts(dropna=False)
                .rename_axis("Jenis bahan bakar")
                .reset_index(name="Jumlah listing")
            )

            st.markdown("**Komposisi jenis bahan bakar**")

            st.dataframe(
                komposisi,
                use_container_width=True,
                hide_index=True,
            )


# =========================================================
# 3. FEATURE SELECTION
# =========================================================

def seleksi():

    st.markdown("### Seleksi Variabel Numerik")

    st.caption(
        "Hubungan masing-masing variabel numerik dengan harga "
        "berdasarkan korelasi Spearman pada data pelatihan."
    )

    # -----------------------------------------------------
    # LOAD HASIL SELEKSI
    # -----------------------------------------------------

    try:
        hasil = baca_laporan(
            "Hasil_Feature_Selection.xlsx",
            "Seleksi_Numerik",
        )

    except FileNotFoundError:
        st.error(
            "File Hasil_Feature_Selection.xlsx tidak ditemukan. "
            "Pastikan file tersedia di folder utama proyek."
        )
        return

    except Exception as error:
        st.error(
            f"Hasil seleksi variabel gagal dibaca: {error}"
        )
        return

    if hasil is None or hasil.empty:
        st.warning("Tabel hasil seleksi variabel masih kosong.")
        return

    kolom_wajib = ["variabel", "korelasi"]

    kolom_hilang = [
        kolom for kolom in kolom_wajib
        if kolom not in hasil.columns
    ]

    if kolom_hilang:
        st.error(
            "Kolom yang diperlukan tidak ditemukan: "
            + ", ".join(kolom_hilang)
        )
        return

    hasil = hasil.copy()

    hasil["korelasi"] = pd.to_numeric(
        hasil["korelasi"],
        errors="coerce",
    )

    hasil = hasil.dropna(
        subset=["korelasi"]
    )

    if hasil.empty:
        st.warning(
            "Tidak ada nilai korelasi numerik yang dapat ditampilkan."
        )
        return

    # -----------------------------------------------------
    # LABEL VARIABEL
    # -----------------------------------------------------

    nama = {
        "lebar_mm": "Lebar kendaraan",
        "veld_belakang_inci": "Velg belakang",
        "velg_belakang_inci": "Velg belakang",
        "velg_depan_inci": "Velg depan",
        "engine_cc_clean": "Kapasitas mesin",
        "panjang_mm": "Panjang kendaraan",
        "tangki_clean": "Kapasitas tangki",
        "jarak_roda_mm": "Jarak sumbu roda",
        "mileage_km": "Jarak tempuh",
        "pintu": "Jumlah pintu",
        "year": "Tahun produksi",
        "kapasitas_kursi": "Kapasitas kursi",
        "tinggi_mm": "Tinggi kendaraan",
    }

    hasil["Variabel"] = (
        hasil["variabel"]
        .map(nama)
        .fillna(hasil["variabel"].astype(str))
    )

    hasil["Arah"] = hasil["korelasi"].apply(
        lambda x: "Positif" if x >= 0 else "Negatif"
    )

    hasil["abs_korelasi"] = hasil["korelasi"].abs()

    hasil = hasil.sort_values(
        "abs_korelasi",
        ascending=True,
    )

    # -----------------------------------------------------
    # KPI FEATURE SELECTION
    # -----------------------------------------------------

    nilai_terkuat = hasil.loc[
        hasil["abs_korelasi"].idxmax()
    ]

    nilai_terlemah = hasil.loc[
        hasil["abs_korelasi"].idxmin()
    ]

    k1, k2, k3 = st.columns(3, gap="small")

    with k1:
        _kartu_kpi(
            "JUMLAH VARIABEL",
            angka(len(hasil)),
            "Variabel numerik yang dianalisis",
            "blue",
        )

    with k2:
        _kartu_kpi(
            "KORELASI TERKUAT",
            f"{nilai_terkuat['korelasi']:.3f}",
            nilai_terkuat["Variabel"],
            "purple",
        )

    with k3:
        _kartu_kpi(
            "KORELASI TERLEMAH",
            f"{nilai_terlemah['korelasi']:.3f}",
            nilai_terlemah["Variabel"],
            "pink",
        )

    st.divider()

    # -----------------------------------------------------
    # GRAFIK KORELASI
    # -----------------------------------------------------

    st.markdown("#### Korelasi Spearman terhadap Harga")

    fig = px.bar(
        hasil,
        x="korelasi",
        y="Variabel",
        color="Arah",
        orientation="h",
        text="korelasi",
        color_discrete_map={
            "Positif": WARNA[0],
            "Negatif": WARNA[3],
        },
        labels={
            "korelasi": "Koefisien Spearman",
            "Variabel": "Variabel numerik",
            "Arah": "Arah hubungan",
        },
        title="Hubungan Variabel Numerik dengan Harga",
    )

    fig.update_traces(
        texttemplate="%{x:.3f}",
        textposition="outside",
        cliponaxis=False,
    )

    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color="#777777",
    )

    fig.update_layout(
        xaxis_range=[
            min(-1, hasil["korelasi"].min() - 0.15),
            max(1, hasil["korelasi"].max() + 0.15),
        ],
        showlegend=True,
    )

    _layout_chart(
        fig,
        max(350, len(hasil) * 38 + 100),
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    # -----------------------------------------------------
    # INTERPRETASI
    # -----------------------------------------------------

    st.markdown("#### Interpretasi")

    arah = (
        "positif"
        if nilai_terkuat["korelasi"] > 0
        else "negatif"
        if nilai_terkuat["korelasi"] < 0
        else "netral"
    )

    st.info(
        f"Variabel dengan korelasi absolut terbesar terhadap harga "
        f"adalah **{nilai_terkuat['Variabel']}**, dengan nilai "
        f"Spearman **{nilai_terkuat['korelasi']:.3f}**. "
        f"Arah hubungannya {arah}."
    )

    st.caption(
        "Korelasi dihitung pada data pelatihan. Korelasi bukan bukti "
        "sebab-akibat dan tidak secara langsung menunjukkan "
        "performa prediksi model."
    )

    # -----------------------------------------------------
    # TABEL
    # -----------------------------------------------------

    with st.expander("Lihat tabel lengkap hasil feature selection"):

        tabel = hasil[
            [
                "Variabel",
                "korelasi",
                "Arah",
            ]
        ].copy()

        tabel = tabel.rename(
            columns={
                "korelasi": "Korelasi Spearman",
            }
        )

        tabel["Korelasi Spearman"] = (
            tabel["Korelasi Spearman"].round(4)
        )

        st.dataframe(
            tabel,
            use_container_width=True,
            hide_index=True,
        )
