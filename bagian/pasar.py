
import streamlit as st
import pandas as pd
import plotly.express as px


# ============================================================
# 1. KONFIGURASI WARNA
# ============================================================

WARNA = {
    "biru": "#315FAD",
    "biru_muda": "#58A9DF",
    "lavender": "#8B83B5",
    "pink": "#C77AAE",
    "hijau": "#6D9C7B",
    "hijau_tua": "#34764A",
    "teks": "#202A35",
    "sekunder": "#78818D",
    "border": "#E3E6ED",
}

PALETTE = [
    "#315FAD",
    "#58A9DF",
    "#8B83B5",
    "#C77AAE",
    "#6D9C7B",
    "#A7B39B",
    "#C5B6D9",
    "#D5A9C7",
    "#A8C9DF",
    "#B8D8BE",
]

TEMA = "plotly_white"


# ============================================================
# 2. FORMAT ANGKA
# ============================================================

def format_angka(nilai):
    return f"{nilai:,.0f}".replace(",", ".")


def format_rupiah(nilai):
    if pd.isna(nilai):
        return "Tidak tersedia"

    return "Rp" + format_angka(nilai)


def format_juta(nilai):
    if pd.isna(nilai):
        return "Tidak tersedia"

    nilai_juta = nilai / 1_000_000

    if nilai_juta >= 1_000:
        return (
            "Rp"
            + f"{nilai_juta / 1_000:,.1f}".replace(".", ",")
            + " M"
        )

    return "Rp" + format_angka(nilai_juta) + " jt"


def cari_kolom(df, pilihan):
    kolom = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    for nama in pilihan:
        if nama.lower() in kolom:
            return kolom[nama.lower()]

    return None


# ============================================================
# 3. PERSIAPAN DATA
# ============================================================

def siapkan_data(df):

    data = df.copy()

    mapping = {
        "brand": ["brand", "merek", "merk"],
        "price": ["price", "harga", "harga mobil"],
        "year": ["year", "tahun", "tahun produksi"],
        "transmisi": [
            "transmisi",
            "transmission",
            "transmisi mobil"
        ],
        "bahan_bakar": [
            "tipe bahan bakar",
            "fuel type",
            "fuel",
            "bahan bakar",
            "tipe_bahan_bakar"
        ]
    }

    hasil_mapping = {}

    for nama_baru, alternatif in mapping.items():
        kolom = cari_kolom(data, alternatif)

        if kolom is not None:
            hasil_mapping[nama_baru] = kolom

    wajib = [
        "brand",
        "price",
        "year",
        "transmisi",
        "bahan_bakar"
    ]

    kurang = [
        kolom for kolom in wajib
        if kolom not in hasil_mapping
    ]

    if kurang:
        st.error(
            "Kolom penting belum ditemukan: "
            + ", ".join(kurang)
        )
        st.write("Kolom tersedia:", data.columns.tolist())
        return None

    data = data.rename(
        columns={
            hasil_mapping[nama]: nama
            for nama in hasil_mapping
        }
    )

    for kolom in ["price", "year"]:
        data[kolom] = pd.to_numeric(
            data[kolom],
            errors="coerce"
        )

    for kolom in [
        "brand",
        "transmisi",
        "bahan_bakar"
    ]:
        data[kolom] = (
            data[kolom]
            .astype("string")
            .str.strip()
            .replace(["", "nan", "None", "<NA>"], pd.NA)
        )

    data = data.dropna(subset=["price"])
    data = data[data["price"] > 0].copy()

    data["harga_juta"] = data["price"] / 1_000_000

    data["segmen_harga"] = pd.cut(
        data["price"],
        bins=[
            0,
            100_000_000,
            250_000_000,
            500_000_000,
            1_000_000_000,
            float("inf")
        ],
        labels=[
            "Di bawah Rp100 juta",
            "Rp100–250 juta",
            "Rp250–500 juta",
            "Rp500 juta–1 miliar",
            "Di atas Rp1 miliar"
        ],
        include_lowest=True
    )

    return data


# ============================================================
# 4. KPI CARDS
# ============================================================

def tampilkan_kpi(total, merek, median, rata_rata):

    kpi = [
        ("Total Listing", format_angka(total), "blue"),
        ("Jumlah Merek", format_angka(merek), "purple"),
        ("Median Harga", format_juta(median), "pink"),
        ("Rata-rata Harga", format_juta(rata_rata), "green"),
    ]

    html = '<div class="kpi-grid">'

    for label, nilai, warna in kpi:
        html += f"""
        <div class="kpi-card {warna}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{nilai}</div>
        </div>
        """

    html += "</div>"

    st.markdown(html, unsafe_allow_html=True)


# ============================================================
# 5. GRAFIK TOP MEREK
# ============================================================

def grafik_merek(data):

    frekuensi = (
        data["brand"]
        .dropna()
        .value_counts()
        .head(10)
        .sort_values()
        .reset_index()
    )

    frekuensi.columns = [
        "Merek",
        "Jumlah Listing"
    ]

    fig = px.bar(
        frekuensi,
        x="Jumlah Listing",
        y="Merek",
        orientation="h",
        text="Jumlah Listing",
        color_discrete_sequence=[WARNA["biru"]]
    )

    fig.update_traces(
        textposition="outside",
        marker_line_width=0,
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Jumlah listing: %{x:,}"
            "<extra></extra>"
        )
    )

    fig.update_layout(
        template=TEMA,
        height=330,
        showlegend=False,
        margin=dict(t=10, l=5, r=35, b=10),
        xaxis_title="Jumlah Listing",
        yaxis_title="",
        font=dict(family="Poppins", size=11),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )

    fig.update_xaxes(showgrid=True, gridcolor="#EEF0F4")
    fig.update_yaxes(showgrid=False)

    return fig, frekuensi


# ============================================================
# 6. GRAFIK DISTRIBUSI HARGA
# ============================================================

def grafik_histogram(data):

    fig = px.histogram(
        data,
        x="harga_juta",
        nbins=35,
        color_discrete_sequence=[WARNA["biru_muda"]],
    )

    fig.update_traces(
        marker_line_width=0,
        hovertemplate=(
            "Rentang harga: %{x:.0f} juta<br>"
            "Jumlah listing: %{y}"
            "<extra></extra>"
        )
    )

    fig.update_layout(
        template=TEMA,
        height=330,
        margin=dict(t=10, l=5, r=10, b=10),
        xaxis_title="Harga (juta rupiah)",
        yaxis_title="Jumlah Listing",
        font=dict(family="Poppins", size=11),
        bargap=0.08,
        showlegend=False,
        plot_bgcolor="white",
        paper_bgcolor="white",
    )

    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="#EEF0F4")

    return fig


# ============================================================
# 7. GRAFIK KOMPOSISI
# ============================================================

def grafik_donut(data, kolom, judul):

    ringkasan = (
        data[kolom]
        .dropna()
        .value_counts()
        .rename_axis("Kategori")
        .reset_index(name="Jumlah")
    )

    if ringkasan.empty:
        return None, ringkasan

    fig = px.pie(
        ringkasan,
        names="Kategori",
        values="Jumlah",
        hole=0.62,
        color_discrete_sequence=PALETTE
    )

    fig.update_traces(
        textposition="inside",
        textinfo="percent",
        hovertemplate=(
            "<b>%{label}</b><br>"
            "Jumlah: %{value:,}<br>"
            "Proporsi: %{percent}"
            "<extra></extra>"
        )
    )

    fig.update_layout(
        template=TEMA,
        height=270,
        margin=dict(t=10, l=5, r=5, b=5),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.08,
            xanchor="center",
            x=0.5,
            font=dict(size=9)
        ),
        font=dict(family="Poppins", size=10),
    )

    return fig, ringkasan


# ============================================================
# 8. FILTER PASAR
# ============================================================

def filter_pasar(data):

    with st.expander("Filter Gambaran Pasar", expanded=False):

        kolom1, kolom2 = st.columns(2)

        with kolom1:
            merek = sorted(
                data["brand"].dropna().unique().tolist()
            )

            pilihan_merek = st.multiselect(
                "Merek Kendaraan",
                options=merek,
                default=merek,
                key="pasar_merek"
            )

        with kolom2:
            tahun_valid = data["year"].dropna()

            if not tahun_valid.empty:
                tahun_min = int(tahun_valid.min())
                tahun_max = int(tahun_valid.max())

                if tahun_min < tahun_max:
                    pilihan_tahun = st.slider(
                        "Tahun Produksi",
                        min_value=tahun_min,
                        max_value=tahun_max,
                        value=(tahun_min, tahun_max),
                        key="pasar_tahun"
                    )
                else:
                    pilihan_tahun = (tahun_min, tahun_max)
            else:
                pilihan_tahun = None

        kolom3, kolom4 = st.columns(2)

        harga_min = int(data["price"].min() / 1_000_000)
        harga_max = int(data["price"].max() / 1_000_000) + 1

        with kolom3:
            pilihan_harga = st.slider(
                "Rentang Harga (Juta Rupiah)",
                min_value=harga_min,
                max_value=max(harga_min + 1, harga_max),
                value=(harga_min, max(harga_min + 1, harga_max)),
                key="pasar_harga"
            )

        with kolom4:
            transmisi = sorted(
                data["transmisi"].dropna().unique().tolist()
            )

            pilihan_transmisi = st.multiselect(
                "Transmisi",
                options=transmisi,
                default=transmisi,
                key="pasar_transmisi"
            )

        bahan = sorted(
            data["bahan_bakar"].dropna().unique().tolist()
        )

        pilihan_bahan = st.multiselect(
            "Bahan Bakar",
            options=bahan,
            default=bahan,
            key="pasar_bahan"
        )

    hasil = data[
        data["brand"].isin(pilihan_merek)
        & data["transmisi"].isin(pilihan_transmisi)
        & data["bahan_bakar"].isin(pilihan_bahan)
        & data["price"].between(
            pilihan_harga[0] * 1_000_000,
            pilihan_harga[1] * 1_000_000
        )
    ].copy()

    if pilihan_tahun is not None:
        hasil = hasil[
            hasil["year"].between(
                pilihan_tahun[0],
                pilihan_tahun[1]
            )
        ]

    return hasil


# ============================================================
# 9. INSIGHT PASAR
# ============================================================

def tampilkan_insight(data, frekuensi_merek):

    st.markdown("**Insight Pasar**")

    total = len(data)

    if total == 0:
        return

    merek_utama = data["brand"].value_counts()

    segmen = data["segmen_harga"].value_counts()

    transmisi = data["transmisi"].value_counts()
    bahan = data["bahan_bakar"].value_counts()

    median = data["price"].median()
    rata = data["price"].mean()

    kolom1, kolom2 = st.columns(2)

    with kolom1:
        if not merek_utama.empty:
            st.markdown(
                f"""
                <div class="insight-card">
                    <b>Merek paling dominan</b>
                    <p>{merek_utama.index[0]} memiliki
                    {format_angka(merek_utama.iloc[0])} listing.</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        if not segmen.empty:
            st.markdown(
                f"""
                <div class="insight-card">
                    <b>Segmen harga terbanyak</b>
                    <p>{segmen.index[0]} merupakan
                    kelompok harga dengan listing terbanyak.</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    with kolom2:
        if not transmisi.empty:
            st.markdown(
                f"""
                <div class="insight-card">
                    <b>Transmisi dominan</b>
                    <p>{transmisi.index[0]} mencakup
                    {transmisi.iloc[0] / total * 100:.1f}% listing.</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        if not bahan.empty:
            st.markdown(
                f"""
                <div class="insight-card">
                    <b>Bahan bakar dominan</b>
                    <p>{bahan.index[0]} mencakup
                    {bahan.iloc[0] / total * 100:.1f}% listing.</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    if rata > median:
        st.caption(
            "Rata-rata harga lebih tinggi daripada median. "
            "Beberapa kendaraan berharga tinggi dapat "
            "memengaruhi nilai rata-rata."
        )
    elif rata < median:
        st.caption(
            "Rata-rata harga lebih rendah daripada median. "
            "Beberapa kendaraan berharga rendah dapat "
            "memengaruhi nilai rata-rata."
        )


# ============================================================
# 10. DASHBOARD UTAMA
# ============================================================

def tampilkan_pasar(df):

    data = siapkan_data(df)

    if data is None or data.empty:
        return

    st.markdown(
        '<div class="market-title">Snapshot Pasar</div>'
        '<div class="market-intro">'
        'Ringkasan karakteristik pasar mobil bekas '
        'berdasarkan data listing.'
        '</div>',
        unsafe_allow_html=True
    )

    # Filter ditempatkan di konten, bukan sidebar
    data_filter = filter_pasar(data)

    if data_filter.empty:
        st.warning(
            "Tidak terdapat data yang sesuai dengan filter."
        )
        return

    st.caption(
        f"Menampilkan {format_angka(len(data_filter))} "
        f"dari {format_angka(len(data))} listing."
    )

    # KPI
    tampilkan_kpi(
        total=len(data_filter),
        merek=data_filter["brand"].nunique(),
        median=data_filter["price"].median(),
        rata_rata=data_filter["price"].mean()
    )

    # Grafik utama
    st.markdown("### Struktur Pasar")

    kolom1, kolom2 = st.columns(2, gap="medium")

    fig_merek, frekuensi_merek = grafik_merek(data_filter)
    fig_harga = grafik_histogram(data_filter)

    with kolom1:
        st.markdown("**Top 10 Merek Kendaraan**")
        st.plotly_chart(
            fig_merek,
            use_container_width=True,
            config={"displayModeBar": False}
        )

    with kolom2:
        st.markdown("**Distribusi Harga Penawaran**")
        st.plotly_chart(
            fig_harga,
            use_container_width=True,
            config={"displayModeBar": False}
        )

    # Komposisi kendaraan
    st.markdown("### Karakteristik Kendaraan")

    col_trans, col_bahan = st.columns(2, gap="medium")

    fig_trans, tabel_trans = grafik_donut(
        data_filter,
        "transmisi",
        "Komposisi Transmisi"
    )

    fig_bahan, tabel_bahan = grafik_donut(
        data_filter,
        "bahan_bakar",
        "Komposisi Bahan Bakar"
    )

    with col_trans:
        st.markdown("**Komposisi Transmisi**")
        if fig_trans is not None:
            st.plotly_chart(
                fig_trans,
                use_container_width=True,
                config={"displayModeBar": False}
            )

    with col_bahan:
        st.markdown("**Komposisi Bahan Bakar**")
        if fig_bahan is not None:
            st.plotly_chart(
                fig_bahan,
                use_container_width=True,
                config={"displayModeBar": False}
            )

    # Insight
    st.markdown("### Ringkasan Temuan")
    tampilkan_insight(data_filter, frekuensi_merek)

    # Data lengkap
    with st.expander("Lihat data dan statistik lengkap"):

        st.markdown("**Statistik Deskriptif**")

        kolom_numerik = data_filter.select_dtypes(
            include="number"
        ).columns.tolist()

        kolom_statistik = [
            kolom for kolom in kolom_numerik
            if kolom != "harga_juta"
        ]

        if kolom_statistik:
            statistik = (
                data_filter[kolom_statistik]
                .describe()
                .T
                .round(2)
            )

            st.dataframe(
                statistik,
                use_container_width=True
            )

        st.markdown("**Data Kendaraan**")

        st.dataframe(
            data_filter,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Unduh Data Hasil Filter",
            data=data_filter.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="data_gambaran_pasar.csv",
            mime="text/csv"
        )

    st.caption(
        "Catatan: Harga merupakan harga penawaran pada dataset, "
        "bukan harga transaksi. Analisis ini bersifat deskriptif "
        "dan tidak menunjukkan hubungan sebab-akibat."
    )
