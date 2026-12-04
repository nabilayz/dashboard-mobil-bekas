import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


# ============================================================
# 1. KONFIGURASI
# ============================================================

WARNA = {
    "hijau_tua": "#29372F",
    "olive": "#657754",
    "hijau_muda": "#A7B39B",
    "cream": "#F6F3EA",
    "terracotta": "#B64B39",
    "gold": "#C58D54",
    "abu": "#777777"
}

PALETTE = [
    "#29372F",
    "#657754",
    "#A7B39B",
    "#C58D54",
    "#B64B39",
    "#D9C39B"
]

TEMA = "plotly_white"


# ============================================================
# 2. FUNGSI PENDUKUNG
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
        return "Rp" + f"{nilai_juta / 1_000:,.1f}".replace(".", ",") + " M"
    return "Rp" + format_angka(nilai_juta) + " jt"


def cari_kolom(df, pilihan):
    """
    Mencari nama kolom berdasarkan beberapa kemungkinan
    penamaan agar lebih fleksibel.
    """
    kolom = {str(c).strip().lower(): c for c in df.columns}

    for nama in pilihan:
        if nama.lower() in kolom:
            return kolom[nama.lower()]

    return None


def siapkan_data(df):
    """
    Menyiapkan salinan DataFrame dan menyeragamkan
    nama kolom yang digunakan dalam dashboard.
    """

    data = df.copy()

    mapping = {
        "brand": ["brand", "merek", "merk"],
        "price": ["price", "harga", "harga mobil"],
        "year": ["year", "tahun", "tahun produksi"],
        "transmisi": [
            "Transmisi", "transmission", "transmisi mobil"
        ],
        "bahan_bakar": [
            "Tipe Bahan Bakar", "fuel type",
            "fuel", "bahan bakar", "tipe bahan bakar",
            "tipe_bahan_bakar"
        ]
    }

    hasil_mapping = {}

    for nama_baru, alternatif in mapping.items():
        kolom = cari_kolom(data, alternatif)

        if kolom is not None:
            hasil_mapping[nama_baru] = kolom

    wajib = ["brand", "price", "year", "transmisi", "bahan_bakar"]

    kurang = [
        kolom for kolom in wajib
        if kolom not in hasil_mapping
    ]

    if kurang:
        st.error(
            "Beberapa kolom penting belum ditemukan: "
            + ", ".join(kurang)
        )

        st.write("Kolom yang tersedia dalam dataset:")
        st.write(data.columns.tolist())

        return None

    data = data.rename(
        columns={
            hasil_mapping[nama]: nama
            for nama in hasil_mapping
        }
    )

    # Mengubah harga dan tahun menjadi numerik
    for kolom in ["price", "year"]:
        data[kolom] = pd.to_numeric(
            data[kolom], errors="coerce"
        )

    # Membersihkan kategori
    for kolom in [
        "brand", "transmisi", "bahan_bakar"
    ]:
        data[kolom] = (
            data[kolom]
            .astype("string")
            .str.strip()
        )

        data[kolom] = data[kolom].replace(
            ["", "nan", "None", "<NA>"],
            pd.NA
        )

    # Menghapus harga yang tidak valid
    data = data.dropna(subset=["price"])
    data = data[data["price"] > 0]

    # Membuat variabel harga dalam juta
    data["harga_juta"] = data["price"] / 1_000_000

    # Kategori segmen harga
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
# 3. FUNGSI GRAFIK
# ============================================================

def grafik_treemap(data):
    frekuensi = (
        data["brand"]
        .dropna()
        .value_counts()
        .rename_axis("Merek")
        .reset_index(name="Jumlah Listing")
    )

    fig = px.treemap(
        frekuensi,
        path=["Merek"],
        values="Jumlah Listing",
        color="Jumlah Listing",
        color_continuous_scale=[
            "#F6F3EA",
            "#A7B39B",
            "#657754",
            "#29372F"
        ],
        title="Komposisi Listing Berdasarkan Merek"
    )

    fig.update_traces(
        textinfo="label+value+percent root",
        hovertemplate=(
            "<b>%{label}</b><br>"
            "Jumlah listing: %{value}<br>"
            "Proporsi: %{percentRoot:.1%}"
            "<extra></extra>"
        )
    )

    fig.update_layout(
        template=TEMA,
        height=450,
        margin=dict(t=55, l=10, r=10, b=10),
        coloraxis_showscale=False
    )

    return fig, frekuensi


def grafik_histogram(data):
    fig = px.histogram(
        data,
        x="harga_juta",
        nbins=30,
        color_discrete_sequence=[WARNA["olive"]],
        title="Distribusi Harga Mobil Bekas",
        labels={
            "harga_juta": "Harga (Juta Rupiah)",
            "count": "Jumlah Listing"
        }
    )

    fig.update_layout(
        template=TEMA,
        height=400,
        bargap=0.08,
        xaxis_title="Harga (Juta Rupiah)",
        yaxis_title="Jumlah Listing",
        margin=dict(t=55, l=15, r=15, b=15)
    )

    return fig


def grafik_segmen(data):
    urutan = [
        "Di bawah Rp100 juta",
        "Rp100–250 juta",
        "Rp250–500 juta",
        "Rp500 juta–1 miliar",
        "Di atas Rp1 miliar"
    ]

    ringkasan = (
        data["segmen_harga"]
        .value_counts(sort=False)
        .reindex(urutan, fill_value=0)
        .rename_axis("Segmen Harga")
        .reset_index(name="Jumlah Listing")
    )

    ringkasan["Persentase"] = (
        ringkasan["Jumlah Listing"]
        / ringkasan["Jumlah Listing"].sum() * 100
    )

    fig = px.bar(
        ringkasan,
        x="Segmen Harga",
        y="Jumlah Listing",
        text="Jumlah Listing",
        color="Segmen Harga",
        color_discrete_sequence=PALETTE,
        title="Jumlah Listing Berdasarkan Segmen Harga"
    )

    fig.update_traces(
        textposition="outside"
    )

    fig.update_layout(
        template=TEMA,
        height=400,
        showlegend=False,
        xaxis_title="Segmen Harga",
        yaxis_title="Jumlah Listing"
    )

    return fig, ringkasan


def grafik_komposisi(data, kolom, judul):
    frekuensi = (
        data[kolom]
        .dropna()
        .value_counts()
        .rename_axis("Kategori")
        .reset_index(name="Jumlah")
    )

    if frekuensi.empty:
        return None, frekuensi

    frekuensi["Persentase"] = (
        frekuensi["Jumlah"]
        / frekuensi["Jumlah"].sum() * 100
    )

    fig = go.Figure()

    for i, baris in frekuensi.iterrows():
        fig.add_trace(
            go.Bar(
                x=[baris["Persentase"]],
                y=["Seluruh Listing"],
                name=str(baris["Kategori"]),
                orientation="h",
                marker_color=PALETTE[i % len(PALETTE)],
                text=f"{baris['Persentase']:.1f}%",
                textposition="inside",
                customdata=[[baris["Jumlah"]]],
                hovertemplate=(
                    "<b>%{fullData.name}</b><br>"
                    "Persentase: %{x:.1f}%<br>"
                    "Jumlah: %{customdata[0]}"
                    "<extra></extra>"
                )
            )
        )

    fig.update_layout(
        title=judul,
        template=TEMA,
        barmode="stack",
        height=230,
        xaxis=dict(
            title="Persentase (%)",
            range=[0, 100]
        ),
        yaxis=dict(title=""),
        legend_title="Kategori",
        margin=dict(t=55, l=10, r=10, b=30)
    )

    return fig, frekuensi


# ============================================================
# 4. FUNGSI UTAMA DASHBOARD
# ============================================================

def tampilkan_pasar(df):

    # --------------------------------------------------------
    # PERSIAPAN DATA
    # --------------------------------------------------------

    data = siapkan_data(df)

    if data is None or data.empty:
        return

    st.markdown('<div class="market-title">Snapshot Pasar</div><div class="market-intro">Sesuaikan filter untuk melihat segmen pasar yang kamu incar.</div>', unsafe_allow_html=True)

    # --------------------------------------------------------
    # FILTER INTERAKTIF
    # --------------------------------------------------------

    st.sidebar.subheader("Filter Gambaran Pasar")

    merek = sorted(
        data["brand"].dropna().unique().tolist()
    )

    pilihan_merek = st.sidebar.multiselect(
        "Merek Kendaraan",
        options=merek,
        default=merek,
        key="pasar_merek"
    )

    tahun_valid = data["year"].dropna()

    if not tahun_valid.empty:
        tahun_min = int(tahun_valid.min())
        tahun_max = int(tahun_valid.max())

        if tahun_min < tahun_max:
            pilihan_tahun = st.sidebar.slider(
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

    harga_min = float(data["price"].min())
    harga_max = float(data["price"].max())

    if harga_min < harga_max:
        pilihan_harga = st.sidebar.slider(
            "Rentang Harga (Juta Rupiah)",
            min_value=int(harga_min / 1_000_000),
            max_value=int(harga_max / 1_000_000) + 1,
            value=(
                int(harga_min / 1_000_000),
                int(harga_max / 1_000_000) + 1
            ),
            key="pasar_harga"
        )
    else:
        pilihan_harga = (
            int(harga_min / 1_000_000),
            int(harga_max / 1_000_000) + 1
        )

    daftar_transmisi = sorted(
        data["transmisi"].dropna().unique().tolist()
    )

    pilihan_transmisi = st.sidebar.multiselect(
        "Transmisi",
        options=daftar_transmisi,
        default=daftar_transmisi,
        key="pasar_transmisi"
    )

    daftar_bahan = sorted(
        data["bahan_bakar"].dropna().unique().tolist()
    )

    pilihan_bahan = st.sidebar.multiselect(
        "Bahan Bakar",
        options=daftar_bahan,
        default=daftar_bahan,
        key="pasar_bahan"
    )

    # --------------------------------------------------------
    # MENERAPKAN FILTER
    # --------------------------------------------------------

    data_filter = data[
        data["brand"].isin(pilihan_merek)
        & data["transmisi"].isin(pilihan_transmisi)
        & data["bahan_bakar"].isin(pilihan_bahan)
        & data["price"].between(
            pilihan_harga[0] * 1_000_000,
            pilihan_harga[1] * 1_000_000
        )
    ].copy()

    if pilihan_tahun is not None:
        data_filter = data_filter[
            data_filter["year"].between(
                pilihan_tahun[0],
                pilihan_tahun[1]
            )
        ]

    if data_filter.empty:
        st.warning(
            "Tidak terdapat data yang sesuai dengan filter."
        )
        return

    st.caption(
        f"Menampilkan {format_angka(len(data_filter))} "
        f"dari {format_angka(len(data))} listing."
    )

    # --------------------------------------------------------
    # KPI
    # --------------------------------------------------------

    total_listing = len(data_filter)
    total_merek = data_filter["brand"].nunique()
    median_harga = data_filter["price"].median()
    rata_harga = data_filter["price"].mean()

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)

    with kpi1:
        st.metric(
            "Total Listing",
            format_angka(total_listing)
        )

    with kpi2:
        st.metric(
            "Jumlah Merek",
            format_angka(total_merek)
        )

    with kpi3:
        st.metric(
            "Median Harga",
            format_juta(median_harga)
        )

    with kpi4:
        st.metric(
            "Rata-rata Harga",
            format_juta(rata_harga)
        )

    # Ringkasan visual utama: dibuat ringkas agar pembaca memperoleh pola pasar
    # sebelum membuka rincian tabel atau statistik lengkap.
    frekuensi_merek = (
        data_filter["brand"].value_counts().head(10).sort_values().reset_index()
    )
    frekuensi_merek.columns = ["Merek", "Jumlah Listing"]
    fig_merek = px.bar(
        frekuensi_merek,
        x="Jumlah Listing",
        y="Merek",
        orientation="h",
        text="Jumlah Listing",
        title="Top 10 Merek Berdasarkan Jumlah Listing",
        color_discrete_sequence=["#36533F"],
    )
    fig_merek.update_traces(textposition="outside")
    fig_merek.update_layout(
        height=390, showlegend=False, margin=dict(t=55, l=10, r=35, b=20),
        xaxis_title="Jumlah listing", yaxis_title=""
    )

    fig_hist = grafik_histogram(data_filter)
    fig_hist.update_layout(
        title="Distribusi Harga Penawaran", height=390,
        margin=dict(t=55, l=10, r=15, b=20)
    )

    kiri, kanan = st.columns(2, gap="medium")
    with kiri:
        st.plotly_chart(fig_merek, use_container_width=True)
    with kanan:
        st.plotly_chart(fig_hist, use_container_width=True)

    def donut(kolom, judul):
        ringkas = data_filter[kolom].value_counts().rename_axis("Kategori").reset_index(name="Jumlah")
        fig = px.pie(
            ringkas, names="Kategori", values="Jumlah", hole=.62, title=judul,
            color_discrete_sequence=["#36533F", "#C36B48", "#B99A64", "#8FA876", "#8099AE"],
        )
        fig.update_traces(textinfo="percent", textposition="inside")
        fig.update_layout(height=320, margin=dict(t=55, l=10, r=10, b=10), legend_title="")
        return fig, ringkas

    fig_trans, tabel_trans = donut("transmisi", "Komposisi Transmisi")
    fig_bahan, tabel_bahan = donut("bahan_bakar", "Komposisi Bahan Bakar")
    segmen = data_filter["segmen_harga"].value_counts()
    segmen_utama = segmen.idxmax() if not segmen.empty else "Tidak tersedia"
    merek_utama = frekuensi_merek.iloc[-1] if not frekuensi_merek.empty else None
    transmisi_utama = tabel_trans.iloc[0] if not tabel_trans.empty else None
    bahan_utama = tabel_bahan.iloc[0] if not tabel_bahan.empty else None

    kolom_trans, kolom_bahan, kolom_insight = st.columns([1, 1, 1.12], gap="medium")
    with kolom_trans:
        st.plotly_chart(fig_trans, use_container_width=True)
    with kolom_bahan:
        st.plotly_chart(fig_bahan, use_container_width=True)
    with kolom_insight:
        with st.container(border=True):
            st.markdown("#### Insight Pasar")
            if merek_utama is not None:
                st.markdown(f"• **{merek_utama['Merek']}** memiliki listing terbanyak: {format_angka(merek_utama['Jumlah Listing'])} mobil.")
            st.markdown(f"• Listing paling terkonsentrasi pada segmen **{segmen_utama}**.")
            if transmisi_utama is not None:
                st.markdown(f"• **{transmisi_utama['Kategori']}** mendominasi transmisi ({transmisi_utama['Jumlah'] / total_listing * 100:.0f}%).")
            if bahan_utama is not None:
                st.markdown(f"• Bahan bakar paling umum: **{bahan_utama['Kategori']}** ({bahan_utama['Jumlah'] / total_listing * 100:.0f}%).")
            st.caption("Insight berubah mengikuti filter yang dipilih di sidebar.")

    with st.expander("Lihat data dan statistik lengkap"):
        st.dataframe(data_filter, use_container_width=True, hide_index=True)
        st.download_button(
            "Unduh data hasil filter",
            data=data_filter.to_csv(index=False).encode("utf-8-sig"),
            file_name="data_gambaran_pasar.csv",
            mime="text/csv",
        )

    st.caption("Harga adalah harga penawaran. Analisis ini bersifat deskriptif dan tidak menunjukkan hubungan sebab-akibat.")
    return

    st.divider()

    # --------------------------------------------------------
    # KOMPOSISI MEREK
    # --------------------------------------------------------

    st.subheader("Komposisi Merek Kendaraan")

    fig_tree, tabel_merek = grafik_treemap(data_filter)

    col1, col2 = st.columns([1.6, 1])

    with col1:
        st.plotly_chart(
            fig_tree,
            use_container_width=True
        )

    with col2:
        st.markdown("**10 Merek dengan Listing Terbanyak**")

        st.dataframe(
            tabel_merek.head(10),
            hide_index=True,
            use_container_width=True
        )

        if not tabel_merek.empty:
            top = tabel_merek.iloc[0]

            st.info(
                f"Merek dengan listing terbanyak adalah "
                f"**{top['Merek']}**, sebanyak "
                f"**{format_angka(top['Jumlah Listing'])} listing**."
            )

    st.divider()

    # --------------------------------------------------------
    # DISTRIBUSI HARGA
    # --------------------------------------------------------

    st.subheader("Distribusi Harga Mobil Bekas")

    fig_hist = grafik_histogram(data_filter)

    st.plotly_chart(
        fig_hist,
        use_container_width=True
    )

    st.caption(
        "Histogram menunjukkan frekuensi kendaraan pada "
        "setiap kelompok harga. Konsentrasi batang yang lebih "
        "tinggi menunjukkan kelompok harga dengan jumlah "
        "listing lebih banyak."
    )

    st.divider()

    # --------------------------------------------------------
    # SEGMEN HARGA
    # --------------------------------------------------------

    st.subheader("Segmen Harga Kendaraan")

    fig_segmen, tabel_segmen = grafik_segmen(data_filter)

    st.plotly_chart(
        fig_segmen,
        use_container_width=True
    )

    st.dataframe(
        tabel_segmen.round(2),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Segmen harga dibagi menjadi lima kategori, mulai dari "
        "di bawah Rp100 juta hingga di atas Rp1 miliar. "
        "Pembagian ini digunakan untuk mempermudah eksplorasi "
        "kelompok harga kendaraan."
    )

    st.divider()

    # --------------------------------------------------------
    # KOMPOSISI TRANSMISI DAN BAHAN BAKAR
    # --------------------------------------------------------

    st.subheader("Komposisi Transmisi dan Bahan Bakar")

    col1, col2 = st.columns(2)

    with col1:
        fig_trans, tabel_trans = grafik_komposisi(
            data_filter,
            "transmisi",
            "Komposisi Transmisi"
        )

        if fig_trans is not None:
            st.plotly_chart(
                fig_trans,
                use_container_width=True
            )

            st.dataframe(
                tabel_trans.round(2),
                hide_index=True,
                use_container_width=True
            )

    with col2:
        fig_bahan, tabel_bahan = grafik_komposisi(
            data_filter,
            "bahan_bakar",
            "Komposisi Bahan Bakar"
        )

        if fig_bahan is not None:
            st.plotly_chart(
                fig_bahan,
                use_container_width=True
            )

            st.dataframe(
                tabel_bahan.round(2),
                hide_index=True,
                use_container_width=True
            )

    st.divider()

    # --------------------------------------------------------
    # STATISTIK DESKRIPTIF
    # --------------------------------------------------------

    st.subheader("Statistik Deskriptif")

    kolom_numerik = data_filter.select_dtypes(
        include="number"
    ).columns.tolist()

    kolom_statistik = [
        kolom for kolom in kolom_numerik
        if kolom not in ["harga_juta"]
    ]

    if kolom_statistik:

        statistik = data_filter[
            kolom_statistik
        ].describe().T

        statistik = statistik.rename(
            columns={
                "count": "Jumlah Data",
                "mean": "Rata-rata",
                "std": "Standar Deviasi",
                "min": "Minimum",
                "25%": "Kuartil 1",
                "50%": "Median",
                "75%": "Kuartil 3",
                "max": "Maksimum"
            }
        )

        st.dataframe(
            statistik.round(2),
            use_container_width=True
        )

    st.divider()

    # --------------------------------------------------------
    # TABEL EKSPLORASI DATA
    # --------------------------------------------------------

    st.subheader("Eksplorasi Data Kendaraan")

    with st.expander("Lihat tabel data kendaraan"):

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

    # --------------------------------------------------------
    # INTERPRETASI OTOMATIS
    # --------------------------------------------------------

    st.divider()

    st.subheader("Interpretasi Gambaran Pasar")

    st.markdown("**1. Komposisi Merek**")

    if not tabel_merek.empty:
        top = tabel_merek.iloc[0]

        proporsi = (
            top["Jumlah Listing"] / total_listing * 100
        )

        st.write(
            f"Merek {top['Merek']} memiliki jumlah listing "
            f"terbanyak, yaitu {format_angka(top['Jumlah Listing'])} "
            f"kendaraan atau {proporsi:.2f}% dari keseluruhan "
            f"listing yang ditampilkan."
        )

    st.markdown("**2. Distribusi Harga**")

    if rata_harga > median_harga:
        st.write(
            f"Rata-rata harga sebesar {format_rupiah(rata_harga)}, "
            f"lebih tinggi daripada median sebesar "
            f"{format_rupiah(median_harga)}. Perbedaan ini "
            "mengindikasikan bahwa beberapa kendaraan dengan "
            "harga relatif tinggi dapat memengaruhi nilai rata-rata."
        )
    elif rata_harga < median_harga:
        st.write(
            f"Rata-rata harga sebesar {format_rupiah(rata_harga)}, "
            f"lebih rendah daripada median sebesar "
            f"{format_rupiah(median_harga)}. Hal ini menunjukkan "
            "bahwa beberapa kendaraan dengan harga relatif rendah "
            "dapat memengaruhi nilai rata-rata."
        )
    else:
        st.write(
            "Rata-rata harga dan median memiliki nilai yang sama."
        )

    st.markdown("**3. Segmen Harga**")

    segmen_terbanyak = tabel_segmen.loc[
        tabel_segmen["Jumlah Listing"].idxmax()
    ]

    st.write(
        f"Segmen harga dengan jumlah listing terbanyak adalah "
        f"**{segmen_terbanyak['Segmen Harga']}**, dengan "
        f"{format_angka(segmen_terbanyak['Jumlah Listing'])} "
        f"kendaraan ({segmen_terbanyak['Persentase']:.2f}%)."
    )

    st.markdown("**4. Komposisi Transmisi**")

    if not tabel_trans.empty:
        trans_top = tabel_trans.iloc[0]

        st.write(
            f"Jenis transmisi yang paling banyak ditemukan adalah "
            f"**{trans_top['Kategori']}**, dengan proporsi "
            f"{trans_top['Persentase']:.2f}%."
        )

    st.markdown("**5. Komposisi Bahan Bakar**")

    if not tabel_bahan.empty:
        bahan_top = tabel_bahan.iloc[0]

        st.write(
            f"Jenis bahan bakar yang paling banyak ditemukan adalah "
            f"**{bahan_top['Kategori']}**, dengan proporsi "
            f"{bahan_top['Persentase']:.2f}%."
        )

    st.caption(
        "Catatan: Seluruh interpretasi mengikuti data dan filter "
        "yang sedang digunakan. Hasil ini merupakan eksplorasi "
        "deskriptif dan tidak menunjukkan hubungan sebab-akibat."
    )
