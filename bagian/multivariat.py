
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utilitas import WARNA, angka


# =========================================================
# 1. KONFIGURASI DAN HELPER
# =========================================================

LABEL_TRANSMISI = {
    "Automatic": "Otomatis",
    "Manual": "Manual",
    "Matic": "Otomatis",
}

LABEL_BAHAN_BAKAR = {
    "Petrol": "Bensin",
    "Diesel": "Diesel",
    "Hybrid": "Hibrida",
    "Electric": "Listrik",
}


def _siapkan_data(df):
    data = df.copy()

    # Harga
    if "price_juta" not in data.columns and "price" in data.columns:
        data["price_juta"] = (
            pd.to_numeric(data["price"], errors="coerce") / 1_000_000
        )

    # Kolom numerik
    kolom_numerik = [
        "price_juta",
        "year",
        "engine_cc_clean",
        "mileage_km",
        "kapasitas_kursi",
        "velg_depan_inci",
        "lebar_mm",
        "tangki_clean",
        "panjang_mm",
        "jarak_roda_mm",
        "tinggi_mm",
        "pintu",
    ]

    for kolom in kolom_numerik:
        if kolom in data.columns:
            data[kolom] = pd.to_numeric(
                data[kolom],
                errors="coerce"
            )

    # Transmisi: dukung dua kemungkinan nama kolom
    if "transmisi" in data.columns:
        kolom_transmisi = "transmisi"
    elif "tipe_transmisi" in data.columns:
        kolom_transmisi = "tipe_transmisi"
    else:
        kolom_transmisi = None

    if kolom_transmisi:
        data["Transmisi_ID"] = (
            data[kolom_transmisi]
            .replace(LABEL_TRANSMISI)
        )

    # Bahan bakar
    if "tipe_bahan_bakar" in data.columns:
        data["BBM_ID"] = (
            data["tipe_bahan_bakar"]
            .replace(LABEL_BAHAN_BAKAR)
        )

    # Pastikan kolom pendukung tersedia
    if "engine_cc_clean" not in data.columns:
        data["engine_cc_clean"] = np.nan

    if "BBM_ID" not in data.columns:
        data["BBM_ID"] = np.nan

    if "Transmisi_ID" not in data.columns:
        data["Transmisi_ID"] = np.nan

    # Kategori kelas kendaraan
    def kategori_segmen(row):
        bbm = row["BBM_ID"]
        cc = row["engine_cc_clean"]

        if bbm == "Listrik":
            return "Mobil Listrik"

        if pd.isna(cc) or cc <= 0:
            return "Kapasitas Mesin Tidak Diketahui"

        if cc < 1500:
            return "Mobil Harian / Kompak (< 1.500 cc)"

        elif cc <= 2000:
            return "Mobil Keluarga Menengah (1.500–2.000 cc)"

        return "SUV Besar / Mewah (> 2.000 cc)"

    data["Segmen_Mobil"] = data.apply(
        kategori_segmen,
        axis=1
    )

    # Bersihkan harga
    data = data.dropna(
        subset=["price_juta", "brand"]
    )

    data = data[
        (data["price_juta"] > 0)
        & np.isfinite(data["price_juta"])
    ].copy()

    return data


def _layout(fig, height=350):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=15, r=15, t=55, b=25),
        font=dict(
            family="Poppins, sans-serif",
            size=11
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )

    return fig


def _format_harga(nilai):
    if pd.isna(nilai):
        return "N/A"

    return f"Rp {angka(nilai, 1)} juta"


def _korelasi(data, x, y="price_juta"):
    pasangan = data[[x, y]].dropna()

    if len(pasangan) < 3:
        return np.nan, len(pasangan)

    if pasangan[x].nunique() < 2 or pasangan[y].nunique() < 2:
        return np.nan, len(pasangan)

    nilai = pasangan.corr(
        method="spearman"
    ).iloc[0, 1]

    return nilai, len(pasangan)


def _kekuatan(nilai):
    if pd.isna(nilai):
        return "belum dapat ditentukan"

    nilai = abs(nilai)

    if nilai < 0.20:
        return "sangat lemah"
    elif nilai < 0.40:
        return "lemah"
    elif nilai < 0.60:
        return "sedang"
    elif nilai < 0.80:
        return "kuat"

    return "sangat kuat"


def _pesan_kosong(pesan):
    st.info(pesan)


# =========================================================
# 2. GABUNGAN ANALISIS MULTIFAKTOR
# =========================================================

def gabungan(df):

    st.subheader("Analisis Perbandingan Multi-Faktor")

    st.write(
        "Bandingkan harga penawaran kendaraan berdasarkan "
        "merek, kelas mesin, transmisi, tahun produksi, "
        "dan jenis bahan bakar."
    )

    data = _siapkan_data(df)

    if data.empty:
        _pesan_kosong("Tidak tersedia data yang dapat dianalisis.")
        return

    if "year" not in data.columns:
        _pesan_kosong("Kolom tahun produksi belum tersedia.")
        return

    data["year"] = pd.to_numeric(
        data["year"],
        errors="coerce"
    )

    data = data.dropna(
        subset=["year"]
    )

    if data.empty:
        _pesan_kosong("Data tahun produksi tidak tersedia.")
        return

    tahun_min = int(data["year"].min())
    tahun_max = int(data["year"].max())

    semua_merek = sorted(
        data["brand"].dropna().unique().tolist()
    )

    opsi_trans = sorted(
        data["Transmisi_ID"].dropna().unique().tolist()
    )

    opsi_segmen = sorted(
        data["Segmen_Mobil"].dropna().unique().tolist()
    )

    opsi_bbm = sorted(
        data["BBM_ID"].dropna().unique().tolist()
    )

    # =====================================================
    # BAGIAN 1: METERAN HARGA
    # =====================================================

    st.markdown("### 1. Meteran Harga Penawaran")

    st.caption(
        "Bandingkan harga yang ditawarkan dengan distribusi "
        "harga kendaraan sejenis di dalam dataset."
    )

    with st.container(border=True):

        c1, c2, c3 = st.columns(3)

        default_merek = [
            m for m in ["Toyota", "Honda", "Nissan"]
            if m in semua_merek
        ] or semua_merek[:3]

        with c1:
            cek_merek = st.multiselect(
                "Merek kendaraan",
                options=semua_merek,
                default=default_merek,
                key="cek_merek_multi",
            )

        with c2:
            cek_trans = st.multiselect(
                "Transmisi",
                options=opsi_trans,
                default=opsi_trans,
                key="cek_trans_multi",
            )

        with c3:
            default_segmen = [
                "Mobil Keluarga Menengah (1.500–2.000 cc)"
            ]

            default_segmen = [
                s for s in default_segmen if s in opsi_segmen
            ] or opsi_segmen[:1]

            cek_segmen = st.multiselect(
                "Kelas kendaraan",
                options=opsi_segmen,
                default=default_segmen,
                key="cek_segmen_multi",
            )

        c4, c5, c6 = st.columns(3)

        with c4:
            cek_bbm = st.multiselect(
                "Bahan bakar",
                options=opsi_bbm,
                default=opsi_bbm,
                key="cek_bbm_multi",
            )

        with c5:
            tahun_awal = max(tahun_min, 2016)

            cek_tahun = st.slider(
                "Rentang tahun produksi",
                min_value=tahun_min,
                max_value=tahun_max,
                value=(tahun_awal, tahun_max),
                key="cek_tahun_multi",
            )

        with c6:
            harga_tawar = st.number_input(
                "Harga penawaran (juta Rp)",
                min_value=1,
                max_value=15000,
                value=150,
                step=5,
                key="cek_harga_tawar",
            )

        if (
            not cek_merek
            or not cek_trans
            or not cek_segmen
            or not cek_bbm
        ):
            st.warning(
                "Pilih minimal satu opsi pada setiap kategori "
                "untuk menjalankan perbandingan."
            )

        else:
            pembanding = data[
                data["brand"].isin(cek_merek)
                & data["Transmisi_ID"].isin(cek_trans)
                & data["Segmen_Mobil"].isin(cek_segmen)
                & data["BBM_ID"].isin(cek_bbm)
                & data["year"].between(
                    cek_tahun[0],
                    cek_tahun[1]
                )
            ].copy()

            if pembanding.empty:
                st.warning(
                    "Belum ditemukan kendaraan dengan kombinasi "
                    "spesifikasi tersebut. Coba perluas pilihan "
                    "merek atau rentang tahun."
                )

            else:
                harga = pembanding["price_juta"]

                p_min = float(harga.min())
                p25 = float(harga.quantile(0.25))
                p50 = float(harga.median())
                p75 = float(harga.quantile(0.75))
                p_max = float(harga.max())

                label_merek = ", ".join(cek_merek[:3])

                if len(cek_merek) > 3:
                    label_merek += f" (+{len(cek_merek) - 3} merek)"

                st.markdown("#### Ringkasan Harga Pembanding")

                k1, k2, k3, k4 = st.columns(4)

                with k1:
                    st.metric(
                        "Harga minimum",
                        _format_harga(p_min)
                    )

                with k2:
                    st.metric(
                        "Kuartil bawah",
                        _format_harga(p25)
                    )

                with k3:
                    st.metric(
                        "Median harga",
                        _format_harga(p50)
                    )

                with k4:
                    st.metric(
                        "Kuartil atas",
                        _format_harga(p75)
                    )

                col_gauge, col_hasil = st.columns(
                    [1.1, 1.2]
                )

                with col_gauge:

                    batas_gauge = max(
                        p_max * 1.15,
                        harga_tawar * 1.15,
                        100
                    )

                    fig_gauge = go.Figure(
                        go.Indicator(
                            mode="gauge+number",
                            value=harga_tawar,
                            number={
                                "prefix": "Rp ",
                                "suffix": " jt",
                                "font": {"size": 25},
                            },
                            title={
                                "text": "Harga Penawaran",
                                "font": {"size": 14},
                            },
                            gauge={
                                "axis": {
                                    "range": [0, batas_gauge]
                                },
                                "bar": {
                                    "color": WARNA[0]
                                },
                                "steps": [
                                    {
                                        "range": [0, p25],
                                        "color": "#D4F2D9",
                                    },
                                    {
                                        "range": [p25, p75],
                                        "color": "#EDEEF5",
                                    },
                                    {
                                        "range": [p75, batas_gauge],
                                        "color": "#F8DDEB",
                                    },
                                ],
                                "threshold": {
                                    "line": {
                                        "color": WARNA[3],
                                        "width": 3,
                                    },
                                    "thickness": 0.8,
                                    "value": p50,
                                },
                            },
                        )
                    )

                    _layout(fig_gauge, 260)

                    st.plotly_chart(
                        fig_gauge,
                        use_container_width=True,
                    )

                with col_hasil:

                    st.markdown("#### Posisi Harga Penawaran")

                    selisih = harga_tawar - p50

                    if harga_tawar < p_min:
                        st.warning(
                            "**Di bawah harga terendah dalam sampel.**"
                        )

                        penjelasan = (
                            f"Harga penawaran {_format_harga(harga_tawar)} "
                            f"berada di bawah harga minimum pembanding "
                            f"({_format_harga(p_min)}). Periksa kembali "
                            "kondisi kendaraan, kelengkapan dokumen, "
                            "dan detail penawarannya."
                        )

                    elif harga_tawar <= p25:
                        st.success(
                            "**Berada pada kelompok harga relatif rendah.**"
                        )

                        penjelasan = (
                            f"Harga penawaran berada di bawah atau "
                            f"setara kuartil bawah. Selisih terhadap "
                            f"median pembanding adalah "
                            f"{_format_harga(abs(selisih))}."
                        )

                    elif harga_tawar <= p75:
                        st.info(
                            "**Berada dalam rentang tengah pasar.**"
                        )

                        penjelasan = (
                            f"Harga penawaran berada di antara "
                            f"kuartil bawah dan kuartil atas "
                            f"({_format_harga(p25)}–{_format_harga(p75)})."
                        )

                    else:
                        st.warning(
                            "**Berada di atas kuartil atas.**"
                        )

                        penjelasan = (
                            f"Harga penawaran lebih tinggi daripada "
                            f"75% observasi pembanding. Selisih terhadap "
                            f"median adalah {_format_harga(selisih)}."
                        )

                    st.write(penjelasan)

                    st.caption(
                        f"Pembanding: {len(pembanding):,} listing "
                        f"untuk {label_merek}. "
                        "Posisi harga bukan penilaian kondisi kendaraan "
                        "atau jaminan kewajaran harga transaksi."
                    )

    st.divider()

    # =====================================================
    # BAGIAN 2: PERBANDINGAN KELAS DAN PENJUAL
    # =====================================================

    st.markdown("### 2. Perbandingan Kelas Kendaraan dan Penjual")

    st.caption(
        "Lihat perbedaan median harga antar kelas kendaraan "
        "serta kategori penjual berdasarkan listing yang tersedia."
    )

    col_tangga, col_penjual = st.columns(
        [1.15, 1]
    )

    with col_tangga:

        data_tangga = data[
            data["Segmen_Mobil"].isin([
                "Mobil Harian / Kompak (< 1.500 cc)",
                "Mobil Keluarga Menengah (1.500–2.000 cc)",
                "SUV Besar / Mewah (> 2.000 cc)",
            ])
        ].copy()

        if not data_tangga.empty:

            data_tangga["Kombinasi_Kelas"] = (
                data_tangga["Segmen_Mobil"]
                + " • "
                + data_tangga["Transmisi_ID"].fillna("Tidak diketahui")
            )

            ringkas_tangga = (
                data_tangga.groupby(
                    "Kombinasi_Kelas",
                    as_index=False
                )["price_juta"]
                .median()
                .sort_values("price_juta")
            )

            fig_tangga = px.bar(
                ringkas_tangga,
                x="price_juta",
                y="Kombinasi_Kelas",
                orientation="h",
                text="price_juta",
                title="Median Harga Berdasarkan Kelas",
                labels={
                    "price_juta": "Median harga (juta Rp)",
                    "Kombinasi_Kelas": "Kelas kendaraan",
                },
                color_discrete_sequence=[WARNA[0]],
            )

            fig_tangga.update_traces(
                texttemplate="Rp %{x:.0f} jt",
                textposition="outside",
                cliponaxis=False,
            )

            _layout(
                fig_tangga,
                max(320, len(ringkas_tangga) * 42 + 100)
            )

            st.plotly_chart(
                fig_tangga,
                use_container_width=True,
            )

        else:
            _pesan_kosong(
                "Data kelas kendaraan belum tersedia."
            )

    with col_penjual:

        kolom_penjual = next(
            (
                kolom for kolom in [
                    "seller_type",
                    "tipe_penjual",
                    "penjual",
                ]
                if kolom in data.columns
            ),
            None,
        )

        if kolom_penjual:

            data_penjual = data.dropna(
                subset=[kolom_penjual]
            ).copy()

            data_penjual["Penjual_ID"] = (
                data_penjual[kolom_penjual]
                .replace({
                    "Dealer": "Dealer",
                    "Private": "Pemilik langsung",
                })
            )

            ringkas_penjual = (
                data_penjual.groupby(
                    ["Segmen_Mobil", "Penjual_ID"],
                    as_index=False
                )["price_juta"]
                .median()
            )

            if not ringkas_penjual.empty:

                fig_penjual = px.bar(
                    ringkas_penjual,
                    x="Segmen_Mobil",
                    y="price_juta",
                    color="Penjual_ID",
                    barmode="group",
                    text="price_juta",
                    title="Median Harga Berdasarkan Jenis Penjual",
                    labels={
                        "Segmen_Mobil": "Kelas kendaraan",
                        "price_juta": "Median harga (juta Rp)",
                        "Penjual_ID": "Jenis penjual",
                    },
                    color_discrete_sequence=WARNA,
                )

                fig_penjual.update_traces(
                    texttemplate="Rp %{y:.0f} jt",
                    textposition="outside",
                    cliponaxis=False,
                )

                _layout(fig_penjual, 390)

                fig_penjual.update_layout(
                    xaxis_tickangle=-15
                )

                st.plotly_chart(
                    fig_penjual,
                    use_container_width=True,
                )

                st.caption(
                    "Perbedaan median harga bersifat deskriptif. "
                    "Komposisi tahun, kondisi, dan spesifikasi "
                    "kendaraan dapat berbeda antar jenis penjual."
                )

            else:
                _pesan_kosong(
                    "Tidak tersedia data jenis penjual."
                )

        else:

            data_bbm = (
                data.dropna(
                    subset=["BBM_ID", "Transmisi_ID"]
                )
                .groupby(
                    ["BBM_ID", "Transmisi_ID"],
                    as_index=False
                )["price_juta"]
                .median()
            )

            if not data_bbm.empty:

                fig_bbm = px.bar(
                    data_bbm,
                    x="BBM_ID",
                    y="price_juta",
                    color="Transmisi_ID",
                    barmode="group",
                    text="price_juta",
                    title="Median Harga Berdasarkan Bahan Bakar",
                    labels={
                        "BBM_ID": "Bahan bakar",
                        "price_juta": "Median harga (juta Rp)",
                        "Transmisi_ID": "Transmisi",
                    },
                    color_discrete_sequence=WARNA,
                )

                fig_bbm.update_traces(
                    texttemplate="Rp %{y:.0f} jt",
                    textposition="outside",
                    cliponaxis=False,
                )

                _layout(fig_bbm, 390)

                st.plotly_chart(
                    fig_bbm,
                    use_container_width=True,
                )

            else:
                _pesan_kosong(
                    "Data bahan bakar dan transmisi belum tersedia."
                )

    st.divider()

    # =====================================================
    # BAGIAN 3: ADU MEREK
    # =====================================================

    st.markdown("### 3. Adu Harga Antar Merek")

    st.caption(
        "Bandingkan merek pada rentang tahun, kelas mesin, "
        "transmisi, dan bahan bakar yang sama."
    )

    with st.container(border=True):

        populer = [
            m for m in [
                "Toyota",
                "Honda",
                "Mitsubishi",
                "Suzuki",
                "Nissan",
                "Daihatsu",
            ]
            if m in semua_merek
        ] or semua_merek[:6]

        f1, f2, f3 = st.columns(3)

        with f1:
            adu_merek = st.multiselect(
                "Pilih merek",
                options=semua_merek,
                default=populer,
                key="adu_merek_pilih",
            )

        with f2:
            default_trans = (
                ["Otomatis"]
                if "Otomatis" in opsi_trans
                else opsi_trans
            )

            adu_trans = st.multiselect(
                "Transmisi",
                options=opsi_trans,
                default=default_trans,
                key="adu_merek_trans",
            )

        with f3:
            default_segmen_adu = [
                "Mobil Keluarga Menengah (1.500–2.000 cc)"
            ]

            default_segmen_adu = [
                s for s in default_segmen_adu
                if s in opsi_segmen
            ] or opsi_segmen[:1]

            adu_segmen = st.multiselect(
                "Kelas kendaraan",
                options=opsi_segmen,
                default=default_segmen_adu,
                key="adu_merek_segmen",
            )

        f4, f5 = st.columns(2)

        with f4:
            adu_bbm = st.multiselect(
                "Bahan bakar",
                options=opsi_bbm,
                default=opsi_bbm,
                key="adu_merek_bbm",
            )

        with f5:
            adu_tahun = st.slider(
                "Rentang tahun produksi",
                min_value=tahun_min,
                max_value=tahun_max,
                value=(max(tahun_min, 2017), tahun_max),
                key="adu_merek_tahun",
            )

        if (
            not adu_merek
            or not adu_trans
            or not adu_segmen
            or not adu_bbm
        ):
            st.warning(
                "Pilih minimal satu opsi pada setiap kategori."
            )

        else:

            data_setara = data[
                data["brand"].isin(adu_merek)
                & data["Transmisi_ID"].isin(adu_trans)
                & data["Segmen_Mobil"].isin(adu_segmen)
                & data["BBM_ID"].isin(adu_bbm)
                & data["year"].between(
                    adu_tahun[0],
                    adu_tahun[1]
                )
            ].copy()

            ringkas_merek = (
                data_setara.groupby(
                    "brand",
                    as_index=False
                )
                .agg(
                    Harga_Pasaran=("price_juta", "median"),
                    Jumlah_Unit=("price_juta", "count"),
                    Tahun_Umum=("year", "median"),
                    KM_Umum=("mileage_km", "median"),
                )
                .sort_values(
                    "Harga_Pasaran",
                    ascending=True
                )
            )

            if len(ringkas_merek) < 2:

                st.warning(
                    "Data yang sesuai belum mencukupi untuk "
                    "membandingkan minimal dua merek. "
                    "Coba perluas pilihan atau rentang tahun."
                )

            else:

                col_bar, col_rapor = st.columns(
                    [1.2, 1]
                )

                with col_bar:

                    fig_merek = px.bar(
                        ringkas_merek,
                        x="Harga_Pasaran",
                        y="brand",
                        orientation="h",
                        text="Harga_Pasaran",
                        color="Harga_Pasaran",
                        color_continuous_scale=[
                            WARNA[1],
                            "#EDEEF5",
                            WARNA[0],
                        ],
                        title="Median Harga Antar Merek",
                        labels={
                            "Harga_Pasaran": "Median harga (juta Rp)",
                            "brand": "Merek",
                        },
                    )

                    fig_merek.update_traces(
                        texttemplate="Rp %{x:.0f} jt",
                        textposition="outside",
                        cliponaxis=False,
                    )

                    _layout(
                        fig_merek,
                        max(320, len(ringkas_merek) * 42 + 100)
                    )

                    fig_merek.update_layout(
                        coloraxis_showscale=False
                    )

                    st.plotly_chart(
                        fig_merek,
                        use_container_width=True,
                    )

                with col_rapor:

                    st.markdown("#### Rapor Perbandingan")

                    rapor = ringkas_merek.copy()

                    rapor["Median Harga"] = (
                        rapor["Harga_Pasaran"]
                        .apply(_format_harga)
                    )

                    rapor["Tahun Median"] = (
                        rapor["Tahun_Umum"]
                        .round()
                        .astype("Int64")
                    )

                    rapor["Median Jarak"] = (
                        rapor["KM_Umum"]
                        .apply(
                            lambda x: (
                                f"{angka(x / 1000, 0)} rb km"
                                if pd.notna(x)
                                else "N/A"
                            )
                        )
                    )

                    rapor["Jumlah Listing"] = (
                        rapor["Jumlah_Unit"]
                        .astype(int)
                    )

                    st.dataframe(
                        rapor[
                            [
                                "brand",
                                "Median Harga",
                                "Tahun Median",
                                "Median Jarak",
                                "Jumlah Listing",
                            ]
                        ].rename(
                            columns={"brand": "Merek"}
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

                termurah = ringkas_merek.iloc[0]
                termahal = ringkas_merek.iloc[-1]

                selisih = (
                    termahal["Harga_Pasaran"]
                    - termurah["Harga_Pasaran"]
                )

                st.info(
                    f"Pada kombinasi spesifikasi dan rentang tahun "
                    f"yang dipilih, median harga {termurah['brand']} "
                    f"adalah {_format_harga(termurah['Harga_Pasaran'])}, "
                    f"sedangkan {termahal['brand']} "
                    f"{_format_harga(termahal['Harga_Pasaran'])}. "
                    f"Selisih median keduanya sebesar "
                    f"{_format_harga(selisih)}."
                )

                st.caption(
                    "Perbandingan ini berdasarkan listing yang tersedia. "
                    "Jumlah observasi dan kondisi unit dapat memengaruhi "
                    "hasil perbandingan."
                )


# =========================================================
# 3. ANALISIS KORELASI MULTIFAKTOR
# =========================================================

def korelasi(df):

    st.subheader("Hubungan Spesifikasi Kendaraan dengan Harga")

    st.write(
        "Analisis ini menunjukkan arah dan kekuatan hubungan "
        "antara karakteristik kendaraan dengan harga penawaran "
        "menggunakan korelasi Spearman."
    )

    data = _siapkan_data(df)

    if data.empty:
        _pesan_kosong("Tidak tersedia data untuk analisis korelasi.")
        return

    # -----------------------------------------------------
    # FILTER ANOMALI
    # -----------------------------------------------------

    if "flag_dimensi" in data.columns:

        kecualikan_anomali = st.checkbox(
            "Kecualikan data ukuran bodi yang ditandai tidak wajar",
            value=True,
            key="corr_kecualikan_anomali",
        )

        if kecualikan_anomali:
            data["flag_dimensi"] = (
                data["flag_dimensi"]
                .fillna(False)
                .astype(bool)
            )

            data = data[
                ~data["flag_dimensi"]
            ].copy()

    # -----------------------------------------------------
    # DAFTAR FAKTOR
    # -----------------------------------------------------

    peta_faktor = {
        "engine_cc_clean": "Kapasitas mesin (CC)",
        "lebar_mm": "Lebar bodi",
        "velg_depan_inci": "Ukuran velg depan",
        "tangki_clean": "Kapasitas tangki",
        "panjang_mm": "Panjang bodi",
        "jarak_roda_mm": "Jarak sumbu roda",
        "year": "Tahun produksi",
        "tinggi_mm": "Tinggi bodi",
        "kapasitas_kursi": "Kapasitas kursi",
        "mileage_km": "Jarak tempuh",
        "pintu": "Jumlah pintu",
    }

    kolom_tersedia = [
        kolom
        for kolom in peta_faktor
        if kolom in data.columns
    ]

    if not kolom_tersedia:
        _pesan_kosong(
            "Tidak ditemukan variabel spesifikasi kendaraan "
            "yang dapat dianalisis."
        )
        return

    # Pastikan seluruh faktor numerik
    for kolom in kolom_tersedia:
        data[kolom] = pd.to_numeric(
            data[kolom],
            errors="coerce"
        )

    # -----------------------------------------------------
    # HITUNG KORELASI
    # -----------------------------------------------------

    hasil = []

    for kolom in kolom_tersedia:

        nilai, jumlah = _korelasi(
            data,
            kolom,
            "price_juta"
        )

        if pd.notna(nilai):

            hasil.append({
                "Faktor": peta_faktor[kolom],
                "Kolom": kolom,
                "Korelasi": nilai,
                "Jumlah Data": jumlah,
            })

    df_faktor = pd.DataFrame(hasil)

    if df_faktor.empty:
        _pesan_kosong(
            "Jumlah data valid belum mencukupi untuk "
            "menghitung korelasi."
        )
        return

    df_faktor = df_faktor.sort_values(
        "Korelasi",
        ascending=True
    )

    df_faktor["Arah"] = np.where(
        df_faktor["Korelasi"] >= 0,
        "Positif",
        "Negatif",
    )

    # -----------------------------------------------------
    # VISUALISASI
    # -----------------------------------------------------

    st.markdown("#### Peringkat Korelasi Faktor")

    fig_faktor = px.bar(
        df_faktor,
        x="Korelasi",
        y="Faktor",
        color="Arah",
        orientation="h",
        text="Korelasi",
        color_discrete_map={
            "Positif": WARNA[0],
            "Negatif": WARNA[3],
        },
        labels={
            "Korelasi": "Koefisien Spearman",
            "Faktor": "Karakteristik kendaraan",
            "Arah": "Arah hubungan",
        },
        title="Korelasi Spearman dengan Harga",
    )

    fig_faktor.update_traces(
        texttemplate="%{x:.2f}",
        textposition="outside",
        cliponaxis=False,
    )

    fig_faktor.add_vline(
        x=0,
        line_dash="dash",
        line_color="#777777",
    )

    _layout(
        fig_faktor,
        max(350, len(df_faktor) * 38 + 100)
    )

    fig_faktor.update_layout(
        xaxis_range=[
            min(-1, df_faktor["Korelasi"].min() - 0.15),
            max(1, df_faktor["Korelasi"].max() + 0.15),
        ],
        legend_title_text="Arah hubungan",
    )

    st.plotly_chart(
        fig_faktor,
        use_container_width=True,
    )

    # -----------------------------------------------------
    # INTERPRETASI DINAMIS
    # -----------------------------------------------------

    terkuat = df_faktor.loc[
        df_faktor["Korelasi"].abs().idxmax()
    ]

    terlemah = df_faktor.loc[
        df_faktor["Korelasi"].abs().idxmin()
    ]

    st.markdown("#### Insight Analisis")

    c1, c2 = st.columns(2)

    with c1:
        st.metric(
            "Hubungan paling kuat",
            terkuat["Faktor"],
            f"{terkuat['Korelasi']:.3f}",
        )

    with c2:
        st.metric(
            "Hubungan paling lemah",
            terlemah["Faktor"],
            f"{terlemah['Korelasi']:.3f}",
        )

    arah_kuat = (
        "positif"
        if terkuat["Korelasi"] > 0
        else "negatif"
        if terkuat["Korelasi"] < 0
        else "tidak menunjukkan arah"
    )

    st.info(
        f"Faktor dengan hubungan paling kuat terhadap harga "
        f"adalah **{terkuat['Faktor']}**, dengan koefisien "
        f"Spearman **{terkuat['Korelasi']:.3f}**. "
        f"Hubungannya bersifat {arah_kuat} dengan kekuatan "
        f"{_kekuatan(terkuat['Korelasi'])}."
    )

    st.caption(
        "Korelasi positif berarti kedua variabel cenderung "
        "bergerak searah, sedangkan korelasi negatif berarti "
        "keduanya cenderung bergerak berlawanan arah. "
        "Korelasi tidak membuktikan hubungan sebab-akibat."
    )

    with st.expander("Lihat tabel hasil korelasi"):

        tabel = df_faktor[
            [
                "Faktor",
                "Korelasi",
                "Arah",
                "Jumlah Data",
            ]
        ].copy()

        tabel["Korelasi"] = (
            tabel["Korelasi"].round(3)
        )

        st.dataframe(
            tabel,
            use_container_width=True,
            hide_index=True,
        )
