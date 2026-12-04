import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from utilitas import WARNA, angka, rupiah_juta


# Anggota 3 - Analisis Perbandingan Multi-Faktor (Versi Lengkap & Ramah Masyarakat Umum)
def gabungan(df):
    st.subheader("Panduan Cek Harga & Perbandingan Kelas Mobil Bekas")
    st.write(
        "Uji kewajaran harga penawaran penjual lewat **Meteran Harga**, lihat biaya naik kelas mobil, "
        "dan adu langsung nilai guna antar merek pada spesifikasi yang setara."
    )

    df_clean = df.copy()
    df_clean["Transmisi_ID"] = df_clean["transmisi"].replace({"Automatic": "Matic", "Manual": "Manual"})
    df_clean["BBM_ID"] = df_clean["tipe_bahan_bakar"].replace({
        "Petrol": "Bensin",
        "Diesel": "Diesel",
        "Hybrid": "Hibrida",
        "Electric": "Listrik"
    })

    def kategori_segmen(row):
        if row["tipe_bahan_bakar"] == "Electric" or pd.isna(row["engine_cc_clean"]):
            return "Mobil Listrik"
        cc = row["engine_cc_clean"]
        if cc < 1500:
            return "Mobil Harian / Kompak (< 1.500 cc)"
        elif cc <= 2000:
            return "Mobil Keluarga Menengah (1.500–2.000 cc)"
        else:
            return "SUV Besar / Mewah (> 2.000 cc)"

    df_clean["Segmen_Mobil"] = df_clean.apply(kategori_segmen, axis=1)
    semua_merek = sorted(df_clean["brand"].dropna().unique())
    opsi_trans = sorted(df_clean["Transmisi_ID"].dropna().unique())
    opsi_segmen = sorted(df_clean["Segmen_Mobil"].dropna().unique())
    opsi_bbm = sorted(df_clean["BBM_ID"].dropna().unique())
    tahun_min, tahun_max = int(df_clean["year"].min()), int(df_clean["year"].max())

    # =========================================================================
    # BAGIAN 1: METERAN CEK HARGA WAJAR (VONIS BLAK-BLAKAN)
    # =========================================================================
    st.markdown("### 1. Cek Harga Penawaran: Murah, Wajar, atau Kemahalan?")
    st.caption("Pilih spesifikasi mobil yang sedang Anda incar (bisa pilih lebih dari satu merek atau tipe sekaligus) dan masukkan harga dari penjual.")

    with st.container(border=True):
        c1, c2, c3 = st.columns([1.3, 1, 1.3])
        default_merek = [m for m in ["Toyota", "Honda", "Nissan"] if m in semua_merek] or semua_merek[:3]

        with c1:
            cek_merek = st.multiselect(
                "Pilih Merek Mobil (Bisa > 1):",
                options=semua_merek,
                default=default_merek,
                key="cek_merek_multi"
            )
        with c2:
            cek_trans = st.multiselect(
                "Transmisi (Bisa > 1):",
                options=opsi_trans,
                default=opsi_trans,
                key="cek_trans_multi"
            )
        with c3:
            default_segmen = ["Mobil Keluarga Menengah (1.500–2.000 cc)"] if "Mobil Keluarga Menengah (1.500–2.000 cc)" in opsi_segmen else opsi_segmen[:1]
            cek_segmen = st.multiselect(
                "Ukuran / Kelas Mesin (Bisa > 1):",
                options=opsi_segmen,
                default=default_segmen,
                key="cek_segmen_multi"
            )

        c4, c5, c6 = st.columns([1.1, 1.3, 1])
        with c4:
            cek_bbm = st.multiselect(
                "Bahan Bakar (Bisa > 1):",
                options=opsi_bbm,
                default=opsi_bbm,
                key="cek_bbm_multi"
            )
        with c5:
            cek_tahun = st.slider(
                "Tahun Keluaran Mobil:",
                min_value=tahun_min,
                max_value=tahun_max,
                value=(max(tahun_min, 2016), tahun_max),
                key="cek_tahun_multi"
            )
        with c6:
            harga_tawar = st.number_input(
                "Harga Penawaran (Juta Rp):",
                min_value=10,
                max_value=15000,
                value=150,
                step=5,
                key="cek_harga_tawar"
            )

        if not cek_merek or not cek_trans or not cek_segmen or not cek_bbm:
            st.warning("Silakan pilih minimal satu pilihan pada setiap kotak di atas agar meteran bisa menghitung.")
        else:
            pembanding = df_clean[
                (df_clean["brand"].isin(cek_merek)) &
                (df_clean["Transmisi_ID"].isin(cek_trans)) &
                (df_clean["Segmen_Mobil"].isin(cek_segmen)) &
                (df_clean["BBM_ID"].isin(cek_bbm)) &
                (df_clean["year"].between(cek_tahun[0], cek_tahun[1]))
            ]

            if pembanding.empty:
                st.error(
                    f"**MOBIL DENGAN SPESIFIKASI INI TIDAK DITEMUKAN DI PASARAN!**\n\n"
                    f"Tidak ada data mobil untuk kombinasi pilihan tersebut pada tahun **{cek_tahun[0]}–{cek_tahun[1]}**. "
                    f"Coba perluas rentang tahun atau tambah pilihan merek dan ukuran mesin."
                )
            else:
                p_min = float(pembanding["price_juta"].min())
                p25 = float(pembanding["price_juta"].quantile(0.25))
                p50 = float(pembanding["price_juta"].median())
                p75 = float(pembanding["price_juta"].quantile(0.75))
                p_max = float(pembanding["price_juta"].max())
                p_max_gauge = max(p75 * 1.4, float(harga_tawar) * 1.15, 100.0)

                label_merek = ", ".join(cek_merek[:3]) + (f" (+{len(cek_merek)-3} merek lain)" if len(cek_merek) > 3 else "")

                col_gauge, col_hasil = st.columns([1.15, 1.25])
                with col_gauge:
                    fig_gauge = go.Figure(go.Indicator(
                        mode="gauge+number+delta",
                        value=harga_tawar,
                        number={"prefix": "Rp ", "suffix": " jt", "font": {"size": 28}},
                        delta={
                            "reference": p50,
                            "increasing": {"color": "#C0392B"},
                            "decreasing": {"color": "#1E8449"},
                            "valueformat": ".0f",
                            "suffix": " jt dari Pasaran"
                        },
                        title={"text": f"Meteran Harga Pasaran ({label_merek})", "font": {"size": 14}},
                        gauge={
                            "axis": {"range": [0, p_max_gauge]},
                            "bar": {"color": "#2C3E50"},
                            "steps": [
                                {"range": [0, p_min], "color": "#D7BDE2"},
                                {"range": [p_min, p25], "color": "#ABEBC6"},
                                {"range": [p25, p75], "color": "#F9E79F"},
                                {"range": [p75, p_max_gauge], "color": "#F5B7B1"}
                            ],
                            "threshold": {
                                "line": {"color": "#117A65", "width": 4},
                                "thickness": 0.75,
                                "value": p50
                            }
                        }
                    ))
                    fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=45, b=10))
                    st.plotly_chart(fig_gauge, use_container_width=True)

                with col_hasil:
                    st.markdown("#### Kesimpulan Harga Penawaran:")
                    selisih = harga_tawar - p50
                    if harga_tawar < p_min:
                        st.error(
                            f"**TERLALU MURAH — HATI-HATI, TIDAK ADA HARGA SEGINI DI PASARAN!**\n\n"
                            f"Untuk mobil dengan kriteria ini, **harga paling murah di pasaran saja mulai Rp {p_min:,.0f} juta** "
                            f"(harga umum di pasaran sekitar **Rp {p50:,.0f} juta**). "
                            f"Jika ada yang menawarkan **Rp {harga_tawar:,.0f} juta**, sebaiknya waspada—bisa jadi itu hanya **uang muka (DP) kredit**, iklan pancingan, atau mobil bekas tabrakan/banjir berat."
                        )
                    elif harga_tawar <= p25:
                        st.success(
                            f"**ZONA HIJAU — HARGA MURAH & MENARIK!**\n\n"
                            f"Harga **Rp {harga_tawar:,.0f} juta** memang ada di pasaran (unit termurah mulai **Rp {p_min:,.0f} juta**) "
                            f"dan lebih hemat sekitar **Rp {abs(selisih):,.0f} juta** dibanding harga pasaran pada umumnya (**Rp {p50:,.0f} juta**). "
                            f"Jika kondisi mesin dan surat-suratnya aman, unit ini layak segera diambil."
                        )
                    elif harga_tawar <= p75:
                        st.info(
                            f"**ZONA KUNING — HARGA WAJAR SESUAI PASARAN**\n\n"
                            f"Harga **Rp {harga_tawar:,.0f} juta** masih masuk kisaran harga normal di pasaran "
                            f"(**Rp {p25:,.0f} – Rp {p75:,.0f} juta**, dengan patokan harga umum **Rp {p50:,.0f} juta**). "
                            f"Anda tetap bisa mencoba menawar turun sekitar Rp 5–15 juta saat cek unit."
                        )
                    else:
                        st.warning(
                            f"**ZONA MERAH — KEMAHALAN DI ATAS HARGA PASARAN!**\n\n"
                            f"Harga **Rp {harga_tawar:,.0f} juta** lebih mahal sekitar **Rp {selisih:,.0f} juta** dibanding harga pasaran pada umumnya (**Rp {p50:,.0f} juta**). "
                            f"Harga setinggi ini hanya pantas jika mobilnya keluaran sangat baru, jarang dipakai (kilometer rendah), atau tipe paling mewah."
                        )
                    st.caption(
                        f"Panduan Warna: Ungu (< Rp {p_min:,.0f} jt: Tidak Wajar) • "
                        f"Hijau (Rp {p_min:,.0f}–{p25:,.0f} jt: Murah) • "
                        f"Kuning (Rp {p25:,.0f}–{p75:,.0f} jt: Wajar) • "
                        f"Merah (> Rp {p75:,.0f} jt: Mahal). Dihitung dari {len(pembanding)} mobil sejenis."
                    )

    st.divider()

    # =========================================================================
    # BAGIAN 2: TANGGA BIAYA NAIK KELAS & DEALER VS PERORANGAN
    # =========================================================================
    st.markdown("### 2. Berapa Tambahan Biaya untuk 'Naik Kelas' & Beli di Mana yang Lebih Murah?")
    st.write(
        "Grafik kiri membantu Anda menghitung selisih dana jika ingin naik dari mobil kecil ke mobil keluarga atau SUV besar. "
        "Grafik kanan membandingkan selisih harga antara membeli di **Showroom/Dealer** dengan **Pemilik Langsung (Perorangan)**."
    )

    col_tangga, col_penjual = st.columns([1.2, 1])

    with col_tangga:
        df_tangga = df_clean[df_clean["Segmen_Mobil"] != "Mobil Listrik"].copy()
        df_tangga["Kombinasi_Kelas"] = df_tangga["Segmen_Mobil"] + " • " + df_tangga["Transmisi_ID"]
        ringkas_tangga = (
            df_tangga.groupby("Kombinasi_Kelas", as_index=False)["price_juta"]
            .median()
            .sort_values("price_juta", ascending=True)
        )

        fig_tangga = px.bar(
            ringkas_tangga,
            x="price_juta",
            y="Kombinasi_Kelas",
            orientation="h",
            text_auto=".0f",
            title="Tangga Harga Pasaran dari Paling Hemat ke Kelas Mewah",
            labels={"price_juta": "Patokan Harga Pasaran (Juta Rp)", "Kombinasi_Kelas": "Kelas Mobil & Transmisi"},
            color="price_juta",
            color_continuous_scale="Tealgrn"
        )
        fig_tangga.update_traces(texttemplate="Rp %{x:.0f} jt", textposition="outside")
        fig_tangga.update_layout(height=400, coloraxis_showscale=False, xaxis_range=[0, ringkas_tangga["price_juta"].max() * 1.18])
        st.plotly_chart(fig_tangga, use_container_width=True)
        st.caption("**Tips Pembeli:** Berpindah dari mobil harian manual ke mobil keluarga matic membutuhkan tambahan dana puluhan juta rupiah, dan melonjak jauh lebih tinggi saat masuk ke kelas SUV besar di atas 2.000 cc.")

    with col_penjual:
        kolom_penjual = next((c for c in ["seller_type", "tipe_penjual", "penjual"] if c in df_clean.columns), None)
        if kolom_penjual:
            df_penjual = df_clean[df_clean[kolom_penjual].notna()].copy()
            df_penjual["Penjual_ID"] = df_penjual[kolom_penjual].replace({
                "Dealer": "Showroom / Dealer",
                "Private": "Pemilik Langsung (Perorangan)"
            })
            ringkas_penjual = (
                df_penjual.groupby(["Segmen_Mobil", "Penjual_ID"], as_index=False)["price_juta"]
                .median()
            )
            fig_penjual = px.bar(
                ringkas_penjual,
                x="Segmen_Mobil",
                y="price_juta",
                color="Penjual_ID",
                barmode="group",
                text_auto=".0f",
                title="Showroom vs Pemilik Langsung: Mana Lebih Hemat?",
                labels={"Segmen_Mobil": "Kelas Mobil", "price_juta": "Harga Pasaran (Juta Rp)", "Penjual_ID": "Penjual"},
                color_discrete_sequence=WARNA
            )
            fig_penjual.update_traces(texttemplate="Rp %{y:.0f} jt", textposition="outside")
            fig_penjual.update_layout(height=400, xaxis_tickangle=-15, legend_title_text="Penjual")
            st.plotly_chart(fig_penjual, use_container_width=True)
            st.caption("**Tips Pembeli:** Membeli langsung dari pemilik perorangan umumnya lebih hemat dibanding showroom, namun dealer biasanya memberi kemudahan cicilan kredit dan jaminan surat-surat.")
        else:
            df_bbm_trans = (
                df_clean.groupby(["BBM_ID", "Transmisi_ID"], as_index=False)["price_juta"]
                .median()
            )
            fig_bbm = px.bar(
                df_bbm_trans,
                x="BBM_ID",
                y="price_juta",
                color="Transmisi_ID",
                barmode="group",
                text_auto=".0f",
                title="Harga Pasaran per Jenis Bahan Bakar & Transmisi",
                labels={"BBM_ID": "Bahan Bakar", "price_juta": "Harga Pasaran (Juta Rp)", "Transmisi_ID": "Transmisi"},
                color_discrete_sequence=WARNA
            )
            fig_bbm.update_traces(texttemplate="Rp %{y:.0f} jt", textposition="outside")
            fig_bbm.update_layout(height=400, legend_title_text="Transmisi")
            st.plotly_chart(fig_bbm, use_container_width=True)

    st.divider()

    # =========================================================================
    # BAGIAN 3: ADU HARGA & RAPOR KUALITAS ANTAR MEREK (MULTI-FAKTOR)
    # =========================================================================
    st.markdown("### 3. Adu Harga & Rapor Kualitas Antar Merek pada Spesifikasi Setara")
    st.write(
        "Bandingkan merek pilihan Anda secara adil—tidak hanya dari **harganya**, tetapi juga **usia tahun** "
        "dan **jarak tempuhnya** supaya Anda tahu mana merek yang paling *worth it*."
    )

    with st.container(border=True):
        merek_populer_default = [m for m in ["Toyota", "Honda", "Mitsubishi", "Suzuki", "Nissan", "Daihatsu"] if m in semua_merek] or semua_merek[:6]
        f1, f2, f3 = st.columns([1.5, 1, 1.3])
        with f1:
            adu_merek = st.multiselect(
                "Pilih Merek yang Ingin Dibandingkan (Bisa > 1):",
                options=semua_merek,
                default=merek_populer_default,
                key="adu_merek_pilih"
            )
        with f2:
            adu_trans = st.multiselect(
                "Transmisi:",
                options=opsi_trans,
                default=["Matic"] if "Matic" in opsi_trans else opsi_trans,
                key="adu_merek_trans"
            )
        with f3:
            adu_segmen = st.multiselect(
                "Ukuran / Kelas Mesin:",
                options=opsi_segmen,
                default=["Mobil Keluarga Menengah (1.500–2.000 cc)"] if "Mobil Keluarga Menengah (1.500–2.000 cc)" in opsi_segmen else opsi_segmen[:1],
                key="adu_merek_segmen"
            )

        f4, f5 = st.columns([1, 1.5])
        with f4:
            adu_bbm = st.multiselect(
                "Bahan Bakar:",
                options=opsi_bbm,
                default=opsi_bbm,
                key="adu_merek_bbm"
            )
        with f5:
            adu_tahun = st.slider(
                "Tahun Keluaran Mobil:",
                min_value=tahun_min,
                max_value=tahun_max,
                value=(max(tahun_min, 2017), tahun_max),
                key="adu_merek_tahun"
            )

        if not adu_merek or not adu_trans or not adu_segmen or not adu_bbm:
            st.warning("Silakan pilih minimal satu pilihan pada setiap kotak perbandingan di atas.")
            return

        df_setara = df_clean[
            (df_clean["brand"].isin(adu_merek)) &
            (df_clean["Transmisi_ID"].isin(adu_trans)) &
            (df_clean["Segmen_Mobil"].isin(adu_segmen)) &
            (df_clean["BBM_ID"].isin(adu_bbm)) &
            (df_clean["year"].between(adu_tahun[0], adu_tahun[1]))
        ]

        ringkas_merek = (
            df_setara.groupby("brand", as_index=False)
            .agg(
                Harga_Pasaran=("price_juta", "median"),
                Jumlah_Unit=("price_juta", "count"),
                Tahun_Umum=("year", "median"),
                KM_Umum=("mileage_km", "median")
            )
            .sort_values("Harga_Pasaran", ascending=True)
        )

        if len(ringkas_merek) < 2:
            st.warning("Pilihan yang cocok kurang dari 2 merek. Coba tambah pilihan merek atau perluas rentang tahun keluarannya.")
        else:
            col_bar_merek, col_rapor = st.columns([1.25, 1])

            with col_bar_merek:
                fig_merek = px.bar(
                    ringkas_merek,
                    x="Harga_Pasaran",
                    y="brand",
                    orientation="h",
                    text_auto=".0f",
                    hover_data={"Jumlah_Unit": True, "Tahun_Umum": ":.0f", "KM_Umum": ":,.0f", "Harga_Pasaran": ":.1f"},
                    title=f"Patokan Harga Pasaran ({', '.join(adu_trans)} • {adu_tahun[0]}–{adu_tahun[1]})",
                    labels={
                        "Harga_Pasaran": "Patokan Harga Pasaran (Juta Rp)",
                        "brand": "Merek Mobil",
                        "Jumlah_Unit": "Jumlah Unit",
                        "Tahun_Umum": "Tahun Umum",
                        "KM_Umum": "Jarak Tempuh Umum (km)"
                    },
                    color="Harga_Pasaran",
                    color_continuous_scale="Tealgrn"
                )
                fig_merek.update_traces(texttemplate="Rp %{x:.0f} jt", textposition="outside")
                fig_merek.update_layout(
                    height=max(360, len(ringkas_merek) * 44),
                    coloraxis_showscale=False,
                    xaxis_range=[0, ringkas_merek["Harga_Pasaran"].max() * 1.22]
                )
                st.plotly_chart(fig_merek, use_container_width=True)

            with col_rapor:
                st.markdown("**Rapor Perbandingan Lengkap (Harga + Tahun + KM):**")
                rapor_tampil = ringkas_merek.copy()
                rapor_tampil["Harga"] = rapor_tampil["Harga_Pasaran"].apply(lambda x: f"Rp {x:,.0f} jt")
                rapor_tampil["Tahun Umum"] = rapor_tampil["Tahun_Umum"].apply(lambda x: f"{int(round(x))}")
                rapor_tampil["KM Umum"] = rapor_tampil["KM_Umum"].apply(lambda x: f"{x/1000:,.0f} rb km")
                rapor_tampil["Catatan Data"] = rapor_tampil["Jumlah_Unit"].apply(
                    lambda n: f"{int(n)} unit (Data terbatas)" if n < 5 else f"{int(n)} unit"
                )
                st.dataframe(
                    rapor_tampil[["brand", "Harga", "Tahun Umum", "KM Umum", "Catatan Data"]].rename(columns={"brand": "Merek"}),
                    use_container_width=True,
                    hide_index=True
                )

            termurah = ringkas_merek.iloc[0]
            termahal = ringkas_merek.iloc[-1]
            selisih_merek = termahal["Harga_Pasaran"] - termurah["Harga_Pasaran"]
            persen_hemat = (selisih_merek / termahal["Harga_Pasaran"]) * 100 if termahal["Harga_Pasaran"] > 0 else 0

            st.success(
                f"**Kesimpulan Adu Merek:** Memilih **{termurah['brand']}** (sekitar **Rp {termurah['Harga_Pasaran']:,.0f} juta**, tahun umum **{int(round(termurah['Tahun_Umum']))}**, "
                f"KM umum **{termurah['KM_Umum']/1000:,.0f} rb km**) dibanding **{termahal['brand']}** (sekitar **Rp {termahal['Harga_Pasaran']:,.0f} juta**, "
                f"tahun umum **{int(round(termahal['Tahun_Umum']))}**) dapat menghemat **Rp {selisih_merek:,.0f} juta ({persen_hemat:.0f}% lebih murah)** untuk spesifikasi mesin dan transmisi yang setara!"
            )


def korelasi(df):
    st.subheader("Faktor Apa yang Paling Menentukan Harga Mobil Bekas?")
    st.write(
        "Grafik peringkat ini menunjukkan seberapa kuat pengaruh setiap fitur mobil dalam menaikkan atau menurunkan harga jualnya."
    )

    kecualikan_anomali = st.checkbox(
        "Gunakan data ukuran bodi yang sudah bersih (abaikan data ukuran tidak wajar)",
        value=True,
        key="corr_kecualikan_anomali"
    )

    df_corr = df.copy()
    if kecualikan_anomali and "flag_dimensi" in df_corr.columns:
        df_corr = df_corr[~df_corr["flag_dimensi"]]

    peta_faktor = {
        "engine_cc_clean": "Kapasitas Mesin (cc)",
        "lebar_mm": "Lebar Bodi Mobil",
        "velg_depan_inci": "Ukuran Velg Roda",
        "tangki_clean": "Kapasitas Tangki BBM",
        "panjang_mm": "Panjang Bodi Mobil",
        "jarak_roda_mm": "Jarak Roda (Wheelbase)",
        "year": "Tahun Keluaran Lebih Muda",
        "tinggi_mm": "Tinggi Bodi Mobil",
        "kapasitas_kursi": "Jumlah Kursi Penumpang",
        "mileage_km": "Jarak Tempuh Pemakaian (KM)",
        "pintu": "Jumlah Pintu"
    }

    kolom_ada = [k for k in peta_faktor if k in df_corr.columns]
    nilai_corr = df_corr[kolom_ada].corrwith(df_corr["price_juta"]).dropna()

    df_faktor = pd.DataFrame({
        "Faktor": [peta_faktor[k] for k in nilai_corr.index],
        "Kekuatan_Pengaruh": nilai_corr.values
    }).sort_values("Kekuatan_Pengaruh", ascending=True)

    df_faktor["Arah"] = df_faktor["Kekuatan_Pengaruh"].apply(
        lambda x: "Menaikkan Harga (Semakin Besar = Makin Mahal)" if x >= 0 else "Menurunkan Harga (Semakin Tinggi = Makin Murah)"
    )

    fig_faktor = px.bar(
        df_faktor,
        x="Kekuatan_Pengaruh",
        y="Faktor",
        color="Arah",
        orientation="h",
        text_auto=".2f",
        labels={
            "Kekuatan_Pengaruh": "Seberapa Kuat Pengaruhnya (-1 s.d. +1)",
            "Faktor": "Fitur / Spesifikasi Mobil",
            "Arah": "Dampak ke Harga"
        },
        color_discrete_sequence=[WARNA[1], WARNA[0]]
    )
    fig_faktor.update_traces(textposition="outside")
    fig_faktor.update_layout(height=480, legend_title_text="Dampak ke Harga", xaxis_range=[-0.6, 0.85])
    st.plotly_chart(fig_faktor, use_container_width=True)

    st.info(
        "**Kesimpulan Mudah Dipahami:**\n"
        "- **Faktor yang Bikin Harga Mahal (Batang ke Kanan):** **Kapasitas mesin (cc)** serta **ukuran bodi dan velg** yang besar adalah penentu utama harga tinggi (seperti pada SUV besar dan mobil mewah).\n"
        "- **Faktor yang Bikin Harga Turun (Batang ke Kiri):** Semakin tinggi **jarak tempuh (KM)** pemakaian, harga jual mobil semakin turun. Selain itu, jumlah kursi dan pintu berada di sisi kiri karena mobil mewah atau mobil sport umumnya hanya memiliki 2–4 kursi, sedangkan mobil keluarga 7 kursi harganya justru lebih terjangkau."
    )
