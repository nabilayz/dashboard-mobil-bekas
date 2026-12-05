
from pathlib import Path

import html
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utilitas import angka, rupiah_juta, baca_data, WARNA


# =========================================================
# KONFIGURASI
# =========================================================

ROOT = Path(__file__).resolve().parent.parent
HASIL = ROOT / "hasil_pemodelan.joblib"
MODEL = [
    ROOT / "model_terbaik.joblib",
    ROOT / "model_harga.joblib",
]

FITUR = [
    "brand",
    "year",
    "mileage_km",
    "transmisi",
    "tipe_bahan_bakar",
    "engine_cc_clean",
    "kapasitas_kursi",
    "velg_depan_inci",
]

BBM = {
    "Petrol": "Bensin",
    "Diesel": "Diesel",
    "Hybrid": "Hibrida",
    "Electric": "Listrik",
}

TRANS = {
    "Automatic": "Otomatis",
    "Manual": "Manual",
}

NAMA_FITUR = {
    "brand": "Merek",
    "year": "Tahun",
    "mileage_km": "Jarak tempuh",
    "transmisi": "Transmisi",
    "tipe_bahan_bakar": "Bahan bakar",
    "engine_cc_clean": "Kapasitas mesin",
    "kapasitas_kursi": "Jumlah kursi",
    "velg_depan_inci": "Ukuran velg",
}

URUT_SEGMEN = [
    "< 100 juta",
    "100–200 juta",
    "200–400 juta",
    "400 juta–1 miliar",
    ">= 1 miliar",
]


# =========================================================
# HELPER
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


def grafik(fig, tinggi=320):
    fig.update_layout(
        template="plotly_white",
        height=tinggi,
        margin=dict(l=15, r=15, t=45, b=20),
        font=dict(
            family="Poppins, sans-serif",
            size=11,
            color="#29372F",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend_title_text="",
    )

    fig.update_xaxes(gridcolor="#E8EAF0")
    fig.update_yaxes(gridcolor="#E8EAF0")

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False},
    )


def _siapkan_data(df):
    data = df.copy()

    if "price_juta" not in data.columns and "price" in data.columns:
        data["price_juta"] = pd.to_numeric(
            data["price"], errors="coerce"
        ) / 1_000_000

    kolom_numerik = [
        "year",
        "mileage_km",
        "engine_cc_clean",
        "kapasitas_kursi",
        "velg_depan_inci",
        "price_juta",
        "price",
    ]

    for kolom in kolom_numerik:
        if kolom in data.columns:
            data[kolom] = pd.to_numeric(
                data[kolom], errors="coerce"
            )

    kolom_wajib = [
        "brand",
        "model_clean",
        "year",
        "mileage_km",
        "transmisi",
        "tipe_bahan_bakar",
        "engine_cc_clean",
        "kapasitas_kursi",
        "velg_depan_inci",
        "price_juta",
    ]

    for kolom in kolom_wajib:
        if kolom not in data.columns:
            data[kolom] = np.nan

    data = data.dropna(
        subset=[
            "brand",
            "year",
            "mileage_km",
            "price_juta",
        ]
    )

    data = data[
        (data["price_juta"] > 0)
        & (data["mileage_km"] >= 0)
    ].copy()

    return data


# =========================================================
# LOAD MODEL DAN HASIL PEMODELAN
# =========================================================

@st.cache_resource
def _muat_model(versi):
    for path in MODEL:
        if path.exists():
            return joblib.load(path), False

    # Model sementara hanya digunakan jika model final belum tersedia.
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    latih = baca_data("Training")

    pipe = Pipeline([
        (
            "preprocessor",
            ColumnTransformer(
                [
                    (
                        "kategori",
                        OneHotEncoder(handle_unknown="ignore"),
                        [
                            "brand",
                            "transmisi",
                            "tipe_bahan_bakar",
                        ],
                    )
                ],
                remainder="passthrough",
            ),
        ),
        (
            "model",
            RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])

    pipe.fit(latih[FITUR], latih["price"])

    return pipe, True


def muat_model():
    versi = max(
        [
            path.stat().st_mtime_ns
            for path in MODEL
            if path.exists()
        ],
        default=0,
    )

    return _muat_model(versi)


@st.cache_resource
def _muat_hasil(versi):
    return joblib.load(HASIL) if HASIL.exists() else None


def muat_hasil():
    versi = HASIL.stat().st_mtime_ns if HASIL.exists() else 0
    return _muat_hasil(versi)


# =========================================================
# MOBIL PEMBANDING
# =========================================================

def cari_pembanding(df, ref, harga_juta, n=10, abaikan=None):
    """
    Mencari kendaraan dengan karakteristik paling mirip
    berdasarkan tahun, jarak tempuh, mesin, harga,
    transmisi, bahan bakar, dan merek.
    """

    d = df.drop(index=abaikan, errors="ignore").copy()

    if d.empty:
        return d

    fitur_jarak = [
        ("year", ref["year"]),
        ("mileage_km", ref["mileage_km"]),
        ("engine_cc_clean", ref["engine_cc_clean"]),
    ]

    jarak = pd.Series(0.0, index=d.index)

    for kolom, nilai_ref in fitur_jarak:
        nilai = pd.to_numeric(d[kolom], errors="coerce")
        median = nilai.median()
        std = nilai.std()

        if pd.isna(std) or std == 0:
            std = 1

        nilai = nilai.fillna(median)

        if pd.isna(median):
            continue

        jarak += ((nilai - nilai_ref) / std) ** 2

    harga = d["price_juta"].clip(lower=0.01)
    std_log = np.log(harga).std()

    if pd.notna(std_log) and std_log > 0:
        jarak += (
            (np.log(harga) - np.log(max(harga_juta, 0.01)))
            / std_log
        ) ** 2

    jarak = np.sqrt(jarak)

    jarak += (d["transmisi"] != ref["transmisi"]).astype(float)
    jarak += (
        d["tipe_bahan_bakar"] != ref["tipe_bahan_bakar"]
    ).astype(float)
    jarak += 0.5 * (d["brand"] != ref["brand"]).astype(float)

    return d.loc[jarak.sort_values().index[:n]].copy()


def spek_umum(df, merek, bbm):
    d = df[
        (df["brand"] == merek)
        & (df["tipe_bahan_bakar"] == bbm)
    ]

    if d.empty:
        d = df[df["brand"] == merek]

    if d.empty:
        d = df

    def ambil_mode(kolom, default):
        nilai = d[kolom].dropna()

        if nilai.empty:
            return default

        return nilai.mode().iloc[0]

    cc = d["engine_cc_clean"].median()

    if pd.isna(cc):
        cc = 0

    return {
        "engine_cc_clean": (
            0 if bbm == "Electric" else float(cc)
        ),
        "kapasitas_kursi": int(
            ambil_mode("kapasitas_kursi", 5)
        ),
        "velg_depan_inci": float(
            ambil_mode("velg_depan_inci", 15)
        ),
    }


# =========================================================
# TABEL KENDARAAN
# =========================================================

def tabel(d, n=None):
    if d.empty:
        st.info("Tidak ada kendaraan untuk ditampilkan.")
        return

    kolom = [
        "brand",
        "model_clean",
        "year",
        "price_juta",
        "mileage_km",
        "transmisi",
        "tipe_bahan_bakar",
    ]

    t = d[kolom].head(n).copy()

    t = t.rename(
        columns={
            "brand": "Merek",
            "model_clean": "Model",
            "year": "Tahun",
            "price_juta": "Harga (juta Rp)",
            "mileage_km": "Jarak tempuh (km)",
            "transmisi": "Transmisi",
            "tipe_bahan_bakar": "Bahan bakar",
        }
    )

    t["Transmisi"] = t["Transmisi"].replace(TRANS)
    t["Bahan bakar"] = t["Bahan bakar"].replace(BBM)

    st.dataframe(
        t,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Tahun": st.column_config.NumberColumn(format="%d"),
            "Harga (juta Rp)": st.column_config.NumberColumn(
                format="%.1f"
            ),
            "Jarak tempuh (km)": st.column_config.NumberColumn(
                format="%d"
            ),
        },
    )


# =========================================================
# TAB 1: ESTIMASI HARGA
# =========================================================

def tab_estimasi(df):
    if df.empty:
        st.warning("Dataset belum memiliki data yang dapat digunakan.")
        return

    try:
        model, sementara = muat_model()
    except Exception as error:
        st.error(f"Model belum dapat dimuat: {error}")
        return

    if sementara:
        st.caption(
            "Catatan: model sementara digunakan untuk pengujian tampilan. "
            "Model final belum ditemukan."
        )

    kiri, kanan = st.columns(
        [1, 1.4],
        gap="large",
    )

    with kiri:
        st.markdown("#### Isi Data Mobil")

        merek_list = sorted(df["brand"].dropna().unique().tolist())

        if not merek_list:
            st.warning("Data merek tidak tersedia.")
            return

        indeks_toyota = (
            merek_list.index("Toyota")
            if "Toyota" in merek_list
            else 0
        )

        merek = st.selectbox(
            "Merek",
            merek_list,
            index=indeks_toyota,
            key="est_merek",
        )

        tahun_min = int(df["year"].min())
        tahun_max = int(df["year"].max())

        tahun_default = min(
            max(2020, tahun_min),
            tahun_max,
        )

        tahun = st.slider(
            "Tahun produksi",
            tahun_min,
            tahun_max,
            tahun_default,
            key="est_tahun",
        )

        km_max = max(
            250000,
            int(df["mileage_km"].max()),
        )

        km = st.slider(
            "Jarak tempuh (km)",
            0,
            km_max,
            min(50000, km_max),
            step=5000,
            key="est_km",
        )

        a, b = st.columns(2)

        trans = a.selectbox(
            "Transmisi",
            list(TRANS),
            format_func=TRANS.get,
            key="est_trans",
        )

        bbm = b.selectbox(
            "Bahan bakar",
            list(BBM),
            format_func=BBM.get,
            key="est_bbm",
        )

        with st.expander("Spesifikasi Lainnya (Opsional)"):

            gunakan_umum = st.checkbox(
                "Gunakan spesifikasi umum merek ini",
                value=True,
                key="est_umum",
            )

            if gunakan_umum:
                spek = spek_umum(df, merek, bbm)

            else:
                cc = st.number_input(
                    "Kapasitas mesin (cc)",
                    min_value=0,
                    max_value=6500,
                    value=1500,
                    step=100,
                    key="est_cc",
                    disabled=bbm == "Electric",
                )

                pilihan_kursi = sorted(
                    df["kapasitas_kursi"].dropna().unique().tolist()
                )

                pilihan_velg = sorted(
                    df["velg_depan_inci"].dropna().unique().tolist()
                )

                kursi = st.selectbox(
                    "Jumlah kursi",
                    pilihan_kursi if pilihan_kursi else [5],
                    key="est_kursi",
                )

                velg = st.selectbox(
                    "Ukuran velg (inci)",
                    pilihan_velg if pilihan_velg else [15],
                    key="est_velg",
                )

                spek = {
                    "engine_cc_clean": (
                        0 if bbm == "Electric" else cc
                    ),
                    "kapasitas_kursi": kursi,
                    "velg_depan_inci": velg,
                }

    x = {
        "brand": merek,
        "year": tahun,
        "mileage_km": km,
        "transmisi": trans,
        "tipe_bahan_bakar": bbm,
        **spek,
    }

    try:
        input_model = pd.DataFrame([x])[FITUR]
        harga = float(model.predict(input_model)[0])

        if not np.isfinite(harga) or harga <= 0:
            raise ValueError("Hasil prediksi tidak valid.")

    except Exception as error:
        kanan.error(
            "Perkiraan belum bisa dihitung. "
            f"Periksa kesesuaian fitur model. Detail: {error}"
        )
        return

    p = cari_pembanding(
        df,
        x,
        harga / 1_000_000,
    )

    with kanan:
        st.markdown("#### Perkiraan Harga")

        st.markdown(
            f"""
            <div class="kpi-card blue">
                <div class="kpi-label">HARGA WAJAR MENURUT MODEL</div>
                <div class="kpi-value">{html.escape(rupiah_juta(harga, 1))}</div>
                <div class="kpi-description">Estimasi berdasarkan spesifikasi kendaraan</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if p.empty:
            st.info(
                "Belum ditemukan kendaraan pembanding yang cukup."
            )
        else:
            lo, hi = p["price_juta"].quantile([0.25, 0.75])
            median = p["price_juta"].median()

            st.markdown(
                f"Mobil serupa ditawarkan pada kisaran "
                f"**Rp {angka(lo, 1)}–{angka(hi, 1)} juta**, "
                f"dengan harga tengah **Rp {angka(median, 1)} juta**."
            )

            fig = px.strip(
                p,
                x="price_juta",
                hover_name="model_clean",
                hover_data={
                    "year": True,
                    "mileage_km": True,
                },
                labels={
                    "price_juta": "Harga mobil pembanding (juta Rp)"
                },
                color_discrete_sequence=[WARNA[0]],
            )

            fig.update_traces(
                marker=dict(size=10, opacity=0.8)
            )

            fig.add_vrect(
                x0=lo,
                x1=hi,
                fillcolor=WARNA[2],
                opacity=0.2,
                line_width=0,
            )

            fig.add_vline(
                x=harga / 1_000_000,
                line_color=WARNA[1],
                line_width=3,
                annotation_text="Estimasi model",
            )

            grafik(fig, 230)

            st.caption(
                "Estimasi merupakan acuan harga iklan, bukan harga pasti. "
                "Kondisi fisik dan riwayat servis tidak ikut dihitung."
            )

    st.markdown("#### Mobil Pembanding")
    tabel(p)


# =========================================================
# TAB 2: CARI SESUAI ANGGARAN
# =========================================================

def tab_anggaran(df):
    st.markdown("#### Temukan Mobil Sesuai Budget")

    harga_min = max(0, int(df["price_juta"].min()))
    harga_max = max(harga_min + 1, int(df["price_juta"].max()) + 1)

    default_lo = min(max(150, harga_min), harga_max)
    default_hi = min(max(250, default_lo), harga_max)

    a, b = st.columns([2, 1])

    lo, hi = a.slider(
        "Budget kamu (juta Rp)",
        harga_min,
        harga_max,
        (default_lo, default_hi),
        step=10,
        key="cari_budget",
    )

    urut = b.selectbox(
        "Urutkan dari",
        [
            "Termurah",
            "Tahun terbaru",
            "Jarak tempuh terendah",
        ],
        key="cari_urut",
    )

    tahun_min = int(df["year"].min())
    tahun_max = int(df["year"].max())
    km_max = max(1, int(df["mileage_km"].max()))

    with st.expander("Filter Lainnya"):

        c1, c2, c3 = st.columns(3)

        merek = c1.multiselect(
            "Merek",
            sorted(df["brand"].dropna().unique()),
            key="cari_merek",
        )

        trans = c2.multiselect(
            "Transmisi",
            list(TRANS),
            format_func=TRANS.get,
            key="cari_trans",
        )

        bbm = c3.multiselect(
            "Bahan bakar",
            list(BBM),
            format_func=BBM.get,
            key="cari_bbm",
        )

        d1, d2 = st.columns(2)

        tahun_default = min(max(2015, tahun_min), tahun_max)

        thn = d1.slider(
            "Tahun minimal",
            tahun_min,
            tahun_max,
            tahun_default,
            key="cari_tahun",
        )

        km = d2.slider(
            "Jarak tempuh maksimal (km)",
            0,
            km_max,
            km_max,
            step=5000,
            key="cari_km",
        )

    f = df[
        df["price_juta"].between(lo, hi)
        & (df["year"] >= thn)
        & (df["mileage_km"] <= km)
    ].copy()

    for kolom, pilih in (
        ("brand", merek),
        ("transmisi", trans),
        ("tipe_bahan_bakar", bbm),
    ):
        if pilih:
            f = f[f[kolom].isin(pilih)]

    if f.empty:
        st.info(
            "Belum ada mobil yang cocok. "
            "Coba naikkan budget atau kurangi filter."
        )
        return

    st.markdown("#### Ringkasan Hasil")

    k1, k2, k3 = st.columns(3, gap="small")

    with k1:
        _kartu_kpi(
            "MOBIL YANG COCOK",
            angka(len(f)),
            "Listing sesuai kriteria",
            "blue",
        )

    with k2:
        _kartu_kpi(
            "HARGA TENGAH",
            f"Rp {angka(f['price_juta'].median(), 1)} juta",
            "Median harga penawaran",
            "purple",
        )

    with k3:
        _kartu_kpi(
            "TAHUN TENGAH",
            int(f["year"].median()),
            "Median tahun produksi",
            "green",
        )

    top = (
        f["brand"]
        .value_counts()
        .head(8)
        .sort_values()
        .reset_index()
    )

    top.columns = ["Merek", "Jumlah"]

    kiri, kanan = st.columns([1, 1.5], gap="large")

    with kiri:
        fig = px.bar(
            top,
            x="Jumlah",
            y="Merek",
            orientation="h",
            title="Merek yang Paling Banyak Tersedia",
            color_discrete_sequence=[WARNA[0]],
        )

        grafik(fig, 330)

    with kanan:
        st.markdown("**Daftar Kendaraan**")

        urutan = {
            "Termurah": ("price_juta", True),
            "Tahun terbaru": ("year", False),
            "Jarak tempuh terendah": ("mileage_km", True),
        }[urut]

        tabel(
            f.sort_values(
                urutan[0],
                ascending=urutan[1],
            ),
            100,
        )


# =========================================================
# TAB 3: KENDARAAN PEMBANDING
# =========================================================

def tab_pembanding(df):
    st.markdown("#### Bandingkan Kendaraan Serupa")

    st.caption(
        "Pilih kendaraan dari dataset untuk menemukan listing "
        "lain dengan karakteristik yang mendekati."
    )

    a, b, c = st.columns(3)

    merek_list = sorted(df["brand"].dropna().unique())

    merek = a.selectbox(
        "Merek",
        merek_list,
        key="pb_merek",
    )

    dm = df[df["brand"] == merek]

    model_list = sorted(dm["model_clean"].dropna().unique())

    if not model_list:
        st.warning("Model kendaraan tidak tersedia.")
        return

    model_ = b.selectbox(
        "Model",
        model_list,
        key="pb_model",
    )

    dl = dm[
        dm["model_clean"] == model_
    ].sort_values(
        ["year", "mileage_km"],
        ascending=False,
    )

    if dl.empty:
        st.warning("Listing kendaraan tidak ditemukan.")
        return

    label = {
        i: (
            f"{int(r.year)} • "
            f"{angka(r.mileage_km)} km • "
            f"Rp {angka(r.price_juta, 1)} juta"
        )
        for i, r in dl.iterrows()
    }

    idx = c.selectbox(
        "Mobil Acuan",
        list(label),
        format_func=label.get,
        key="pb_listing",
    )

    r = df.loc[idx]

    ref = {
        "brand": r.brand,
        "year": r.year,
        "mileage_km": r.mileage_km,
        "transmisi": r.transmisi,
        "tipe_bahan_bakar": r.tipe_bahan_bakar,
        "engine_cc_clean": (
            0 if pd.isna(r.engine_cc_clean)
            else r.engine_cc_clean
        ),
    }

    p = cari_pembanding(
        df,
        ref,
        r.price_juta,
        abaikan=idx,
    )

    if p.empty:
        st.info("Belum ditemukan kendaraan pembanding.")
        return

    median = p["price_juta"].median()

    if median > 0:
        selisih = (r.price_juta - median) / median * 100
    else:
        selisih = 0

    st.markdown("#### Perbandingan Harga")

    k1, k2, k3 = st.columns(3, gap="small")

    with k1:
        _kartu_kpi(
            "HARGA MOBIL ACUAN",
            f"Rp {angka(r.price_juta, 1)} juta",
            f"{r.brand} {r.model_clean}",
            "blue",
        )

    with k2:
        _kartu_kpi(
            "HARGA TENGAH PEMBANDING",
            f"Rp {angka(median, 1)} juta",
            "Median mobil serupa",
            "purple",
        )

    with k3:
        status = (
            "lebih mahal"
            if selisih > 0
            else "lebih murah"
            if selisih < 0
            else "setara"
        )

        _kartu_kpi(
            "SELISIH HARGA",
            f"{angka(abs(selisih), 1)}%",
            status,
            "pink",
        )

    fig = px.scatter(
        p,
        x="mileage_km",
        y="price_juta",
        hover_name="model_clean",
        hover_data={"year": True},
        labels={
            "mileage_km": "Jarak tempuh (km)",
            "price_juta": "Harga (juta Rp)",
        },
        title="Posisi Mobil Acuan terhadap Mobil Pembanding",
        color_discrete_sequence=[WARNA[0]],
    )

    fig.update_traces(
        marker=dict(size=11, opacity=0.75)
    )

    fig.add_trace(
        go.Scatter(
            x=[r.mileage_km],
            y=[r.price_juta],
            mode="markers",
            name="Mobil acuan",
            marker=dict(
                symbol="star",
                size=20,
                color=WARNA[1],
            ),
        )
    )

    grafik(fig, 350)

    st.markdown("**Daftar Mobil Pembanding**")
    tabel(p)


# =========================================================
# TAB 4: INSIGHT PASAR
# =========================================================

def temuan(df):
    hasil = muat_hasil()

    st.markdown("#### Gambaran Umum Pasar")

    oto = (
        (df["transmisi"] == "Automatic").mean() * 100
        if "transmisi" in df.columns
        else 0
    )

    merek_terbanyak = (
        df["brand"].value_counts().index[0]
        if not df["brand"].dropna().empty
        else "-"
    )

    k1, k2, k3, k4 = st.columns(4, gap="small")

    with k1:
        _kartu_kpi(
            "JUMLAH LISTING",
            angka(len(df)),
            "Observasi dalam dataset",
            "blue",
        )

    with k2:
        _kartu_kpi(
            "HARGA TENGAH",
            f"Rp {angka(df['price_juta'].median(), 1)} juta",
            "Median harga penawaran",
            "purple",
        )

    with k3:
        _kartu_kpi(
            "TRANSMISI OTOMATIS",
            f"{angka(oto, 1)}%",
            "Proporsi listing otomatis",
            "pink",
        )

    with k4:
        _kartu_kpi(
            "MEREK TERBANYAK",
            merek_terbanyak,
            "Jumlah listing terbanyak",
            "green",
        )

    st.divider()
    st.markdown("#### Seperti Apa Pasarnya?")

    a, b = st.columns(2, gap="large")

    if "segmen_harga" in df.columns:
        seg = (
            df["segmen_harga"]
            .value_counts()
            .reindex(URUT_SEGMEN)
            .fillna(0)
            .rename_axis("Rentang harga")
            .reset_index(name="Jumlah")
        )

        with a:
            fig = px.pie(
                seg,
                names="Rentang harga",
                values="Jumlah",
                hole=0.55,
                category_orders={
                    "Rentang harga": URUT_SEGMEN
                },
                color_discrete_sequence=[
                    WARNA[4],
                    WARNA[0],
                    WARNA[2],
                    WARNA[1],
                    WARNA[3],
                ],
                title="Mobil Menurut Rentang Harga",
            )

            grafik(fig)

            if seg["Jumlah"].sum() > 0:
                teratas = seg.loc[
                    seg["Jumlah"].idxmax(),
                    "Rentang harga",
                ]

                st.caption(
                    f"Rentang harga dengan listing terbanyak: **{teratas}**."
                )
    else:
        with a:
            st.info("Kolom segmen_harga tidak tersedia.")

    batas_km = [
        0,
        25000,
        50000,
        100000,
        np.inf,
    ]

    label_km = [
        "< 25 rb km",
        "25–50 rb km",
        "50–100 rb km",
        "> 100 rb km",
    ]

    jarak_data = df.copy()

    jarak_data["Kategori Jarak"] = pd.cut(
        jarak_data["mileage_km"],
        bins=batas_km,
        labels=label_km,
        include_lowest=True,
    )

    km = (
        jarak_data.groupby(
            "Kategori Jarak",
            observed=False,
        )["price_juta"]
        .median()
        .reindex(label_km)
        .dropna()
        .reset_index()
    )

    with b:
        if not km.empty:
            fig = px.bar(
                km,
                x="Kategori Jarak",
                y="price_juta",
                title="Harga Tengah Menurut Jarak Tempuh",
                labels={
                    "price_juta": "Harga tengah (juta Rp)",
                    "Kategori Jarak": "",
                },
                color_discrete_sequence=[WARNA[2]],
            )

            grafik(fig)

            st.caption(
                "Grafik menunjukkan perbedaan median harga "
                "pada kelompok jarak tempuh."
            )
        else:
            st.info("Data jarak tempuh belum mencukupi.")

    # -----------------------------------------------------
    # PERBANDINGAN MEREK DAN SPESIFIKASI
    # -----------------------------------------------------

    st.markdown("#### Perbandingan Merek dan Spesifikasi")

    a, b = st.columns(2, gap="large")

    gm = (
        df.groupby("brand")["price_juta"]
        .agg(["median", "size"])
        .query("size >= 10")["median"]
        .sort_values()
    )

    rank = pd.concat(
        [
            gm.head(5).to_frame().assign(Kelompok="Termurah"),
            gm.tail(5).to_frame().assign(Kelompok="Termahal"),
        ]
    ).reset_index()

    with a:
        if not rank.empty:
            fig = px.bar(
                rank,
                x="median",
                y="brand",
                orientation="h",
                color="Kelompok",
                title="Lima Merek Termurah dan Termahal",
                labels={
                    "median": "Harga tengah (juta Rp)",
                    "brand": "",
                },
                color_discrete_map={
                    "Termurah": WARNA[0],
                    "Termahal": WARNA[1],
                },
            )

            grafik(fig, 350)

            st.caption(
                "Perbandingan hanya mencakup merek dengan minimal "
                "10 listing."
            )
        else:
            st.info("Jumlah listing per merek belum mencukupi.")

    spek = pd.concat(
        [
            df.groupby("transmisi")["price_juta"]
            .median()
            .rename(index=TRANS)
            .to_frame()
            .assign(Kelompok="Transmisi"),

            df.groupby("tipe_bahan_bakar")["price_juta"]
            .median()
            .rename(index=BBM)
            .to_frame()
            .assign(Kelompok="Bahan bakar"),
        ]
    ).reset_index()

    spek.columns = ["Jenis", "Harga", "Kelompok"]

    with b:
        fig = px.bar(
            spek,
            x="Jenis",
            y="Harga",
            color="Kelompok",
            barmode="group",
            title="Harga Tengah Menurut Spesifikasi",
            labels={
                "Harga": "Harga tengah (juta Rp)",
                "Jenis": "",
            },
            color_discrete_sequence=[
                WARNA[0],
                WARNA[2],
            ],
        )

        grafik(fig, 350)

        st.caption(
            "Perbedaan harga merupakan gambaran deskriptif "
            "dari listing dalam dataset."
        )

    # -----------------------------------------------------
    # MODEL DAN FEATURE IMPORTANCE
    # -----------------------------------------------------

    st.divider()
    st.markdown("#### Faktor yang Berkaitan dengan Prediksi Harga")

    if not isinstance(hasil, dict):
        st.info(
            "Bagian evaluasi model akan tersedia setelah "
            "hasil_pemodelan.joblib tersedia."
        )
        return

    if "feature_importance" not in hasil:
        st.info("Feature importance tidak tersedia dalam hasil pemodelan.")
        return

    imp = hasil["feature_importance"].copy()

    if not {"Fitur", "Penurunan Skor"}.issubset(imp.columns):
        st.warning("Format feature importance tidak sesuai.")
        return

    imp["Nama Fitur"] = (
        imp["Fitur"]
        .map(NAMA_FITUR)
        .fillna(imp["Fitur"].astype(str))
    )

    imp = imp.sort_values("Penurunan Skor")

    top3 = (
        imp.sort_values("Penurunan Skor", ascending=False)
        ["Nama Fitur"]
        .head(3)
        .tolist()
    )

    a, b = st.columns(2, gap="large")

    with a:
        fig = px.bar(
            imp,
            x="Penurunan Skor",
            y="Nama Fitur",
            orientation="h",
            title="Feature Importance",
            labels={
                "Penurunan Skor": "Penurunan skor",
                "Nama Fitur": "",
            },
            color_discrete_sequence=[WARNA[0]],
        )

        grafik(fig, 350)

        st.caption(
            "Semakin besar penurunan skor, semakin besar kontribusi "
            "fitur terhadap performa model berdasarkan metode evaluasi."
        )

    with b:
        pred = hasil.get("prediksi_testing")

        if isinstance(pred, pd.DataFrame) and {
            "Harga Aktual",
            "Harga Prediksi",
        }.issubset(pred.columns):

            data_pred = pred.copy()

            if "Overlap Training" in data_pred.columns:
                data_pred = data_pred[
                    ~data_pred["Overlap Training"].fillna(False)
                ]

            data_pred = data_pred[
                data_pred["Harga Aktual"] < 1_000_000_000
            ].copy()

            data_pred["aktual"] = (
                data_pred["Harga Aktual"] / 1_000_000
            )

            data_pred["tebakan"] = (
                data_pred["Harga Prediksi"] / 1_000_000
            )

            fig = px.scatter(
                data_pred,
                x="aktual",
                y="tebakan",
                opacity=0.65,
                labels={
                    "aktual": "Harga aktual (juta Rp)",
                    "tebakan": "Harga prediksi (juta Rp)",
                },
                title="Prediksi Model vs Harga Aktual",
                color_discrete_sequence=[WARNA[2]],
            )

            if not data_pred.empty:
                batas = max(
                    data_pred["aktual"].max(),
                    data_pred["tebakan"].max(),
                )

                fig.add_trace(
                    go.Scatter(
                        x=[0, batas],
                        y=[0, batas],
                        mode="lines",
                        name="Prediksi tepat",
                        line=dict(
                            color=WARNA[1],
                            dash="dash",
                        ),
                    )
                )

            grafik(fig, 350)

            st.caption(
                "Titik yang semakin dekat dengan garis putus-putus "
                "menunjukkan prediksi yang semakin mendekati harga aktual."
            )

        else:
            st.info("Data prediksi testing belum tersedia.")

    if top3:
        st.info(
            "Tiga fitur dengan penurunan skor terbesar: "
            f"**{', '.join(top3)}**."
        )

    st.caption(
        "Feature importance menunjukkan kontribusi relatif fitur "
        "dalam model, bukan bukti hubungan sebab-akibat."
    )

    # -----------------------------------------------------
    # KESIMPULAN
    # -----------------------------------------------------

    st.divider()
    st.markdown("#### Kesimpulan dan Rekomendasi")

    st.success(
        "Harga mobil bekas berkaitan dengan berbagai karakteristik "
        "kendaraan secara bersamaan. Hasil estimasi pada dashboard "
        "dapat digunakan sebagai acuan awal, bukan sebagai harga pasti."
    )

    a, b, c = st.columns(3, gap="medium")

    with a:
        st.info(
            """
            **Untuk Pembeli**

            - Tentukan anggaran sebelum memilih kendaraan.
            - Bandingkan beberapa listing dengan spesifikasi serupa.
            - Periksa kondisi fisik dan dokumen kendaraan.
            """
        )

    with b:
        st.info(
            """
            **Untuk Penjual**

            - Gunakan harga tengah kendaraan serupa sebagai referensi.
            - Cantumkan spesifikasi kendaraan secara lengkap.
            - Pertimbangkan tahun produksi dan jarak tempuh.
            """
        )

    with c:
        st.warning(
            """
            **Hal yang Perlu Diingat**

            - Data menggunakan harga penawaran, bukan harga transaksi.
            - Kondisi fisik dan riwayat servis tidak ikut dihitung.
            - Hasil estimasi bergantung pada kualitas dan cakupan data.
            """
        )


# =========================================================
# HALAMAN UTAMA
# =========================================================

def tampilkan(df):
    data = _siapkan_data(df)

    st.caption(
        "Gunakan fitur estimasi harga, pencarian berdasarkan anggaran, "
        "dan perbandingan kendaraan untuk mengeksplorasi pasar mobil bekas."
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Estimasi Harga",
            "Cari Sesuai Anggaran",
            "Kendaraan Pembanding",
            "Insight Pasar",
        ]
    )

    with tab1:
        tab_estimasi(data)

    with tab2:
        tab_anggaran(data)

    with tab3:
        tab_pembanding(data)

    with tab4:
        temuan(data)
