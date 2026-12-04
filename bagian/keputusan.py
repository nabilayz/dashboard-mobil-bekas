# Anggota 5: Estimasi dan Rekomendasi
# Koordinasi dengan Anggota 4: halaman ini memakai model_terbaik.joblib (pipeline terlatih, input 8 kolom FITUR,
# output rupiah) dan hasil_pemodelan.joblib (metrik + feature importance), keduanya dari latih_model.py di folder utama.
# Keduanya harus dibuat dengan versi scikit-learn yang sama dengan komputer yang menjalankan dashboard.
# Jika model belum ada, dipakai model sementara agar tampilan bisa diuji.
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from utilitas import angka, rupiah_juta, baca_data, WARNA

ROOT = Path(__file__).resolve().parent.parent
HASIL = ROOT / "hasil_pemodelan.joblib"
MODEL = [ROOT / "model_terbaik.joblib", ROOT / "model_harga.joblib"]
CATATAN_MODEL_SEMENTARA = True  # ubah ke False untuk menyembunyikan catatan model sementara
FITUR = ["brand", "year", "mileage_km", "transmisi", "tipe_bahan_bakar",
         "engine_cc_clean", "kapasitas_kursi", "velg_depan_inci"]
BBM = {"Petrol": "Bensin", "Diesel": "Diesel", "Hybrid": "Hibrida", "Electric": "Listrik"}
TRANS = {"Automatic": "Otomatis", "Manual": "Manual"}
NAMA_FITUR = {"brand": "Merek", "year": "Tahun", "mileage_km": "Jarak tempuh", "transmisi": "Transmisi",
              "tipe_bahan_bakar": "Bahan bakar", "engine_cc_clean": "Kapasitas mesin",
              "kapasitas_kursi": "Jumlah kursi", "velg_depan_inci": "Ukuran velg"}
URUT_SEGMEN = ["< 100 juta", "100–200 juta", "200–400 juta", "400 juta–1 miliar", ">= 1 miliar"]


# ---------- model dan data pendukung ----------
@st.cache_resource
def _muat_model(versi):
    import joblib
    for p in MODEL:
        if p.exists():
            return joblib.load(p), False
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    latih = baca_data("Training")
    pipe = Pipeline([("p", ColumnTransformer([("k", OneHotEncoder(handle_unknown="ignore"),
                      ["brand", "transmisi", "tipe_bahan_bakar"])], remainder="passthrough")),
                     ("m", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))])
    return pipe.fit(latih[FITUR], latih["price"]), True


def muat_model():
    return _muat_model(max([p.stat().st_mtime_ns for p in MODEL if p.exists()], default=0))


@st.cache_resource
def _muat_hasil(versi):
    import joblib
    return joblib.load(HASIL) if HASIL.exists() else None


def muat_hasil():
    return _muat_hasil(HASIL.stat().st_mtime_ns if HASIL.exists() else 0)


def grafik(fig, tinggi=320):
    fig.update_layout(height=tinggi, margin=dict(l=10, r=10, t=45, b=10), legend_title=None, font=dict(color="#29372F"),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(gridcolor="#DED9CC")
    fig.update_yaxes(gridcolor="#DED9CC")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def tabel(d, n=None):
    t = d[["brand", "model_clean", "year", "price_juta", "mileage_km", "transmisi", "tipe_bahan_bakar"]].head(n).rename(columns={
        "brand": "Merek", "model_clean": "Model", "year": "Tahun", "price_juta": "Harga (juta Rp)",
        "mileage_km": "Jarak tempuh (km)", "transmisi": "Transmisi", "tipe_bahan_bakar": "Bahan bakar"})
    t["Transmisi"], t["Bahan bakar"] = t["Transmisi"].replace(TRANS), t["Bahan bakar"].replace(BBM)
    st.dataframe(t, hide_index=True, width="stretch", column_config={
        "Tahun": st.column_config.NumberColumn(format="%d"), "Harga (juta Rp)": st.column_config.NumberColumn(format="%d"),
        "Jarak tempuh (km)": st.column_config.NumberColumn(format="%d")})


def cari_pembanding(df, ref, harga_juta, n=10, abaikan=None):
    """Mobil paling mirip: jarak terstandar pada tahun, jarak tempuh, mesin, dan harga; penalti jika transmisi/bahan bakar/merek beda."""
    d = df.drop(index=abaikan) if abaikan is not None else df
    cc = d.engine_cc_clean.fillna(0)
    jarak = (((d.year - ref["year"]) / d.year.std()) ** 2 + ((d.mileage_km - ref["mileage_km"]) / d.mileage_km.std()) ** 2
             + ((cc - ref["engine_cc_clean"]) / cc.std()) ** 2
             + ((np.log(d.price_juta) - np.log(harga_juta)) / np.log(d.price_juta).std()) ** 2) ** 0.5
    jarak += (d.transmisi != ref["transmisi"]) + (d.tipe_bahan_bakar != ref["tipe_bahan_bakar"]) + 0.5 * (d.brand != ref["brand"])
    return d.loc[jarak.sort_values().index[:n]]


def spek_umum(df, merek, bbm):
    d = df[(df.brand == merek) & (df.tipe_bahan_bakar == bbm)]
    d = d if len(d) else (df[df.brand == merek] if (df.brand == merek).any() else df)
    cc = d.engine_cc_clean.median()
    cc = df.engine_cc_clean.median() if pd.isna(cc) else cc
    return {"engine_cc_clean": 0 if bbm == "Electric" else float(cc), "kapasitas_kursi": int(d.kapasitas_kursi.mode()[0]),
            "velg_depan_inci": float(d.velg_depan_inci.mode()[0])}


# ---------- tab 1: cek harga ----------
def tab_estimasi(df):
    model, sementara = muat_model()
    if sementara and CATATAN_MODEL_SEMENTARA:
        st.caption("Catatan: perkiraan sementara memakai model uji. Model final belum dipasang.")
    kiri, kanan = st.columns([1, 1.4], gap="large")
    with kiri:
        st.markdown("#### Isi data mobil")
        merek_list = sorted(df.brand.unique())
        merek = st.selectbox("Merek", merek_list, index=merek_list.index("Toyota"), key="est_merek")
        tahun = st.slider("Tahun produksi", 2000, int(df.year.max()), 2020, key="est_tahun")
        km = st.slider("Jarak tempuh (km)", 0, 250000, 50000, step=5000, key="est_km")
        a, b = st.columns(2)
        trans = a.selectbox("Transmisi", list(TRANS), format_func=TRANS.get, key="est_trans")
        bbm = b.selectbox("Bahan bakar", list(BBM), format_func=BBM.get, key="est_bbm")
        with st.expander("Spesifikasi lain (opsional)"):
            if st.checkbox("Saya tidak tahu, pakai spesifikasi umum merek ini", True, key="est_umum"):
                spek = spek_umum(df, merek, bbm)
            else:
                cc = st.number_input("Kapasitas mesin (cc)", 0, 6500, 1500, step=100, key="est_cc", disabled=bbm == "Electric")
                kursi = st.selectbox("Jumlah kursi", sorted(df.kapasitas_kursi.unique()), index=3, key="est_kursi")
                velg = st.selectbox("Ukuran velg (inci)", sorted(df.velg_depan_inci.unique()), index=4, key="est_velg")
                spek = {"engine_cc_clean": 0 if bbm == "Electric" else cc, "kapasitas_kursi": kursi, "velg_depan_inci": velg}
    x = {"brand": merek, "year": tahun, "mileage_km": km, "transmisi": trans, "tipe_bahan_bakar": bbm, **spek}
    try:
        harga = float(model.predict(pd.DataFrame([x])[list(getattr(model, "feature_names_in_", FITUR))])[0])
    except Exception as e:
        kanan.error(f"Perkiraan belum bisa dihitung. Hubungi tim modeling untuk mencocokkan kolom model. Detail: {e}")
        return
    p = cari_pembanding(df, x, harga / 1e6)
    lo, hi = p.price_juta.quantile([.25, .75])
    with kanan:
        st.markdown("#### Perkiraan harga")
        st.metric("Harga wajar menurut model", rupiah_juta(harga, 0))
        st.markdown(f"Mobil yang mirip dijual di kisaran **Rp {angka(lo)}–{angka(hi)} juta** (tengahnya Rp {angka(p.price_juta.median())} juta).")
        fig = px.strip(p, x="price_juta", hover_name="model_clean", hover_data={"year": True, "mileage_km": True},
                       color_discrete_sequence=[WARNA[0]], labels={"price_juta": "Harga mobil mirip (juta Rp)"})
        fig.update_traces(marker=dict(size=11, opacity=.8))
        fig.add_vrect(x0=lo, x1=hi, fillcolor=WARNA[2], opacity=.2, line_width=0)
        fig.add_vline(x=harga / 1e6, line_color=WARNA[1], line_width=3, annotation_text="Perkiraan", annotation_font_color=WARNA[1])
        grafik(fig, 210)
        st.caption("Ini perkiraan harga iklan, bukan harga pasti. Kondisi fisik dan riwayat servis tidak ikut dihitung.")
    st.markdown("#### Mobil pembanding")
    tabel(p)


# ---------- tab 2: cari sesuai budget ----------
def tab_anggaran(df):
    a, b = st.columns([2, 1])
    lo, hi = a.slider("Budget kamu (juta Rp)", 30, 1000, (150, 250), step=10, key="cari_budget")
    urut = b.selectbox("Urutkan dari", ["Termurah", "Tahun terbaru", "Jarak tempuh terendah"], key="cari_urut")
    with st.expander("Filter lainnya (opsional)"):
        c1, c2, c3 = st.columns(3)
        merek = c1.multiselect("Merek", sorted(df.brand.unique()), key="cari_merek")
        trans = c2.multiselect("Transmisi", list(TRANS), format_func=TRANS.get, key="cari_trans")
        bbm = c3.multiselect("Bahan bakar", list(BBM), format_func=BBM.get, key="cari_bbm")
        d1, d2 = st.columns(2)
        thn = d1.slider("Tahun minimal", int(df.year.min()), int(df.year.max()), 2015, key="cari_tahun")
        km = d2.slider("Jarak tempuh maksimal (km)", 0, int(df.mileage_km.max()), int(df.mileage_km.max()), step=5000, key="cari_km")
    f = df[df.price_juta.between(lo, hi) & (df.year >= thn) & (df.mileage_km <= km)]
    for kolom, pilih in (("brand", merek), ("transmisi", trans), ("tipe_bahan_bakar", bbm)):
        f = f[f[kolom].isin(pilih)] if pilih else f
    if f.empty:
        st.info("Belum ada mobil yang cocok. Coba naikkan budget atau kurangi filter.")
        return
    m1, m2, m3 = st.columns(3)
    m1.metric("Mobil yang cocok", angka(len(f)))
    m2.metric("Harga tengah", f"Rp {angka(f.price_juta.median())} juta")
    m3.metric("Tahun tengah", f"{int(f.year.median())}")
    top = f.brand.value_counts().head(8).sort_values().reset_index()
    top.columns = ["Merek", "Jumlah"]
    kiri, kanan = st.columns([1, 1.5], gap="large")
    with kiri:
        grafik(px.bar(top, x="Jumlah", y="Merek", orientation="h", title="Merek yang paling banyak tersedia",
                      color_discrete_sequence=[WARNA[0]]), 340)
    with kanan:
        st.markdown("**Daftar mobil**")
        urutan = {"Termurah": ("price_juta", True), "Tahun terbaru": ("year", False), "Jarak tempuh terendah": ("mileage_km", True)}[urut]
        tabel(f.sort_values(urutan[0], ascending=urutan[1]), 100)


# ---------- tab 3: mobil pembanding ----------
def tab_pembanding(df):
    st.write("Pilih satu mobil dari data, lalu lihat mobil lain yang paling mirip.")
    a, b, c = st.columns(3)
    merek = a.selectbox("Merek", sorted(df.brand.unique()), key="pb_merek")
    dm = df[df.brand == merek]
    model_ = b.selectbox("Model", sorted(dm.model_clean.unique()), key="pb_model")
    dl = dm[dm.model_clean == model_].sort_values(["year", "mileage_km"], ascending=False)
    label = {i: f"{r.year} • {angka(r.mileage_km)} km • Rp {angka(r.price_juta)} juta" for i, r in dl.iterrows()}
    idx = c.selectbox("Mobil acuan", list(label), format_func=label.get, key="pb_listing")
    r = df.loc[idx]
    ref = {"brand": r.brand, "year": r.year, "mileage_km": r.mileage_km, "transmisi": r.transmisi,
           "tipe_bahan_bakar": r.tipe_bahan_bakar, "engine_cc_clean": 0 if pd.isna(r.engine_cc_clean) else r.engine_cc_clean}
    p = cari_pembanding(df, ref, r.price_juta, abaikan=idx)
    med = p.price_juta.median()
    selisih = (r.price_juta - med) / med * 100
    m1, m2, m3 = st.columns(3)
    m1.metric("Harga mobil acuan", f"Rp {angka(r.price_juta)} juta")
    m2.metric("Harga tengah mobil mirip", f"Rp {angka(med)} juta")
    m3.metric("Dibanding mobil mirip", f"{angka(abs(selisih))}% {'lebih mahal' if selisih > 0 else 'lebih murah'}")
    fig = px.scatter(p, x="mileage_km", y="price_juta", hover_name="model_clean", hover_data={"year": True},
                     color_discrete_sequence=[WARNA[0]], labels={"mileage_km": "Jarak tempuh (km)", "price_juta": "Harga (juta Rp)"},
                     title="Mobil acuan (bintang) dan mobil yang mirip")
    fig.update_traces(marker=dict(size=12, opacity=.8))
    fig.add_trace(go.Scatter(x=[r.mileage_km], y=[r.price_juta], mode="markers", name="Mobil acuan",
                             marker=dict(symbol="star", size=22, color=WARNA[1])))
    grafik(fig, 340)
    tabel(p)


# ---------- tab 4: temuan utama ----------
def temuan(df):
    hasil = muat_hasil()
    oto = (df.transmisi == "Automatic").mean() * 100
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Mobil dalam data", angka(len(df)))
    k2.metric("Harga tengah", f"Rp {angka(df.price_juta.median())} juta")
    k3.metric("Bertransmisi otomatis", f"{angka(oto)}%")
    k4.metric("Merek terbanyak", df.brand.value_counts().index[0])

    st.subheader("Seperti apa pasarnya?")
    a, b = st.columns(2, gap="large")
    seg = df.segmen_harga.value_counts().reindex(URUT_SEGMEN).reset_index()
    seg.columns = ["Rentang harga", "Jumlah"]
    with a:
        grafik(px.pie(seg, names="Rentang harga", values="Jumlah", hole=.55, category_orders={"Rentang harga": URUT_SEGMEN},
                      color_discrete_sequence=[WARNA[4], WARNA[0], WARNA[2], WARNA[1], WARNA[3]], title="Mobil menurut rentang harga"))
        st.caption(f"Paling banyak mobil di rentang **{seg.loc[seg.Jumlah.idxmax(), 'Rentang harga']}**.")
    km = df.assign(Jarak=pd.cut(df.mileage_km, [0, 25e3, 50e3, 100e3, 1e7], labels=["< 25 rb km", "25–50 rb km", "50–100 rb km", "> 100 rb km"])
                   ).groupby("Jarak", observed=True).price_juta.median().reset_index()
    with b:
        grafik(px.bar(km, x="Jarak", y="price_juta", title="Makin jauh jarak tempuh, makin murah",
                      labels={"price_juta": "Harga tengah (juta Rp)", "Jarak": ""}, color_discrete_sequence=[WARNA[2]]))
        st.caption(f"Mobil di bawah 25 ribu km dijual sekitar Rp {angka(km.price_juta.iloc[0])} juta, "
                   f"sedangkan di atas 100 ribu km sekitar Rp {angka(km.price_juta.iloc[-1])} juta.")

    a, b = st.columns(2, gap="large")
    gm = df.groupby("brand").price_juta.agg(["median", "size"]).query("size >= 10")["median"].sort_values()
    rank = pd.concat([gm.head(5).to_frame().assign(Kelompok="Termurah"), gm.tail(5).to_frame().assign(Kelompok="Termahal")]).reset_index()
    with a:
        grafik(px.bar(rank, x="median", y="brand", orientation="h", color="Kelompok", title="Lima merek termurah dan termahal",
                      labels={"median": "Harga tengah (juta Rp)", "brand": ""}, color_discrete_map={"Termurah": WARNA[0], "Termahal": WARNA[1]}), 340)
        st.caption("Hanya merek dengan minimal 10 iklan.")
    spek = pd.concat([df.groupby("transmisi").price_juta.median().rename(index=TRANS).to_frame().assign(Kelompok="Transmisi"),
                      df.groupby("tipe_bahan_bakar").price_juta.median().rename(index=BBM).to_frame().assign(Kelompok="Bahan bakar")]).reset_index()
    spek.columns = ["Jenis", "Harga", "Kelompok"]
    with b:
        grafik(px.bar(spek, x="Jenis", y="Harga", color="Kelompok", title="Harga tengah menurut transmisi dan bahan bakar",
                      labels={"Harga": "Harga tengah (juta Rp)", "Jenis": ""}, color_discrete_sequence=[WARNA[0], WARNA[2]]), 340)
        st.caption(f"Mobil listrik hanya {angka((df.tipe_bahan_bakar == 'Electric').sum())} iklan, jadi gambarannya kurang pasti.")

    st.subheader("Apa yang menentukan harga, dan seberapa bisa dipercaya perkiraannya?")
    if not hasil:
        st.info("Bagian ini akan terisi setelah hasil pemodelan (hasil_pemodelan.joblib) tersedia.")
        top3 = []
    else:
        imp = hasil["feature_importance"].assign(Fitur=lambda t: t.Fitur.map(NAMA_FITUR)).sort_values("Penurunan Skor")
        top3 = imp.Fitur.tail(3).tolist()[::-1]
        ev = hasil.get("evaluasi_testing_tanpa_overlap") or hasil["evaluasi_testing"]
        pred = hasil["prediksi_testing"]
        pred = pred[(~pred["Overlap Training"]) & (pred["Harga Aktual"] < 1e9)].assign(
            aktual=lambda t: t["Harga Aktual"] / 1e6, tebakan=lambda t: t["Harga Prediksi"] / 1e6)
        a, b = st.columns(2, gap="large")
        with a:
            grafik(px.bar(imp, x="Penurunan Skor", y="Fitur", orientation="h", title="Faktor yang paling memengaruhi tebakan harga",
                          labels={"Penurunan Skor": "Besar pengaruh", "Fitur": ""}, color_discrete_sequence=[WARNA[0]]), 340)
            st.caption(f"Tiga faktor teratas: **{', '.join(top3)}**. Semakin panjang batang, semakin besar pengaruhnya.")
        with b:
            fig = px.scatter(pred, x="aktual", y="tebakan", opacity=.65, color_discrete_sequence=[WARNA[2]],
                             labels={"aktual": "Harga sebenarnya (juta Rp)", "tebakan": "Tebakan model (juta Rp)"},
                             title="Tebakan model vs harga sebenarnya")
            fig.add_trace(go.Scatter(x=[0, 1000], y=[0, 1000], mode="lines", name="Tebakan tepat",
                                     line=dict(color=WARNA[1], dash="dash")))
            grafik(fig, 340)
            st.caption(f"Rata-rata meleset sekitar **Rp {angka(ev['MAE'] / 1e6)} juta** "
                       f"({angka(ev['MAE'] / df.price.median() * 100)}% dari harga tengah). "
                       f"Makin dekat titik ke garis putus-putus, makin tepat. Mobil di bawah Rp 1 miliar yang belum pernah dilihat model.")

    st.subheader("Kesimpulan dan saran")
    st.success("Harga mobil bekas dipengaruhi banyak hal sekaligus"
               + (f", terutama **{', '.join(top3)}**" if top3 else "")
               + ". Perkiraan harga di dashboard ini cocok sebagai **acuan awal** untuk menawar atau memasang harga, bukan harga pasti.")
    a, b, c = st.columns(3, gap="medium")
    a.info("**Untuk pembeli**\n\n- Tentukan budget, lalu bandingkan 5–10 mobil mirip di tab Mobil Pembanding.\n"
           "- Harga jauh di bawah perkiraan? Periksa kondisi dan surat-suratnya lebih teliti.\n"
           "- Jarak tempuh menengah bisa jadi pilihan hemat dibanding yang masih sangat rendah.")
    b.info("**Untuk penjual**\n\n- Pasang harga dengan acuan harga tengah mobil mirip, bukan satu iklan saja.\n"
           "- Tulis spesifikasi lengkap (tahun, km, transmisi, mesin) agar mudah dibandingkan.\n"
           "- Jarak tempuh rendah dan tahun lebih baru layak dihargai lebih tinggi.")
    c.warning("**Perlu diingat**\n\n- Harga di data adalah harga tawar, bukan harga jadi.\n"
              "- Kondisi fisik dan riwayat servis tidak ikut dihitung.\n"
              "- Perkiraan kurang akurat untuk mobil mewah dan mobil listrik karena datanya sedikit.")


def tampilkan(df):
    st.caption("Masukkan spesifikasi untuk memperkirakan harga, mencari pilihan dalam anggaran, atau membandingkan unit serupa.")
    a, b, c = st.tabs(["Estimasi Harga", "Cari Sesuai Anggaran", "Kendaraan Pembanding"])
    with a: tab_estimasi(df)
    with b: tab_anggaran(df)
    with c: tab_pembanding(df)
