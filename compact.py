"""Tampilan ringkas untuk halaman analitik; data, model, dan modul detail tetap dipertahankan."""
from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import html

from bagian.bivariat import _overlapping_density
from utilitas import angka, rupiah_juta

ROOT = Path(__file__).resolve().parent


def eksplorasi(df):
    st.caption("Pilih merek pada filter; gunakan grafik untuk membandingkan kisaran harga dan faktor pendorongnya.")
    merek_awal = df.brand.value_counts().head(8).index.tolist()
    merek = st.multiselect("Merek", sorted(df.brand.dropna().unique()), default=merek_awal, key="compact_merek")
    data = df[df.brand.isin(merek)].copy() if merek else df.copy()
    data["Harga (juta Rp)"] = data.price / 1e6

    urutan_merek = data.groupby("brand")["Harga (juta Rp)"].median().sort_values(ascending=False).index.tolist()
    harga = _overlapping_density(
        df_plot=data, category_col="brand", value_col="Harga (juta Rp)", orders=urutan_merek,
        palette=["#36533F", "#C36B48", "#B99A64", "#8099AE"], color_map=None,
        log_y=True, x_label="Harga penawaran (juta Rp)",
        title="Kepadatan Harga per Merek", height=350, margin_b=30,
    )
    jarak = px.scatter(data, x="mileage_km", y="Harga (juta Rp)", color="tipe_bahan_bakar",
                       hover_data=["brand", "model_clean", "year"], opacity=.55,
                       title="Harga vs Jarak Tempuh", labels={"mileage_km": "Jarak tempuh (km)", "tipe_bahan_bakar": "Bahan bakar"},
                       color_discrete_sequence=["#36533F", "#C36B48", "#B99A64", "#8099AE"])
    jarak.update_layout(height=390, margin=dict(t=55, l=10, r=10, b=25))
    a, b = st.columns(2)
    a.plotly_chart(harga, use_container_width=True)
    b.plotly_chart(jarak, use_container_width=True)

    numerik = [c for c in ["price", "year", "mileage_km", "engine_cc_clean", "kapasitas_kursi", "velg_depan_inci"] if c in data]
    corr = data[numerik].corr(method="spearman").loc[numerik, "price"].drop("price").sort_values()
    nama = {"year": "Tahun produksi", "mileage_km": "Jarak tempuh", "engine_cc_clean": "Kapasitas mesin", "kapasitas_kursi": "Kapasitas kursi", "velg_depan_inci": "Velg depan"}
    ringkas = corr.rename(index=nama).reset_index(); ringkas.columns = ["Faktor", "Korelasi"]
    fig_corr = px.bar(ringkas, x="Korelasi", y="Faktor", orientation="h", color="Korelasi", color_continuous_scale=["#C36B48", "#F4F0E7", "#36533F"], title="Korelasi Spearman dengan Harga")
    fig_corr.update_layout(height=320, coloraxis_showscale=False, margin=dict(t=55, l=10, r=10, b=20))
    kiri, kanan = st.columns([1.35, .9])
    kiri.plotly_chart(fig_corr, use_container_width=True)
    with kanan:
        with st.container(border=True):
            st.markdown("#### Insight Cepat")
            terkuat = ringkas.iloc[ringkas.Korelasi.abs().idxmax()]
            st.markdown(f"• Faktor terkuat: **{terkuat.Faktor}** ({terkuat.Korelasi:.2f}).")
            st.markdown("• Nilai positif berarti cenderung naik bersama harga; negatif berarti berlawanan arah.")
            st.caption("Korelasi menggambarkan pola, bukan sebab-akibat.")

def kartu_model(label, nilai, keterangan):
    label = html.escape(str(label))
    nilai = html.escape(str(nilai))
    keterangan = html.escape(str(keterangan))

    st.markdown(f"""
    <div style="
        background:#FFFDFA;
        border:1px solid #DED7C9;
        border-top:4px solid #B99A64;
        border-radius:15px;
        padding:18px 20px;
        min-height:125px;
        height:100%;
        box-sizing:border-box;
        box-shadow:0 3px 12px rgba(23,37,31,.04);
    ">
        <div style="
            color:#727B73;
            font-size:12px;
            font-weight:700;
            letter-spacing:1.2px;
            margin-bottom:12px;
        ">{label}</div>

        <div style="
            color:#192B24;
            font-size:clamp(19px, 2vw, 29px);
            font-weight:750;
            line-height:1.25;
            overflow-wrap:anywhere;
        ">{nilai}</div>

        <div style="
            color:#858B82;
            font-size:11px;
            margin-top:8px;
        ">{keterangan}</div>
    </div>
    """, unsafe_allow_html=True)


def model():
    path = ROOT / "hasil_pemodelan.joblib"

    if not path.exists():
        st.warning("Hasil pemodelan belum tersedia.")
        return

    hasil = joblib.load(path)
    evaluasi = hasil["evaluasi_testing"]

        # HEADER KPI
    st.markdown("### Ringkasan Performa Model")

    # Baris pertama
    a, b = st.columns(2, gap="medium")

    with a:
        with st.container(border=True):
            st.caption("MODEL TERBAIK")
            st.metric(
                label="",
                value=hasil["model_terbaik"],
                help="Dipilih berdasarkan MAE cross-validation."
            )
            st.caption("Model dengan rata-rata kesalahan CV terendah.")

    with b:
        with st.container(border=True):
            st.caption("MAE TESTING")
            st.metric(
                label="",
                value=f"Rp {evaluasi['MAE'] / 1_000_000:,.1f} jt",
                help="Mean Absolute Error."
            )
            st.caption("Rata-rata selisih absolut prediksi dengan harga aktual.")

    # Baris kedua
    c, d = st.columns(2, gap="medium")

    with c:
        with st.container(border=True):
            st.caption("RMSE TESTING")
            st.metric(
                label="",
                value=f"Rp {evaluasi['RMSE'] / 1_000_000:,.1f} jt",
                help="Root Mean Squared Error."
            )
            st.caption("Memberi penalti lebih besar pada kesalahan prediksi besar.")

    with d:
        with st.container(border=True):
            st.caption("R² TESTING")
            st.metric(
                label="",
                value=f"{evaluasi['R2']:.3f}",
                help="Koefisien determinasi."
            )
            st.caption("Proporsi variasi harga yang dijelaskan oleh model.")

    st.caption(
        "MAE dan RMSE ditampilkan dalam juta rupiah (jt). "
        "Hasil evaluasi merupakan gambaran performa model pada data testing."
    )

    # PERBANDINGAN MODEL
    st.divider()
    st.markdown("### Perbandingan Performa Model")

    cv = hasil["cv"].copy()

    kiri, kanan = st.columns([1, 1.15], gap="large")

    with kiri:
        tabel = cv.rename(columns={
            "CV MAE": "MAE CV (Rp)",
            "CV RMSE": "RMSE CV (Rp)",
            "CV R²": "R² CV"
        })

        kolom_format = {
            "MAE CV (Rp)": "Rp {:,.0f}",
            "RMSE CV (Rp)": "Rp {:,.0f}",
            "R² CV": "{:.3f}"
        }

        st.dataframe(
            tabel.style.format({
                k: v for k, v in kolom_format.items()
                if k in tabel.columns
            }),
            hide_index=True,
            width="stretch"
        )

    with kanan:
        fig_cv = px.bar(
            cv,
            x="Model",
            y="CV MAE",
            color="Model",
            text_auto=".2s",
            title="Perbandingan MAE Cross-validation",
            labels={"CV MAE": "MAE (rupiah)", "Model": ""},
            color_discrete_sequence=[
                "#36533F", "#C36B48", "#B99A64"
            ]
        )

        fig_cv.update_traces(
            textposition="outside",
            cliponaxis=False
        )

        fig_cv.update_layout(
            height=350,
            showlegend=False,
            margin=dict(t=60, l=15, r=15, b=35),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#26342E", size=11),
            yaxis=dict(
                showgrid=True,
                gridcolor="#E8E2D7",
                title="MAE (rupiah)"
            ),
            xaxis=dict(showgrid=False)
        )

        st.plotly_chart(fig_cv, use_container_width=True)

    # AKTUAL VS PREDIKSI
    st.divider()
    st.markdown("### Evaluasi Prediksi")

    pred = hasil["prediksi_testing"].copy()

    pred["Aktual (juta Rp)"] = pred["Harga Aktual"] / 1e6
    pred["Prediksi (juta Rp)"] = pred["Harga Prediksi"] / 1e6

    fig_pred = px.scatter(
        pred,
        x="Aktual (juta Rp)",
        y="Prediksi (juta Rp)",
        opacity=.55,
        title="Harga Aktual vs Harga Prediksi",
        labels={
            "Aktual (juta Rp)": "Harga aktual (juta Rp)",
            "Prediksi (juta Rp)": "Harga prediksi (juta Rp)"
        },
        color_discrete_sequence=["#657D65"]
    )

    batas = [
        min(
            pred["Aktual (juta Rp)"].min(),
            pred["Prediksi (juta Rp)"].min()
        ),
        max(
            pred["Aktual (juta Rp)"].max(),
            pred["Prediksi (juta Rp)"].max()
        )
    ]

    fig_pred.add_trace(
        go.Scatter(
            x=batas,
            y=batas,
            mode="lines",
            name="Prediksi ideal",
            line=dict(
                color="#C36B48",
                dash="dash",
                width=2
            )
        )
    )

    fig_pred.update_layout(
        height=390,
        margin=dict(t=55, l=45, r=20, b=45),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#26342E", size=11),
        xaxis=dict(
            showgrid=False,
            title="Harga aktual (juta Rp)"
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="#E8E2D7",
            title="Harga prediksi (juta Rp)"
        )
    )

    st.plotly_chart(fig_pred, use_container_width=True)

    # FEATURE IMPORTANCE
    st.divider()
    st.markdown("### Fitur yang Paling Membantu Prediksi")

    imp = hasil["feature_importance"].sort_values(
        "Penurunan Skor",
        ascending=True
    )

    fig_imp = px.bar(
        imp,
        x="Penurunan Skor",
        y="Fitur",
        orientation="h",
        title="Permutation Feature Importance",
        color_discrete_sequence=["#36533F"],
        labels={
            "Penurunan Skor": "Penurunan skor negatif-MAE",
            "Fitur": ""
        }
    )

    fig_imp.update_layout(
        height=350,
        margin=dict(t=55, l=15, r=15, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#26342E", size=11),
        xaxis=dict(
            showgrid=True,
            gridcolor="#E8E2D7"
        ),
        yaxis=dict(showgrid=False)
    )

    st.plotly_chart(fig_imp, use_container_width=True)

    st.caption(
        "Feature importance dihitung menggunakan permutation "
        "importance pada data testing. Semakin besar penurunan "
        "skor ketika fitur diacak, semakin penting fitur tersebut "
        "bagi prediksi model. Ini menunjukkan kontribusi prediktif, "
        "bukan hubungan sebab-akibat."
    )

    # CARA MEMBACA
    with st.container(border=True):
        st.markdown("#### Cara Membaca")
        kiri, kanan = st.columns(2)

        with kiri:
            st.markdown(
                "- **MAE:** semakin kecil, semakin dekat prediksi "
                "dengan harga aktual."
            )
            st.markdown(
                "- **RMSE:** lebih sensitif terhadap kesalahan "
                "prediksi yang besar."
            )

        with kanan:
            st.markdown(
                "- **R²:** semakin dekat ke 1, semakin besar "
                "variasi harga yang dijelaskan model."
            )
            st.markdown(
                "- **Feature importance:** menunjukkan fitur "
                "yang paling membantu model membuat prediksi."
            )

        st.caption(
            "Estimasi model merupakan acuan awal, bukan jaminan "
            "harga transaksi kendaraan."
        )
