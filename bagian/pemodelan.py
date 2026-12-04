
from pathlib import Path
import html
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utilitas import baca_data, ruang, angka, rupiah_juta


ROOT = Path(__file__).resolve().parent.parent
HASIL_PATH = ROOT / "hasil_pemodelan.joblib"


# =========================================================
# DESIGN SYSTEM - MODEL INTELLIGENCE
# =========================================================

def style_pemodelan():
    st.markdown("""
    <style>
    /* KPI GRID */
    .model-kpi {
        background: #FFFDFA;
        border: 1px solid #DED7C9;
        border-top: 4px solid #B99A64;
        border-radius: 15px;
        padding: 17px 16px;
        min-height: 116px;
        height: 100%;
        box-sizing: border-box;
        box-shadow: 0 3px 12px rgba(23, 37, 31, 0.04);
    }

    .model-kpi-label {
        color: #727B73;
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        margin-bottom: 11px;
    }

    .model-kpi-value {
        color: #192B24;
        font-size: clamp(1.05rem, 1.55vw, 1.55rem);
        font-weight: 750;
        line-height: 1.25;
        overflow-wrap: anywhere;
        word-break: normal;
    }

    .model-kpi-note {
        color: #858B82;
        font-size: 0.72rem;
        margin-top: 7px;
    }

    /* DATA SUMMARY */
    .model-data-summary {
        color: #727B73;
        font-size: 0.82rem;
        padding: 8px 2px 15px 2px;
    }

    /* CHART CONTAINER */
    div[data-testid="stPlotlyChart"] {
        border-radius: 14px;
    }

    </style>
    """, unsafe_allow_html=True)


def kartu_kpi(label, value, note=""):
    label = html.escape(str(label))
    value = html.escape(str(value))
    note = html.escape(str(note))

    st.markdown(f"""
    <div class="model-kpi">
        <div class="model-kpi-label">{label}</div>
        <div class="model-kpi-value">{value}</div>
        <div class="model-kpi-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# CHART STYLE
# =========================================================

def rapikan_chart(fig, tinggi=390):
    fig.update_layout(
        height=tinggi,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Plus Jakarta Sans, sans-serif",
            color="#26342E",
            size=11
        ),
        title=dict(
            font=dict(size=15, color="#26342E"),
            x=0,
            xanchor="left"
        ),
        margin=dict(l=45, r=25, t=55, b=45),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        hoverlabel=dict(
            bgcolor="#26342E",
            font_color="#FFFFFF"
        )
    )

    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        linecolor="#DED7C9"
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="#E8E2D7",
        zeroline=False
    )

    return fig


# =========================================================
# MAIN PAGE
# =========================================================

def tampilkan():
    """Menampilkan hasil pelatihan dan evaluasi model."""

    style_pemodelan()

    train = baca_data("Training")
    test = baca_data("Testing")

    if not HASIL_PATH.exists():
        ruang(
            "Perbandingan model regresi",
            "Model belum dilatih. Jalankan `python latih_model.py` "
            "dari folder utama dashboard, lalu muat ulang halaman ini."
        )
        return

    hasil = joblib.load(HASIL_PATH)

    cv = hasil["cv"].copy()
    evaluasi = hasil["evaluasi_testing"]

    # -----------------------------------------------------
    # HEADER
    # -----------------------------------------------------

    st.markdown(
        '<div style="color:#B99A64; font-size:0.72rem; '
        'font-weight:700; letter-spacing:0.15em;">'
        '03 / MODEL INTELLIGENCE</div>',
        unsafe_allow_html=True
    )

    st.title("Model Intelligence")

    st.caption(
        "Tinjau kualitas data, variabel prediktor, "
        "dan performa model prediksi harga mobil bekas."
    )

    # -----------------------------------------------------
    # DATA SUMMARY
    # -----------------------------------------------------

    st.markdown(
        f"""
        <div class="model-data-summary">
            <b>{angka(len(train))}</b> data pelatihan
            &nbsp; • &nbsp;
            <b>{angka(len(test))}</b> data pengujian
            &nbsp; • &nbsp;
            <b>8</b> variabel prediktor
        </div>
        """,
        unsafe_allow_html=True
    )

    # -----------------------------------------------------
    # KPI CARDS
    # -----------------------------------------------------

    st.subheader("Ringkasan Performa Model")

    model_terbaik = hasil["model_terbaik"]

    k1, k2, k3, k4 = st.columns(
        [1.15, 1, 1.15, 0.8],
        gap="medium"
    )

    with k1:
        kartu_kpi(
            "Model Terbaik",
            model_terbaik,
            "Berdasarkan MAE cross-validation"
        )

    with k2:
        kartu_kpi(
            "MAE Testing",
            rupiah_juta(evaluasi["MAE"], 2),
            "Rata-rata kesalahan absolut"
        )

    with k3:
        kartu_kpi(
            "RMSE Testing",
            rupiah_juta(evaluasi["RMSE"], 2),
            "Sensitif terhadap kesalahan besar"
        )

    with k4:
        kartu_kpi(
            "R² Testing",
            f"{evaluasi['R2']:.3f}",
            "Koefisien determinasi"
        )

    st.caption(
        "MAE dan RMSE menunjukkan besarnya kesalahan prediksi "
        "dalam juta rupiah. R² menunjukkan proporsi variasi "
        "harga yang dapat dijelaskan oleh model."
    )

    # -----------------------------------------------------
    # MODEL COMPARISON
    # -----------------------------------------------------

    st.divider()
    st.subheader("Perbandingan Performa Model")

    kiri, kanan = st.columns([1, 1.15], gap="large")

    with kiri:
        tampilan_cv = cv.rename(columns={
            "Model": "Model",
            "CV MAE": "MAE CV (Rp)",
            "CV RMSE": "RMSE CV (Rp)",
            "CV R²": "R² CV",
            "Simpangan Baku MAE": "Simpangan Baku MAE"
        })

        st.dataframe(
            tampilan_cv.style.format({
                "MAE CV (Rp)": "Rp {:,.0f}",
                "RMSE CV (Rp)": "Rp {:,.0f}",
                "R² CV": "{:.3f}",
                "Simpangan Baku MAE": "{:,.0f}"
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
            title="MAE Cross-validation",
            labels={
                "CV MAE": "MAE (rupiah)",
                "Model": ""
            },
            color_discrete_sequence=[
                "#365642",
                "#C36B48",
                "#B99A64"
            ],
            text_auto=".3s"
        )

        fig_cv.update_traces(
            textposition="outside",
            cliponaxis=False
        )

        rapikan_chart(fig_cv, 340)
        st.plotly_chart(fig_cv, width="stretch")

    # -----------------------------------------------------
    # TESTING DIAGNOSTICS
    # -----------------------------------------------------

    st.divider()
    st.subheader("Evaluasi Prediksi")

    pred = hasil["prediksi_testing"].copy()

    opsi = [
        "Seluruh data testing",
        "Tanpa baris yang overlap dengan training"
    ]

    pilihan = st.radio(
        "Dasar tampilan diagnostik",
        opsi,
        horizontal=True,
        key="pemodelan_filter_overlap"
    )

    if pilihan == opsi[1]:
        pred = pred.loc[~pred["Overlap Training"]].copy()

    st.caption(
        f"Jumlah observasi pada grafik: {angka(len(pred))}"
    )

    if pred.empty:
        st.warning("Tidak ada observasi untuk ditampilkan.")
    else:
        kiri, kanan = st.columns(2, gap="large")

        with kiri:
            fig = px.scatter(
                pred,
                x="Harga Aktual",
                y="Harga Prediksi",
                title="Harga Aktual vs Prediksi",
                labels={
                    "Harga Aktual": "Harga aktual (Rp)",
                    "Harga Prediksi": "Harga prediksi (Rp)"
                },
                opacity=0.65,
                color_discrete_sequence=["#657D65"]
            )

            batas = [
                min(
                    pred["Harga Aktual"].min(),
                    pred["Harga Prediksi"].min()
                ),
                max(
                    pred["Harga Aktual"].max(),
                    pred["Harga Prediksi"].max()
                )
            ]

            fig.add_trace(
                go.Scatter(
                    x=batas,
                    y=batas,
                    mode="lines",
                    name="Prediksi ideal",
                    line={
                        "color": "#C36B48",
                        "dash": "dash",
                        "width": 2
                    }
                )
            )

            rapikan_chart(fig, 390)
            st.plotly_chart(fig, width="stretch")

        with kanan:
            fig_res = px.scatter(
                pred,
                x="Harga Prediksi",
                y="Residual",
                title="Residual Plot",
                labels={
                    "Harga Prediksi": "Harga prediksi (Rp)",
                    "Residual": "Residual (Rp)"
                },
                opacity=0.65,
                color_discrete_sequence=["#B99A64"]
            )

            fig_res.add_hline(
                y=0,
                line_dash="dash",
                line_color="#C36B48"
            )

            rapikan_chart(fig_res, 390)
            st.plotly_chart(fig_res, width="stretch")

    # -----------------------------------------------------
    # ERROR DISTRIBUTION
    # -----------------------------------------------------

    st.divider()
    st.subheader("Distribusi Kesalahan Prediksi")

    if not pred.empty:
        fig_err = px.histogram(
            pred,
            x="Residual",
            nbins=30,
            title="Distribusi Residual",
            labels={
                "Residual": "Residual (Rp)",
                "count": "Jumlah observasi"
            },
            color_discrete_sequence=["#657D65"]
        )

        fig_err.add_vline(
            x=0,
            line_dash="dash",
            line_color="#C36B48"
        )

        rapikan_chart(fig_err, 330)
        st.plotly_chart(fig_err, width="stretch")

    # -----------------------------------------------------
    # FEATURE IMPORTANCE
    # -----------------------------------------------------

    st.divider()
    st.subheader("Fitur yang Paling Membantu Prediksi")

    imp = hasil["feature_importance"].sort_values(
        "Penurunan Skor",
        ascending=True
    )

    fig_imp = px.bar(
        imp,
        x="Penurunan Skor",
        y="Fitur",
        orientation="h",
        error_x="Simpangan Baku",
        labels={
            "Penurunan Skor": "Penurunan skor negatif-MAE",
            "Fitur": ""
        },
        color_discrete_sequence=["#365642"],
        title="Permutation Feature Importance"
    )

    rapikan_chart(fig_imp, 380)
    st.plotly_chart(fig_imp, width="stretch")

    st.caption(
        "Feature importance dihitung menggunakan permutation "
        "importance pada data testing. Semakin besar penurunan "
        "skor ketika fitur diacak, semakin besar kontribusinya "
        "terhadap performa prediksi model."
    )

    # -----------------------------------------------------
    # DATA QUALITY NOTES
    # -----------------------------------------------------

    diag = hasil["diagnostik"]

    with st.expander("Catatan kualitas data dan potensi data leakage"):

        st.write(
            f"Duplikat persis yang dihapus dari data latih sebelum "
            f"pemodelan: **{diag['duplikat_training_dihapus']}**."
        )

        st.write(
            f"Baris testing yang identik dengan data training: "
            f"**{diag['testing_overlap_training']} dari "
            f"{diag['jumlah_testing']}**."
        )

        st.write(
            "Karena sebagian observasi testing juga muncul pada "
            "training, metrik seluruh testing berpotensi terlalu "
            "optimistis. Gunakan pilihan 'Tanpa baris yang overlap' "
            "sebagai pemeriksaan tambahan. Untuk penelitian final, "
            "idealnya deduplikasi dilakukan sebelum pembagian "
            "train-test dan pembagian diulang secara terencana."
        )

        if hasil["evaluasi_testing_tanpa_overlap"]:
            bersih = hasil["evaluasi_testing_tanpa_overlap"]

            st.write(
                f"Evaluasi testing tanpa overlap — "
                f"MAE: {rupiah_juta(bersih['MAE'], 2)}, "
                f"RMSE: {rupiah_juta(bersih['RMSE'], 2)}, "
                f"R²: {bersih['R2']:.3f}."
            )
