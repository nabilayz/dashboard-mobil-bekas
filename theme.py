
"""Komponen tampilan bersama untuk dashboard mobil bekas."""

from pathlib import Path
import base64
import streamlit as st


# =========================================
# 1. ASSET UTILITIES
# =========================================

def _base64(path: Path) -> str:
    """Mengubah file gambar menjadi base64."""
    return base64.b64encode(path.read_bytes()).decode("ascii")


# =========================================
# 2. LOAD THEME
# =========================================

def muat_tema(root: Path) -> None:
    """Memuat CSS dashboard."""
    css_path = root / "style.css"

    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(
            f"<style>{css}</style>",
            unsafe_allow_html=True
        )
    else:
        st.warning("File style.css tidak ditemukan.")


# =========================================
# 3. SIDEBAR NAVIGATION
# =========================================

def navigasi(root: Path) -> str:
    """Menampilkan identitas dan navigasi utama."""

    logo = root / "aset" / "logo car (1).png"

    with st.sidebar:

        # Brand / Logo
        if logo.exists():
            st.markdown(
                f"""
                <div class="sidebar-brand">
                    <div style="display:flex; align-items:center; gap:12px;">
                        <img
                            src="data:image/png;base64,{_base64(logo)}"
                            alt="Logo mobil"
                            style="width:48px; height:48px; object-fit:contain;"
                        >
                        <div>
                            <div class="sidebar-eyebrow">
                                AUTOMOTIVE MARKET
                            </div>
                            <div class="sidebar-title">
                                Di Balik Harga<br>Mobil Bekas
                            </div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        else:
            st.markdown(
                """
                <div class="sidebar-brand">
                    <div class="sidebar-eyebrow">
                        AUTOMOTIVE MARKET
                    </div>
                    <div class="sidebar-title">
                        Di Balik Harga Mobil Bekas
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown("---")

        # Main navigation
        st.markdown(
            '<div class="nav-caption">NAVIGASI UTAMA</div>',
            unsafe_allow_html=True
        )

        halaman = st.radio(
            "Navigasi utama",
            [
                "Beranda",
                "Eksplorasi Harga",
                "Pemodelan",
                "Estimasi Harga"
            ],
            label_visibility="collapsed"
        )

        st.markdown("---")

        # Project information
        st.markdown(
            """
            <div style="font-size:0.76rem; line-height:1.8;">
                <strong>Kelompok 10</strong><br>
                Pengantar Sains Data<br>
                IPB University
            </div>
            <br>
            <div style="font-size:0.72rem; line-height:1.7;">
                <strong>Data source</strong><br>
                Carmudi Indonesia
            </div>
            <br>
            <div style="
                font-size:0.68rem;
                line-height:1.6;
                opacity:0.85;
            ">
                Harga merupakan harga penawaran
                pada dataset, bukan harga transaksi.
            </div>
            """,
            unsafe_allow_html=True
        )

    return halaman


# =========================================
# 4. BERANDA HERO
# =========================================

def halaman_awal(root: Path) -> None:
    """Menampilkan hero image pada halaman beranda."""

    hero = root / "aset" / "Hero Image .jpeg"

    if hero.exists():
        gambar_latar = _base64(hero)

        st.markdown(
            f"""
            <section class="editorial-hero editorial-hero--image"
                style="
                    background-image:
                    linear-gradient(
                        90deg,
                        rgba(16,37,29,.92) 0%,
                        rgba(16,37,29,.78) 38%,
                        rgba(16,37,29,.20) 75%,
                        rgba(16,37,29,.05) 100%
                    ),
                    url('data:image/jpeg;base64,{gambar_latar}');
                ">

                <div class="hero-copy">
                    <div class="eyebrow">
                        01 / MARKET OVERVIEW
                    </div>

                    <div class="hero-title">
                        Di Balik Harga<br>Mobil Bekas
                    </div>

                    <div class="hero-rule"></div>

                    <p>
                        Telusuri karakteristik pasar dan faktor-faktor
                        yang memengaruhi harga mobil bekas melalui
                        data listing kendaraan.
                    </p>

                    <div class="hero-note">
                        Data-driven automotive intelligence
                    </div>
                </div>
            </section>
            """,
            unsafe_allow_html=True
        )

    else:
        st.warning("Hero image tidak ditemukan di folder aset.")


# =========================================
# 5. PAGE HEADING
# =========================================

def tajuk_halaman(
    judul: str,
    deskripsi: str,
    penanda: str
) -> None:
    """Menampilkan judul dan deskripsi halaman."""

    st.markdown(
        f"""
        <section class="page-heading">
            <div class="eyebrow">{penanda}</div>
            <h1>{judul}</h1>
            <p>{deskripsi}</p>
        </section>
        """,
        unsafe_allow_html=True
    )


# =========================================
# 6. FOOTER
# =========================================

def footer() -> None:
    """Menampilkan footer dashboard."""

    st.markdown(
        """
        <footer class="dashboard-footer">
            <strong>Di Balik Harga Mobil Bekas</strong>
            &nbsp; | &nbsp;
            Data source: Carmudi Indonesia
            &nbsp; | &nbsp;
            Kelompok 10 — IPB University
        </footer>
        """,
        unsafe_allow_html=True
    )
