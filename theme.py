"""Komponen tampilan bersama; tidak mengubah perhitungan analitik tiap halaman."""
from pathlib import Path
import base64
import streamlit as st

def _base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")

def muat_tema(root: Path) -> None:
    st.markdown(f"<style>{(root / 'style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

def navigasi(root: Path) -> str:
    logo = root / "aset" / "logo car (1).png"
    with st.sidebar:
        if logo.exists():
            st.markdown(f'''<div class="brand-block"><div class="brand-lockup"><img src="data:image/png;base64,{_base64(logo)}" alt="Ikon mobil"><div><div class="brand-kicker">AUTOMOTIVE MARKET INTELLIGENCE</div><div class="brand-title">Di Balik Harga<br>Mobil Bekas</div></div></div></div>''', unsafe_allow_html=True)
        else: st.markdown("### Di Balik Harga Mobil Bekas")
        st.markdown('<div class="nav-caption">NAVIGASI UTAMA</div>', unsafe_allow_html=True)
        halaman = st.radio("Navigasi utama", ["Beranda", "Eksplorasi Harga", "Pemodelan", "Estimasi Harga"], label_visibility="collapsed")
        st.markdown("---")
        st.caption("Kelompok 10 • Pengantar Sains Data • IPB")
        st.caption("Harga adalah harga penawaran pada dataset, bukan harga transaksi.")
    return halaman

def halaman_awal(root: Path) -> None:
    hero = root / "aset" / "Hero Image .jpeg"
    gambar_latar = _base64(hero) if hero.exists() else ""
    st.markdown(f'''<section class="editorial-hero editorial-hero--image" style="background-image:linear-gradient(90deg, rgba(16,37,29,.98) 0%, rgba(16,37,29,.92) 39%, rgba(16,37,29,.28) 70%, rgba(16,37,29,.08) 100%), url('data:image/jpeg;base64,{gambar_latar}');"><div class="hero-copy"><div class="eyebrow">01 / MARKET OVERVIEW</div><div class="hero-title">Di Balik Harga<br>Mobil Bekas</div><div class="hero-rule"></div><p>Telusuri karakteristik pasar dan faktor-faktor yang memengaruhi harga mobil bekas melalui data listing kendaraan.</p><div class="hero-note">Data-driven automotive intelligence</div></div></section>''', unsafe_allow_html=True)

def tajuk_halaman(judul: str, deskripsi: str, penanda: str) -> None:
    st.markdown(f'''<section class="page-heading"><div class="eyebrow">{penanda}</div><h1>{judul}</h1><p>{deskripsi}</p></section>''', unsafe_allow_html=True)

def footer() -> None:
    st.markdown('''<footer class="site-footer"><strong>Di Balik Harga Mobil Bekas</strong> — Dashboard pembelajaran berbasis data listing. Grafik dan estimasi menggambarkan harga penawaran; kondisi fisik, riwayat servis, dan negosiasi tidak seluruhnya tercakup dalam model.</footer>''', unsafe_allow_html=True)
