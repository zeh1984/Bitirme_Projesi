"""
Adım 5 - Streamlit kullanıcı arayüzü.

rag_motoru.py ve guvenlik.py ile entegre çalışır.
"""

from __future__ import annotations

import html

import streamlit as st

from guvenlik import yaniti_guvenlik_katmanindan_gecir
from rag_motoru import (
    api_anahtari_yukle,
    llm_olustur,
    rag_cevapla,
    vektor_veritabani_yukle,
)

HAYVAN_TURLERI = [
    "Kedi",
    "Köpek",
    "Sığır",
    "Koyun",
    "Keçi",
    "At",
    "Domuz",
    "Kanatlı (Tavuk/Hindi)",
    "Diğer",
]

PROJE_ADI = "Hayvan Sağlığı RAG Asistanı"

MOBIL_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --bg-main: #f4f6f9;
        --bg-card: #ffffff;
        --indigo-600: #4f46e5;
        --indigo-500: #6366f1;
        --cyan-400: #22d3ee;
        --slate-700: #334155;
        --slate-500: #64748b;
    }

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    /* ── Arka plan ── */
    .stApp {
        background: linear-gradient(160deg, #f4f6f9 0%, #eef1f6 45%, #f8fafc 100%);
    }

    .block-container {
        padding-top: 1.2rem;
        max-width: 920px;
    }

    #MainMenu, footer, header { visibility: hidden; }

    [data-testid="collapsedControl"] {
        visibility: visible !important;
        opacity: 1 !important;
        display: flex !important;
        color: #1f2937 !important;
        z-index: 99999 !important;
        position: relative !important;
    }
    [data-testid="collapsedControl"] button,
    [data-testid="collapsedControl"] svg {
        color: #1f2937 !important;
        fill: #1f2937 !important;
    }

    /* ── Gradient Banner ── */
    .hero-banner {
        background: linear-gradient(135deg, #1e1b4b 0%, #3730a3 35%, #0891b2 70%, #06b6d4 100%);
        border-radius: 20px;
        padding: 2rem 2.2rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 20px 45px -12px rgba(30, 27, 75, 0.45);
        position: relative;
        overflow: hidden;
    }
    .hero-banner::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -20%;
        width: 280px;
        height: 280px;
        background: rgba(255,255,255,0.08);
        border-radius: 50%;
    }
    .hero-banner::after {
        content: '';
        position: absolute;
        bottom: -40%;
        left: -10%;
        width: 200px;
        height: 200px;
        background: rgba(34, 211, 238, 0.15);
        border-radius: 50%;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        color: #ffffff;
        margin: 0 0 0.4rem 0;
        letter-spacing: -0.02em;
        position: relative;
        z-index: 1;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        color: rgba(255,255,255,0.88);
        margin: 0;
        font-weight: 500;
        position: relative;
        z-index: 1;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255,255,255,0.18);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(255,255,255,0.25);
        border-radius: 999px;
        padding: 0.25rem 0.85rem;
        font-size: 0.75rem;
        font-weight: 600;
        color: #e0f2fe;
        margin-bottom: 0.75rem;
        position: relative;
        z-index: 1;
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 50%, #1e1b4b 100%) !important;
        border-right: 1px solid rgba(255,255,255,0.06);
        box-shadow: 4px 0 24px rgba(15, 23, 42, 0.15);
    }
    section[data-testid="stSidebar"] > div {
        background: transparent !important;
    }
    section[data-testid="stSidebar"] .stMarkdown,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p {
        color: #cbd5e1 !important;
    }
    .sidebar-brand {
        font-size: 1.15rem;
        font-weight: 800;
        color: #f8fafc !important;
        margin-bottom: 0.25rem;
    }
    .sidebar-tagline {
        font-size: 0.78rem;
        color: #94a3b8 !important;
        margin-bottom: 1.25rem;
        line-height: 1.5;
    }
    .sidebar-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(148,163,184,0.35), transparent);
        margin: 1rem 0;
    }
    .tech-item {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px;
        padding: 0.65rem 0.85rem;
        margin-bottom: 0.55rem;
        font-size: 0.82rem;
        color: #e2e8f0 !important;
        line-height: 1.45;
        transition: background 0.2s ease;
    }
    .tech-item:hover {
        background: rgba(255,255,255,0.09);
    }
    .tech-item strong {
        color: #f1f5f9 !important;
        font-weight: 600;
    }
    .sidebar-footer {
        font-size: 0.72rem;
        color: #64748b !important;
        margin-top: 1.5rem;
        padding-top: 0.75rem;
        border-top: 1px solid rgba(148,163,184,0.2);
    }

    /* ── Selectbox & kontroller ── */
    div[data-testid="stSelectbox"] label {
        font-weight: 600 !important;
        color: var(--slate-700) !important;
        font-size: 0.9rem !important;
    }
    div[data-testid="stSelectbox"] > div > div {
        border-radius: 12px !important;
        border-color: #e2e8f0 !important;
        background: var(--bg-card) !important;
    }

    /* ── Sohbet baloncukları ── */
    [data-testid="stChatMessage"] {
        background: transparent !important;
        border: none !important;
        padding: 0.35rem 0 !important;
    }

    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        flex-direction: row-reverse;
    }

    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) [data-testid="stChatMessageContent"] {
        background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%) !important;
        color: #ffffff !important;
        border-radius: 24px 24px 6px 24px !important;
        padding: 0.85rem 1.15rem !important;
        margin-left: 2rem !important;
        margin-right: 0 !important;
        box-shadow: 0 8px 20px -6px rgba(79, 70, 229, 0.45) !important;
        border: none !important;
    }

    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) [data-testid="stChatMessageContent"] p,
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) [data-testid="stChatMessageContent"] strong {
        color: #ffffff !important;
    }

    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) [data-testid="stChatMessageContent"] {
        background: #ffffff !important;
        border-radius: 24px 24px 24px 6px !important;
        padding: 0.85rem 1.15rem !important;
        margin-right: 2rem !important;
        box-shadow: 0 4px 24px -4px rgba(15, 23, 42, 0.12),
                    0 2px 8px -2px rgba(15, 23, 42, 0.06) !important;
        border: 1px solid #f1f5f9 !important;
    }

    /* ── AI cevap kutusu ── */
    .cevap-kutusu {
        background: transparent;
        border: none;
        padding: 0;
        line-height: 1.7;
        color: #1e293b;
        font-size: 0.95rem;
    }

    /* ── Acil uyarı — glowing ── */
    @keyframes acil-pulse {
        0%, 100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.45), 0 8px 32px -4px rgba(220, 38, 38, 0.35); }
        50% { box-shadow: 0 0 0 8px rgba(239, 68, 68, 0.12), 0 12px 40px -4px rgba(220, 38, 38, 0.5); }
    }
    .acil-kutu {
        background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
        border: 3px solid #dc2626;
        border-radius: 16px;
        padding: 1.1rem 1.25rem;
        color: #991b1b;
        font-weight: 700;
        margin-bottom: 1rem;
        font-size: 1rem;
        animation: acil-pulse 2s ease-in-out infinite;
        display: flex;
        align-items: flex-start;
        gap: 0.75rem;
        line-height: 1.5;
    }
    .acil-kutu-icon {
        font-size: 1.6rem;
        flex-shrink: 0;
        line-height: 1;
    }
    .acil-kutu-text {
        flex: 1;
    }

    /* ── Yasal uyarı ── */
    .yasal-kutu {
        background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%);
        border-left: 4px solid #f59e0b;
        border-radius: 12px;
        padding: 0.8rem 1rem;
        color: #78350f;
        font-size: 0.84rem;
        margin-top: 1rem;
        line-height: 1.55;
        box-shadow: 0 2px 8px -2px rgba(245, 158, 11, 0.15);
    }

    /* ── Expander & buton ── */
    div[data-testid="stExpander"] {
        background: #ffffff;
        border-radius: 14px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 2px 8px -2px rgba(15,23,42,0.06);
    }
    div[data-testid="stExpander"] summary {
        font-weight: 600;
        color: var(--slate-700);
    }
    div[data-testid="stExpander"] .streamlit-expanderContent,
    div[data-testid="stExpander"] [data-testid="stExpanderDetails"],
    div[data-testid="stExpander"] [data-testid="stMarkdownContainer"],
    div[data-testid="stExpander"] [data-testid="stMarkdownContainer"] p,
    div[data-testid="stExpander"] .streamlit-expanderContent p {
        color: #1f2937 !important;
    }
    [data-testid="stAlert"],
    [data-testid="stAlert"] p,
    div[data-baseweb="notification"] {
        color: #1f2937 !important;
    }

    .stButton > button {
        background: linear-gradient(135deg, #6366f1, #4f46e5) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        padding: 0.6rem 1.2rem !important;
        box-shadow: 0 4px 14px -3px rgba(79, 70, 229, 0.4) !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 20px -4px rgba(79, 70, 229, 0.55) !important;
    }

    /* ── Chat input ── */
    [data-testid="stChatInput"] textarea {
        border-radius: 16px !important;
        border: 2px solid #e2e8f0 !important;
        background: #ffffff !important;
        box-shadow: 0 4px 16px -4px rgba(15,23,42,0.08) !important;
        color: #1f2937 !important;
        caret-color: #1f2937 !important;
        -webkit-text-fill-color: #1f2937 !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: #6b7280 !important;
        opacity: 1 !important;
        -webkit-text-fill-color: #6b7280 !important;
    }
    [data-testid="stChatInput"] textarea:focus {
        border-color: #6366f1 !important;
        box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.15) !important;
        color: #1f2937 !important;
        -webkit-text-fill-color: #1f2937 !important;
    }

    @media (max-width: 768px) {
        .hero-title { font-size: 1.45rem; }
        .hero-banner { padding: 1.5rem 1.25rem; }
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) [data-testid="stChatMessageContent"],
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) [data-testid="stChatMessageContent"] {
            margin-left: 0.5rem !important;
            margin-right: 0.5rem !important;
        }
    }
</style>
"""


def sidebar_icerik() -> None:
    """Sol menü — teknoloji ve proje bilgisi (yalnızca görsel)."""
    st.markdown(
        '<p class="sidebar-brand">🐾 RAG Veteriner</p>'
        '<p class="sidebar-tagline">Akademik kaynak destekli<br>karar destek asistanı</p>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)
    st.markdown("**🧭 Sistem Mimarisi**")
    st.markdown(
        '<div class="tech-item">✨ <strong>Streamlit</strong> — Modern web arayüzü</div>'
        '<div class="tech-item">🧠 <strong>LangChain</strong> — LLM orkestrasyonu</div>'
        '<div class="tech-item">🔍 <strong>ChromaDB</strong> — Vektör veri tabanı</div>'
        '<div class="tech-item">⚡ <strong>Gemini 2.5 Flash</strong> — Sohbet modeli</div>'
        '<div class="tech-item">📐 <strong>Gemini Embedding</strong> — Anlamsal arama</div>'
        '<div class="tech-item">🛡️ <strong>Güvenlik Duvarı</strong> — Acil durum filtresi</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sidebar-footer">Bitirme Projesi · RAG Mimarisi<br>'
        "Sağlık / Tarım Senaryosu</p>",
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="RAG motoru yükleniyor...")
def rag_bilesenlerini_yukle():
    """Vektör veritabanı ve LLM'i bir kez yükler."""
    api_key = api_anahtari_yukle()
    vectorstore = vektor_veritabani_yukle(api_key)
    llm = llm_olustur(api_key)
    return vectorstore, llm


def soru_olustur(hayvan_turu: str, sikayet: str) -> str:
    """Hayvan türü ve şikayeti RAG için tek soruya dönüştürür."""
    return (
        f"Hayvan türü: {hayvan_turu}.\n"
        f"Semptomlar ve şikayetler: {sikayet}\n"
        "Lütfen yalnızca veterinerlik dokümanlarındaki bilgilere göre değerlendir."
    )


def acil_uyari_goster(metin: str) -> None:
    """Kırmızı acil müdahale uyarısını gösterir."""
    guvenli_metin = html.escape(metin)
    st.markdown(
        f'<div class="acil-kutu">'
        f'<span class="acil-kutu-icon">🚨</span>'
        f'<span class="acil-kutu-text">{guvenli_metin}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )


def yasal_uyari_goster(metin: str) -> None:
    """Yasal bilgilendirme kutusunu gösterir."""
    guvenli_metin = html.escape(metin)
    st.markdown(
        f'<div class="yasal-kutu">⚖️ {guvenli_metin}</div>',
        unsafe_allow_html=True,
    )


def cevap_goster(guvenlik_sonucu) -> None:
    """Model cevabı, acil ve yasal uyarıları sırayla gösterir."""
    if guvenlik_sonucu.acil_uyari_gerekli and guvenlik_sonucu.acil_uyari_metni:
        acil_uyari_goster(guvenlik_sonucu.acil_uyari_metni)

    guvenli_metin = html.escape(guvenlik_sonucu.ham_yanit).replace("\n", "<br>")
    st.markdown(
        f'<div class="cevap-kutusu">{guvenli_metin}</div>',
        unsafe_allow_html=True,
    )

    yasal_uyari_goster(guvenlik_sonucu.yasal_uyari_metni)


def banner_goster() -> None:
    """Gradient başlık alanı."""
    st.markdown(
        f'<div class="hero-banner">'
        f'<span class="hero-badge">🧬 RAG · Hibrit AI · Güvenlik Duvarı</span>'
        f'<p class="hero-title">🐾 {html.escape(PROJE_ADI)}</p>'
        f'<p class="hero-subtitle">Veterinerlik yayınlarına dayalı akıllı karar destek sistemi — '
        f"semptomunuzu yazın, bilimsel yanıt alın.</p>"
        f"</div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Hayvan Sağlığı RAG",
        page_icon="🐾",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(MOBIL_CSS, unsafe_allow_html=True)

    with st.sidebar:
        sidebar_icerik()

    banner_goster()

    hayvan_turu = st.selectbox(
        "Hangi hayvan türü?",
        options=HAYVAN_TURLERI,
        index=0,
        help="Değerlendirme bu türe göre yapılır.",
    )

    if "mesajlar" not in st.session_state:
        st.session_state.mesajlar = []

    for mesaj in st.session_state.mesajlar:
        with st.chat_message(mesaj["rol"]):
            if mesaj["rol"] == "assistant" and "guvenlik" in mesaj:
                cevap_goster(mesaj["guvenlik"])
            else:
                st.markdown(mesaj["icerik"])

    sikayet = st.chat_input("Semptomlarınızı veya sorunuzu yazın...")

    if sikayet:
        soru = soru_olustur(hayvan_turu, sikayet)
        st.session_state.mesajlar.append({"rol": "user", "icerik": sikayet})

        with st.chat_message("user"):
            st.markdown(f"**{hayvan_turu}** — {sikayet}")

        with st.chat_message("assistant"):
            try:
                vectorstore, llm = rag_bilesenlerini_yukle()
                with st.spinner("Dokümanlar taranıyor, yanıt hazırlanıyor..."):
                    ham_cevap = rag_cevapla(soru, vectorstore, llm)
                guvenlik_sonucu = yaniti_guvenlik_katmanindan_gecir(ham_cevap)
                cevap_goster(guvenlik_sonucu)
                st.session_state.mesajlar.append(
                    {
                        "rol": "assistant",
                        "icerik": ham_cevap,
                        "guvenlik": guvenlik_sonucu,
                    }
                )
            except FileNotFoundError:
                st.error(
                    "Vektör veritabanı bulunamadı. Önce `python veri_yukleyici.py` "
                    "komutunu çalıştırın."
                )
            except EnvironmentError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Bir hata oluştu: {exc}")

    with st.expander("📖 Nasıl kullanılır?"):
        st.markdown(
            "1. Hayvan türünü seçin.\n"
            "2. Semptomları veya sorunuzu yazıp gönderin.\n"
            "3. Yanıt yalnızca yüklenen veterinerlik PDF'lerine dayanır.\n"
            "4. Kritik durumlarda kırmızı acil uyarı görüntülenir."
        )

    if st.button("🗑️ Sohbeti temizle", use_container_width=True):
        st.session_state.mesajlar = []
        st.rerun()


if __name__ == "__main__":
    main()
