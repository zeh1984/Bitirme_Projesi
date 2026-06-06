"""
Adım 2 - Veri işleme ve vektör veri tabanı hazırlama modülü.

Bu modül:
1) pdfler/ klasöründeki PDF dosyalarını okur,
2) metinleri temizler,
3) metinleri anlamlı parçalara böler,
4) Gemini embedding ile vektörleştirir,
5) chroma_db/ klasörüne kalıcı olarak kaydeder.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import List

from dotenv import load_dotenv

try:
    import fitz  # PyMuPDF
except ImportError as exc:
    raise ImportError(
        "PyMuPDF paketi eksik. `pip install pymupdf` ile kurun."
    ) from exc

try:
    from langchain_core.documents import Document
except ImportError:  # Eski sürüm uyumluluğu
    from langchain.docstore.document import Document

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:  # Eski sürüm uyumluluğu
    from langchain.text_splitter import RecursiveCharacterTextSplitter

try:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
except ImportError as exc:
    raise ImportError(
        "Google Generative AI embedding paketi eksik. "
        "`pip install langchain-google-genai` ile kurun."
    ) from exc

try:
    from langchain_chroma import Chroma
except ImportError:  # Eski sürüm uyumluluğu
    from langchain_community.vectorstores import Chroma


PDF_KLASORU = Path("pdfler")
CHROMA_KLASORU = Path("chroma_db")
EMBEDDING_MODEL = "models/gemini-embedding-001"
BATCH_BOYUTU = 15
BATCH_BEKLEME_SANIYE = 10


def metin_temizle(metin: str) -> str:
    """Özel karakterleri ve gereksiz boşlukları temizler."""
    metin = metin.replace("\x00", " ")
    metin = re.sub(r"[^\w\s.,;:!?()\-\u00C0-\u024F]", " ", metin)
    metin = re.sub(r"\s+", " ", metin)
    return metin.strip()


def pdflerden_dokuman_uret(pdf_klasoru: Path) -> List[Document]:
    """PDF dosyalarını okuyup temizlenmiş LangChain Document listesi döndürür."""
    if not pdf_klasoru.exists():
        raise FileNotFoundError(f"PDF klasoru bulunamadi: {pdf_klasoru.resolve()}")

    pdf_dosyalari = sorted(pdf_klasoru.glob("*.pdf"))
    if not pdf_dosyalari:
        raise FileNotFoundError(f"{pdf_klasoru.resolve()} icinde PDF dosyasi bulunamadi.")

    dokumanlar: List[Document] = []
    for pdf_yolu in pdf_dosyalari:
        with fitz.open(pdf_yolu) as pdf:
            for sayfa_no, sayfa in enumerate(pdf, start=1):
                ham_metin = sayfa.get_text("text")
                temiz_metin = metin_temizle(ham_metin)
                if not temiz_metin:
                    continue
                dokumanlar.append(
                    Document(
                        page_content=temiz_metin,
                        metadata={
                            "source": pdf_yolu.name,
                            "page": sayfa_no,
                        },
                    )
                )
    return dokumanlar


def dokumanlari_parcala(dokumanlar: List[Document]) -> List[Document]:
    """Document listesini anlamlı chunk'lara ayırır."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(dokumanlar)


def api_anahtari_yukle() -> str:
    """`.env` dosyasından GOOGLE_API_KEY okur."""
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY bulunamadı. Proje kökündeki .env dosyasını kontrol edin."
        )
    return api_key


def chromaya_kaydet(parcalar: List[Document], chroma_klasoru: Path) -> None:
    """Chunk'ları embedding'e çevirip ChromaDB'ye kalıcı kaydeder."""
    api_key = api_anahtari_yukle()

    chroma_klasoru.mkdir(parents=True, exist_ok=True)

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=api_key,
    )

    toplam = len(parcalar)
    toplam_batch = (toplam + BATCH_BOYUTU - 1) // BATCH_BOYUTU
    vectorstore = None

    for i in range(0, toplam, BATCH_BOYUTU):
        batch = parcalar[i : i + BATCH_BOYUTU]
        batch_no = i // BATCH_BOYUTU + 1
        print(
            f"Batch {batch_no}/{toplam_batch}: "
            f"{len(batch)} parca embedding'e gonderiliyor..."
        )

        if vectorstore is None:
            vectorstore = Chroma.from_documents(
                documents=batch,
                embedding=embeddings,
                persist_directory=str(chroma_klasoru),
                collection_name="veterinerlik_rag",
            )
        else:
            vectorstore.add_documents(batch)

        if i + BATCH_BOYUTU < toplam:
            print(f"API limiti icin {BATCH_BEKLEME_SANIYE} saniye bekleniyor...")
            time.sleep(BATCH_BEKLEME_SANIYE)


def main() -> None:
    """Veri işleme + vektörleştirme sürecini başlatır."""
    print("PDF dosyalari okunuyor...")
    dokumanlar = pdflerden_dokuman_uret(PDF_KLASORU)
    print(f"Okunan temiz dokuman sayisi: {len(dokumanlar)}")

    print("Dokumanlar chunk'lara ayriliyor...")
    parcalar = dokumanlari_parcala(dokumanlar)
    print(f"Toplam chunk sayisi: {len(parcalar)}")

    print("Embedding olusturuluyor ve ChromaDB'ye kaydediliyor...")
    chromaya_kaydet(parcalar, CHROMA_KLASORU)
    print(f"Tamamlandi. Kalici veritabani klasoru: {CHROMA_KLASORU.resolve()}")


if __name__ == "__main__":
    main()
