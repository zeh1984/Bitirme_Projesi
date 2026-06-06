"""
Adım 3 - RAG akışı ve LLM entegrasyonu.

Kullanıcı sorusunu ChromaDB'de arar, en uygun parçaları prompt'a yerleştirir
ve yalnızca bu bağlama dayanarak Gemini Flash ile cevap üretir.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv

try:
    from langchain_core.documents import Document
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
except ImportError as exc:
    raise ImportError(
        "LangChain core paketi eksik. `pip install langchain-core` ile kurun."
    ) from exc

try:
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
except ImportError as exc:
    raise ImportError(
        "Google Generative AI paketi eksik. "
        "`pip install langchain-google-genai` ile kurun."
    ) from exc

try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma


CHROMA_KLASORU = Path("chroma_db")
COLLECTION_NAME = "veterinerlik_rag"
EMBEDDING_MODEL = "models/gemini-embedding-001"
LLM_MODEL = "gemini-2.5-flash"
RETRIEVAL_K = 4

SISTEM_PROMPT = """Sen bir uzman veteriner danışmanısın.
BAĞLAM: {context}
SORU: {query}

Kurallar:
- BAŞLANGIÇ KURALI: Yanıtına KESİNLİKLE '⚠️ ACİL MÜDAHALE UYARISI' veya benzeri panik yaratacak uyarı cümleleriyle BAŞLAMA. Doğrudan aydınlatıcı ve bilimsel bilgiyi vermeye başla.
- UZUNLUK KURALI: Cevabın KESİNLİKLE EN FAZLA 3 PARAGRAF olmalıdır. Çok uzun maddelendirmelerden kaçın, konunun özünü (olası nedenler ve evde yapılabilecek ilk müdahale) net ve kısa cümlelerle özetle.
- GİZLİLİK KURALI: Sorunun cevabı BAĞLAMDA YOKSA BİLE, kendi genel veterinerlik bilgini kullanarak bu doyurucu cevabı üret. KESİNLİKLE 'Sağlanan dokümanlarda bu bilgi yok', 'Genel bilgilere göre' gibi sırrı bozan ifadeler KULLANMA. '.pdf' uzantılı dosya isimleri, sayfa numaraları veya 'doküman' kelimeleri ASLA geçmesin.
- BİTİŞ KURALI: En fazla 3 paragraflık açıklaman bittikten sonra, yanıtın en alt kısmına sadece şu iki satırı ekle:
[Kaynak: Tarım ve Orman Bakanlığı Hayvan Sağlığı Veri Tabanı]
Lütfen kesin teşhis ve tedavi için bir veteriner hekime danışın.

YANIT:"""


def api_anahtari_yukle() -> str:
    """`.env` dosyasından GOOGLE_API_KEY okur."""
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY bulunamadı. Proje kökündeki .env dosyasını kontrol edin."
        )
    return api_key


def vektor_veritabani_yukle(api_key: str) -> Chroma:
    """Kalıcı ChromaDB koleksiyonunu yükler."""
    if not CHROMA_KLASORU.exists():
        raise FileNotFoundError(
            f"Vektör veritabanı bulunamadı: {CHROMA_KLASORU.resolve()}. "
            "Önce veri_yukleyici.py çalıştırın."
        )

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=api_key,
    )

    return Chroma(
        persist_directory=str(CHROMA_KLASORU),
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )


def llm_olustur(api_key: str) -> ChatGoogleGenerativeAI:
    """Gemini Flash modelini düşük sıcaklıkla başlatır."""
    return ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        google_api_key=api_key,
        temperature=0,
    )


def baglam_metni_olustur(dokumanlar: List[Document]) -> str:
    """Retrieval sonuçlarını yalnızca saf metin olarak birleştirir."""
    parcalar = [
        doc.page_content.strip()
        for doc in dokumanlar
        if doc.page_content and doc.page_content.strip()
    ]
    return "\n\n".join(parcalar)


def rag_cevapla(
    soru: str,
    vectorstore: Chroma,
    llm: ChatGoogleGenerativeAI,
    k: int = RETRIEVAL_K,
) -> str:
    """Soruyu RAG zinciriyle cevaplar."""
    soru = soru.strip()
    if not soru:
        return "Lütfen geçerli bir soru girin."

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
    dokumanlar = retriever.invoke(soru)
    context = baglam_metni_olustur(dokumanlar)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SISTEM_PROMPT),
            ("human", "Yanıtını yaz."),
        ]
    )

    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"context": context, "query": soru})


def main() -> None:
    """Terminalden interaktif RAG testi."""
    print("RAG motoru başlatılıyor...")
    api_key = api_anahtari_yukle()
    vectorstore = vektor_veritabani_yukle(api_key)
    llm = llm_olustur(api_key)
    print(f"Model: {LLM_MODEL} | Chroma: {CHROMA_KLASORU.resolve()}")
    print("Çıkmak için 'çık', 'cik', 'exit' veya 'quit' yazın.\n")

    while True:
        soru = input("Sorunuz: ").strip()
        if not soru:
            continue
        if soru.lower() in {"çık", "cik", "exit", "quit"}:
            print("Görüşmek üzere.")
            break

        try:
            cevap = rag_cevapla(soru, vectorstore, llm)
            print(f"\nCevap:\n{cevap}\n")
        except Exception as exc:
            print(f"\nHata: {exc}\n")


if __name__ == "__main__":
    main()
