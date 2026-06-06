# Kırsal ve Kentsel Alanlar İçin Hayvan Sağlığı RAG Sistemi - Master Plan

## 🎯 Proje Özeti
Bu proje, veterinerlik fakültesi yayınları (PDF'ler) üzerinden çalışan, Gemini API ve ChromaDB kullanan, Streamlit tabanlı bir RAG (Retrieval-Augmented Generation) karar destek sistemidir.

## 🛠️ Kullanılan Teknolojiler
- **Dil:** Python
- **Arayüz:** Streamlit
- **Vektör Veri Tabanı:** ChromaDB
- **LLM / Embedding:** Google Generative AI (Gemini Flash)
- **PDF İşleme:** PyMuPDF (fitz), LangChain
- **NLP / Güvenlik:** spaCy, Düzenli İfadeler (Regex)

---

## 🚀 ADIM ADIM UYGULAMA PLANI
Lütfen geliştirme yaparken her adımı sırasıyla ve bağımsız modüller (ayrı .py dosyaları) halinde kodlayın.

### ADIM 1: Altyapı ve Kurulum (TAMAMLANDI)
- Gerekli kütüphaneler `requirements.txt` ile kuruldu.

### ADIM 2: Veri İşleme ve Vektör Veri Tabanı (veri_yukleyici.py)
- `pdfler/` klasöründeki tüm PDF dosyaları PyMuPDF kullanılarak okunacak.
- Metinler temizlenecek (özel karakterler, gereksiz boşluklar silinecek).
- LangChain `RecursiveCharacterTextSplitter` ile anlamlı parçalara (chunk) bölünecek.
- Google Generative AI Embeddings kullanılarak vektörlere dönüştürülüp `chroma_db/` klasörüne kalıcı (persistent) olarak kaydedilecek.
- Metinlere meta veri (metadata) olarak PDF dosyasının adı eklenecek.

### ADIM 3: RAG Akışı ve LLM Entegrasyonu (rag_motoru.py)
- Kullanıcının sorusu alınacak.
- ChromaDB üzerinde bu soruya en uygun (similarity search) 3-4 döküman parçası bulunacak.
- Bulunan dökümanlar bir 'Prompt Template' (Komut Şablonu) içine yerleştirilecek.
- Şablon şu kuralları içerecek: "Sadece sana verilen dökümanlara göre cevap ver. Dökümanlarda bilgi yoksa 'Bu konuda bilgim yok' de."
- Soru ve bağlam (context), Gemini Flash API'ye gönderilip yanıt alınacak.

### ADIM 4: Akıllı Filtreleme ve Güvenlik Katmanı (guvenlik.py)
- **Tıbbi Uyarı:** Modelin yanıtında "parasetamol, zehirlenme, acil, ölümcül, kuduz" vb. kritik kelimeler geçiyorsa, yanıtın en üstüne kırmızı renkli "⚠️ ACİL MÜDAHALE UYARISI: Lütfen derhal bir veterinere başvurun!" yazısı eklenecek.
- **Yasal Uyarı:** Her yanıtın altında sistemin bir yapay zeka olduğu ve kesin tıbbi teşhis yerine geçmediği uyarısı bulunacak.

### ADIM 5: Kullanıcı Arayüzü (app.py)
- Streamlit kullanılarak sade ve mobil uyumlu bir arayüz yapılacak.
- Kullanıcıya "Hangi Hayvan Türü?" (Kedi, Köpek, Sığır, Koyun vb.) soran bir açılır menü (selectbox) sunulacak.
- Kullanıcının semptomları yazabileceği bir mesaj kutusu (chat input) olacak.
- Arka planda `rag_motoru.py` ve `guvenlik.py` dosyaları çağrılarak yanıt ekrana yazdırılacak.