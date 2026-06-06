import google.generativeai as genai
import os
from dotenv import load_dotenv

# .env dosyasındaki API anahtarını yükle
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

print("API Anahtarınızın desteklediği sohbet modelleri şunlardır:\n")
# Sadece içerik üretebilen (generateContent) modelleri listele
for m in genai.list_models():
    if 'generateContent' in m.supported_generation_methods:
        print(m.name)