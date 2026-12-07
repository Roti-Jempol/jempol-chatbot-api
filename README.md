# Jempol Bakery AI Chatbot API

REST API FastAPI untuk chatbot pelanggan **UMKM Jempol Bakery (Samarinda)** — Capstone Asah 2026 (Tim A26-CS083).

## Fitur Utama
- **Intent Classification (`scikit-learn==1.6.1`)**: TF-IDF word+char + Logistic Regression untuk 6 intent (`tanya_produk`, `rekomendasi`, `pemesanan`, `keluhan`, `info_toko`, `di_luar_topik`).
- **Catalog & Guardrails**: Fuzzy lookup (`rapidfuzz`), rekomendasi budget + best seller, info 5 lokasi resmi, serta guardrail stok real-time, data internal, dan kompetitor.
- **RAG (`faiss-cpu` + `google-genai`)**: Opsional jika `GEMINI_API_KEY` diisi, dengan fallback otomatis ke template.
- **API Docs**: Scalar UI di `/docs`.

## Endpoints
- `GET /` — Info service
- `GET /health` — Status model & RAG (`model_loaded`, `rag_ready`, `rag_mode`)
- `GET /docs` — Dokumentasi interaktif (Scalar)
- `POST /predict-intent` — Prediksi intent (wajib header `x-service-secret`)
- `POST /chat` — Chatbot pelanggan (wajib header `x-service-secret`)

## Menjalankan Lokal
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app:app --host 0.0.0.0 --port 7860
```

## Deploy (Azure Container Apps)
- Build menggunakan `Dockerfile` (port default `7860`).
- Set environment variables: `SERVICE_SECRET` dan (opsional) `GEMINI_API_KEY`.
- Aktifkan Ingress eksternal ke target port `7860`.
