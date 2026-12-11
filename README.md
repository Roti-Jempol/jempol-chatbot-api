# Jempol Bakery AI Chatbot API (Vercel Serverless Lite)

REST API FastAPI ringan (~15–20 MB bundle) untuk chatbot pelanggan **UMKM Jempol Bakery (Samarinda)** — Capstone Asah 2026 (Tim A26-CS083).

## Fitur Utama
- **Intent Classification (Pure Python)**: Inference TF-IDF word+char + Logistic Regression langsung dari `intent_model_lite.json.gz` (~108 KB) tanpa `scikit-learn`/`numpy`/`scipy`.
- **Catalog & Guardrails**: Lookup produk dari `produk.csv` (stdlib `csv` + `difflib`), rekomendasi budget + best seller, info 5 lokasi resmi, serta guardrail stok real-time, data internal, dan kompetitor.
- **RAG (`Supabase pgvector` + `kb_vectors.json` + Gemini REST API)**: Embedding `gemini-embedding-001` (768 dim) melalui `httpx`, retrieval via RPC Supabase `match_kb_chunks` dengan fallback otomatis ke `kb_vectors.json` lokal dan template.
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

## Deploy (Vercel Serverless)
- Root directory: `chatbot`
- Konfigurasi fungsi di `vercel.json` (`app.py`, `maxDuration: 15`).
- Set environment variables: `SERVICE_SECRET`, dan opsional `GEMINI_API_KEY`, `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY` (atau `SUPABASE_ANON_KEY`).
