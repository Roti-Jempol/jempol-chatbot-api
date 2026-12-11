"""
REST API Chatbot AI — UMKM Jempol Bakery (Samarinda)
Capstone Asah 2026 (Tim A26-CS083)
"""

from __future__ import annotations

import hmac
import logging
import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from config import (
    DEFAULT_THRESHOLD,
    IG_HANDLE,
    INFO_TOKO_PATH,
    KB_VECTORS_PATH,
    MODEL_INFO_PATH,
    MODEL_PATH,
    POPULER_PATH,
    PRODUK_PATH,
    SERVICE_SECRET,
    STATIC_REPLIES,
    WA_NUMBER,
)
from schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    PredictIntentRequest,
    PredictIntentResponse,
    ProductItem,
)
from services.catalog import (
    CatalogService,
    RE_ALL_MENU,
    RE_DELIVERY,
    RE_INTERNAL,
    RE_KOMPETITOR,
    RE_PAYMENT,
    RE_STOK,
    format_rp,
)
from services.intent import IntentClassifier
from services.rag import RagEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)

classifier = IntentClassifier(default_threshold=DEFAULT_THRESHOLD)
catalog = CatalogService()
rag = RagEngine()
_loaded = False


def load_all() -> None:
    global _loaded
    if _loaded:
        return
    classifier.load(MODEL_PATH, MODEL_INFO_PATH)
    catalog.load(PRODUK_PATH, POPULER_PATH, INFO_TOKO_PATH)
    rag.initialize(catalog.produk_list, catalog.populer_data, catalog.info_toko, KB_VECTORS_PATH)
    _loaded = True


# Eager load for serverless environments (e.g. Vercel) where lifespan may be skipped
load_all()


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_all()
    try:
        yield
    finally:
        rag.close()


app = FastAPI(
    title="Jempol Bakery AI Chatbot API",
    description=(
        "REST API layanan chatbot pelanggan untuk UMKM Jempol Bakery (Samarinda) — "
        "Capstone Asah 2026 (A26-CS083)."
    ),
    version="2.0.0",
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def verify_secret(x_service_secret: Optional[str] = Header(default=None)) -> None:
    if not x_service_secret or not hmac.compare_digest(x_service_secret, SERVICE_SECRET):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized",
        )


@app.get("/", tags=["System"])
def root() -> dict:
    return {
        "service": "Jempol Bakery AI Chatbot API",
        "team": "Capstone Asah 2026 - A26-CS083",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/docs", include_in_schema=False)
def scalar_docs() -> HTMLResponse:
    return HTMLResponse(
        content=f"""<!doctype html>
<html>
  <head>
    <title>{app.title} - Docs</title>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
  </head>
  <body>
    <div id="app"></div>
    <script src="https://cdn.jsdelivr.net/npm/@scalar/api-reference"></script>
    <script>
      Scalar.createApiReference('#app', {{
        url: '{app.openapi_url}',
      }})
    </script>
  </body>
</html>"""
    )


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=classifier.model is not None,
        rag_ready=rag.ready,
        rag_mode=rag.mode,
    )


@app.post(
    "/predict-intent",
    response_model=PredictIntentResponse,
    dependencies=[Depends(verify_secret)],
    tags=["Intent Classification"],
)
def predict_intent(payload: PredictIntentRequest) -> PredictIntentResponse:
    try:
        intent, confidence = classifier.predict(payload.text)
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    return PredictIntentResponse(intent=intent, confidence=confidence)


@app.post(
    "/chat",
    response_model=ChatResponse,
    dependencies=[Depends(verify_secret)],
    tags=["Chatbot"],
)
def chat(payload: ChatRequest) -> ChatResponse:
    msg = payload.message

    # 1. Rule-Based Guardrails (data internal, kompetitor, stok real-time, daftar menu)
    if RE_INTERNAL.search(msg):
        return ChatResponse(
            intent="di_luar_topik",
            confidence=1.0,
            confident=True,
            reply=STATIC_REPLIES["guardrail_internal"],
            items=[],
            source="guardrail",
        )

    if RE_KOMPETITOR.search(msg):
        return ChatResponse(
            intent="di_luar_topik",
            confidence=1.0,
            confident=True,
            reply=STATIC_REPLIES["guardrail_kompetitor"],
            items=[],
            source="guardrail",
        )

    if RE_STOK.search(msg):
        matched_prods, _ = catalog.lookup_products(msg, limit=3)
        items = [ProductItem(nama=p["nama_produk"], harga=int(p["harga_jual"])) for p in matched_prods]
        price_hint = ""
        if len(matched_prods) == 1:
            p = matched_prods[0]
            price_hint = f" Sebagai info, harga {p['nama_produk']} adalah {format_rp(p['harga_jual'])}."
        reply = (
            "Untuk ketersediaan stok roti hari ini, chatbot belum bisa mengecek secara real-time ya Kak. "
            f"Silakan cek atau tanya langsung lewat Instagram {IG_HANDLE} atau WhatsApp {WA_NUMBER}.{price_hint}"
        )
        return ChatResponse(
            intent="tanya_produk",
            confidence=0.95,
            confident=True,
            reply=reply,
            items=items,
            source="guardrail",
        )

    if RE_DELIVERY.search(msg):
        reply, matched_prods = catalog.build_delivery_reply(msg)
        items = [ProductItem(nama=p["nama_produk"], harga=int(p["harga_jual"])) for p in matched_prods]
        return ChatResponse(
            intent="pemesanan",
            confidence=0.95,
            confident=True,
            reply=reply,
            items=items,
            source="guardrail",
        )

    if RE_PAYMENT.search(msg):
        return ChatResponse(
            intent="info_toko",
            confidence=0.95,
            confident=True,
            reply=catalog.build_payment_reply(),
            items=[],
            source="guardrail",
        )

    if RE_ALL_MENU.search(msg):
        reply, matched_prods, src = catalog.build_product_reply(msg, rag)
        items = [ProductItem(nama=p["nama_produk"], harga=int(p["harga_jual"])) for p in matched_prods]
        return ChatResponse(
            intent="tanya_produk",
            confidence=0.95,
            confident=True,
            reply=reply,
            items=items,
            source=src,
        )

    # 2. Prediksi Intent Model Buatan Sendiri
    try:
        intent, confidence = classifier.predict(msg)
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))

    if confidence < classifier.threshold:
        # Soft fallback: pesan jelas menyebut produk/varian -> tetap jawab sebagai tanya_produk
        if intent not in ("keluhan", "di_luar_topik"):
            probe, _ = catalog.lookup_products(msg, limit=1)
            if probe:
                reply, matched_prods, src = catalog.build_product_reply(msg, rag)
                items = [ProductItem(nama=p["nama_produk"], harga=int(p["harga_jual"])) for p in matched_prods]
                return ChatResponse(
                    intent="tanya_produk",
                    confidence=confidence,
                    confident=True,
                    reply=reply,
                    items=items,
                    source=src,
                )
        return ChatResponse(
            intent=intent,
            confidence=confidence,
            confident=False,
            reply=STATIC_REPLIES["fallback"],
            items=[],
            source="fallback",
        )

    # 3. Routing Berdasarkan Intent
    if intent == "tanya_produk":
        reply, matched_prods, src = catalog.build_product_reply(msg, rag)
        items = [ProductItem(nama=p["nama_produk"], harga=int(p["harga_jual"])) for p in matched_prods]
        return ChatResponse(
            intent=intent,
            confidence=confidence,
            confident=True,
            reply=reply,
            items=items,
            source=src,
        )

    if intent == "rekomendasi":
        reply, rec_prods, src = catalog.build_recommendation_reply(msg, rag)
        items = [ProductItem(nama=p["nama_produk"], harga=int(p["harga_jual"])) for p in rec_prods]
        return ChatResponse(
            intent=intent,
            confidence=confidence,
            confident=True,
            reply=reply,
            items=items,
            source=src,
        )

    if intent == "info_toko":
        reply, src = catalog.build_store_info_reply(msg, rag)
        return ChatResponse(
            intent=intent,
            confidence=confidence,
            confident=True,
            reply=reply,
            items=[],
            source=src,
        )

    if intent in ("pemesanan", "keluhan", "di_luar_topik"):
        return ChatResponse(
            intent=intent,
            confidence=confidence,
            confident=True,
            reply=STATIC_REPLIES[intent],
            items=[],
            source="static",
        )

    return ChatResponse(
        intent=intent,
        confidence=confidence,
        confident=False,
        reply=STATIC_REPLIES["fallback"],
        items=[],
        source="fallback",
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "7860"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
