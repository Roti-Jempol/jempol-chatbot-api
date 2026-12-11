from typing import Any, List
from pydantic import BaseModel, Field, field_validator, model_validator


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])
    model_loaded: bool = Field(..., examples=[True])
    rag_ready: bool = Field(..., examples=[True])
    rag_mode: str = Field(..., examples=["supabase-pgvector+gemini"])


class PredictIntentRequest(BaseModel):
    text: str = Field(
        ...,
        description="Teks pertanyaan pelanggan (1–500 karakter).",
        examples=["hrg roti coklat keju brp min?"],
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned or len(cleaned) > 500:
            raise ValueError("Pesan harus 1-500 karakter")
        return cleaned


class PredictIntentResponse(BaseModel):
    intent: str = Field(..., examples=["tanya_produk"])
    confidence: float = Field(..., examples=[0.96])


class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        description="Pesan dari pelanggan (1–500 karakter). Juga menerima alias field 'text'.",
        examples=["rekomen roti yg enak buat budget 20rb dong"],
    )

    @model_validator(mode="before")
    @classmethod
    def accept_text_alias(cls, data: Any) -> Any:
        if isinstance(data, dict) and "message" not in data and "text" in data:
            data = {**data, "message": data["text"]}
        return data

    @field_validator("message")
    @classmethod
    def validate_message(cls, v: str) -> str:
        if not isinstance(v, str):
            raise ValueError("Pesan harus berupa teks")
        cleaned = v.strip()
        if not cleaned or len(cleaned) > 500:
            raise ValueError("Pesan harus 1-500 karakter")
        return cleaned


class ProductItem(BaseModel):
    nama: str = Field(..., examples=["Coklat Keju"])
    harga: int = Field(..., examples=[6000])


class ChatResponse(BaseModel):
    intent: str = Field(..., examples=["rekomendasi"])
    confidence: float = Field(..., examples=[1.0])
    confident: bool = Field(..., examples=[True])
    reply: str = Field(
        ...,
        examples=[
            "Dengan budget Rp20.000, rekomendasi terlaris kami adalah Coklat Keju (Rp6.000), Kacang Coklat (Rp5.000), dan Coklat (Rp5.000)."
        ],
    )
    items: List[ProductItem] = Field(
        default_factory=list,
        examples=[[{"nama": "Coklat Keju", "harga": 6000}]],
    )
    source: str = Field(
        default="template",
        description="Asal respons: rag | template | guardrail | static | fallback",
        examples=["rag"],
    )
