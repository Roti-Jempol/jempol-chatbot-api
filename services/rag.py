import json
import logging
import math
from pathlib import Path
from typing import Any, List, Optional

import httpx

from config import (
    GEMINI_API_KEY,
    GEMINI_EMBED_DIM,
    GEMINI_EMBED_MODEL,
    GEMINI_FALLBACK_MODEL,
    GEMINI_MODEL,
    IG_HANDLE,
    KB_VECTORS_PATH,
    RAG_MATCH_THRESHOLD,
    RAG_TIMEOUT_MS,
    RAG_TOP_K,
    SUPABASE_KEY,
    SUPABASE_RPC_NAME,
    SUPABASE_URL,
    WA_NUMBER,
)

logger = logging.getLogger("jempol-chatbot-api.rag")

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

SYSTEM_PROMPT = f"""Kamu adalah asisten virtual resmi UMKM Jempol Bakery Samarinda yang ramah, singkat, jujur, dan membantu.

ATURAN WAJIB (TIDAK BOLEH DILANGGAR):
1. Jawab HANYA berdasarkan KONTEKS FAKTA yang diberikan di bawah. DILARANG mengarang harga, nama produk, alamat, jam buka, nomor rekening, promo, atau layanan yang tidak ada di konteks.
2. Semua produk Jempol Bakery bersertifikat halal, tanpa pengawet, dan memiliki daya tahan 2 hari.
3. Jempol Bakery BELUM menyediakan layanan pengiriman/pesan antar (hanya beli/ambil langsung di lokasi). Pembayaran mendukung QRIS.
4. Kamu TIDAK mengetahui stok real-time hari ini. Jika ditanya ketersediaan hari ini, arahkan ke Instagram {IG_HANDLE} atau WhatsApp {WA_NUMBER}.
5. JANGAN PERNAH menyebutkan angka omzet, jumlah penjualan mentah, sisa stok harian, atau keuangan internal.
6. JANGAN membandingkan Jempol Bakery dengan toko/merek bakery lain.
7. Gunakan bahasa Indonesia santai-sopan (sapa dengan "Kak"), ringkas (maksimal 3-4 kalimat atau poin singkat), tanpa markdown berlebihan.

CONTOH GAYA JAWABAN (FEW-SHOT):
User: harga roti coklat keju berapa ya?
Asisten: Roti Coklat Keju (kategori Roti Manis Isi) harganya Rp6.000 per pcs, Kak. Semua roti kami dibuat tanpa pengawet dan tahan hingga 2 hari.

User: ada layanan pesan antar gak min?
Asisten: Saat ini Jempol Bakery belum menyediakan layanan pengiriman atau pesan antar ya Kak. Kakak bisa memesan lewat Instagram {IG_HANDLE} atau WhatsApp {WA_NUMBER}, lalu ambil langsung di cabang/outlet kami.

User: outlet di wijaya kusuma buka jam berapa?
Asisten: Di Jln. Wijaya Kusuma (Warkop Ngopiboss) ada Lapak Jempol yang buka pagi pukul 06.30 - 08.30 WITA dan Outlet Jempol pukul 11.00 - 20.00 WITA, Kak.
"""


def _l2_normalize(vec: List[float]) -> Optional[List[float]]:
    """Return L2-normalized float list, or None if vector is empty or zero-norm."""
    if not vec:
        return None
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0.0:
        return None
    return [v / norm for v in vec]


class RagEngine:
    """Lightweight REST-based RAG using Supabase pgvector + local kb_vectors.json fallback."""

    def __init__(self) -> None:
        self.kb_vectors: List[dict[str, Any]] = []
        self.chunks: List[str] = []
        self.ready: bool = False
        self.mode: str = "template-only"
        self._use_supabase: bool = False
        self._http: Optional[httpx.Client] = None

    def _get_http(self) -> httpx.Client:
        if self._http is None or self._http.is_closed:
            timeout_sec = max(RAG_TIMEOUT_MS / 1000.0, 1.0)
            self._http = httpx.Client(timeout=httpx.Timeout(timeout_sec))
        return self._http

    def close(self) -> None:
        if self._http is not None and not self._http.is_closed:
            self._http.close()
            self._http = None

    def build_chunks(
        self,
        produk_list: List[dict],
        populer_data: dict,
        info_toko: dict,
    ) -> List[str]:
        chunks: List[str] = []
        rank_map = {
            p["id_produk"]: p
            for p in populer_data.get("produk", [])
            if "id_produk" in p
        }

        for p in produk_list:
            pop_info = rank_map.get(p["id_produk"], {})
            bestseller_tag = " (Menu Terlaris / Best Seller)" if pop_info.get("is_bestseller") else ""
            harga_str = f"Rp{int(p['harga_jual']):,}".replace(",", ".")
            chunks.append(
                f"Produk: {p['nama_produk']}{bestseller_tag}. "
                f"Kategori: {p['kategori']}. Harga: {harga_str}. "
                f"Daya tahan: {p['daya_tahan_hari']} hari, halal, dan tanpa pengawet."
            )

        top_5 = populer_data.get("top_5", [])
        if top_5:
            chunks.append(
                "Menu paling laris (best seller) di Jempol Bakery Samarinda: "
                + ", ".join(top_5)
                + ". Rentang harga semua 33 produk mulai Rp5.000 sampai Rp13.000."
            )

        for kat, names in populer_data.get("per_kategori", {}).items():
            chunks.append(f"Rekomendasi favorit kategori {kat}: {', '.join(names)}.")

        for loc in info_toko.get("lokasi", []):
            chunks.append(
                f"Lokasi {loc['nama']} ({loc['jenis']}): {loc['alamat']} ({loc['patokan']}). "
                f"Jam buka: {loc['jam_buka']}."
            )

        kontak = info_toko.get("kontak", {})
        pembayaran = info_toko.get("pembayaran", {})
        pengiriman = info_toko.get("pemesanan_dan_pengiriman", {})
        umum = info_toko.get("info_produk_umum", {})

        chunks.append(
            f"Kontak resmi Jempol Bakery Samarinda: Instagram {kontak.get('instagram', IG_HANDLE)} "
            f"(kanal utama) dan WhatsApp {kontak.get('whatsapp', WA_NUMBER)} (alternatif)."
        )
        chunks.append(f"Metode pembayaran: {pembayaran.get('catatan', 'Pembayaran dapat menggunakan QRIS.')}")
        chunks.append(f"Pemesanan dan pengiriman: {pengiriman.get('catatan_pengiriman', 'Belum ada pesan antar.')}")
        chunks.append(
            f"Info umum produk: total {umum.get('jumlah_produk', 33)} varian roti, "
            f"daya tahan {umum.get('daya_tahan_hari', 2)} hari, bersertifikat halal, dan tanpa pengawet. "
            f"{umum.get('kebijakan_stok', '')}"
        )
        return chunks

    def _load_local_vectors(self, kb_vectors_path: Path) -> List[dict[str, Any]]:
        if not kb_vectors_path.exists():
            return []
        try:
            raw = json.loads(kb_vectors_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Gagal memuat kb_vectors.json: %s", exc)
            return []

        if not isinstance(raw, list):
            return []

        valid: List[dict[str, Any]] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            content = str(item.get("content", "")).strip()
            emb = item.get("embedding")
            if not content or not isinstance(emb, list) or not emb:
                continue
            normed = _l2_normalize([float(x) for x in emb])
            if normed is None:
                continue
            valid.append({
                "id": item.get("id"),
                "category": item.get("category", ""),
                "content": content,
                "embedding": normed,
            })
        return valid

    def initialize(
        self,
        produk_list: List[dict],
        populer_data: dict,
        info_toko: dict,
        kb_vectors_path: Path = KB_VECTORS_PATH,
    ) -> None:
        self.chunks = self.build_chunks(produk_list, populer_data, info_toko)
        self.kb_vectors = self._load_local_vectors(kb_vectors_path)
        self._use_supabase = bool(SUPABASE_URL and SUPABASE_KEY)

        if not GEMINI_API_KEY:
            self.ready = False
            self.mode = "template-only"
            logger.info("RAG mode: %s (GEMINI_API_KEY tidak diset)", self.mode)
            return

        self.ready = True
        if self._use_supabase:
            self.mode = "supabase-pgvector+gemini"
        elif self.kb_vectors:
            self.mode = "local-vectors+gemini"
        else:
            self.mode = "gemini-direct"
        logger.info(
            "RAG mode: %s (local_vectors=%d)",
            self.mode,
            len(self.kb_vectors),
        )

    def _embed_query(self, text: str) -> Optional[List[float]]:
        if not GEMINI_API_KEY:
            return None

        url = f"{GEMINI_API_BASE}/{GEMINI_EMBED_MODEL}:embedContent"
        payload = {
            "model": f"models/{GEMINI_EMBED_MODEL}",
            "content": {"parts": [{"text": text}]},
            "outputDimensionality": GEMINI_EMBED_DIM,
        }
        try:
            resp = self._get_http().post(
                url,
                headers={"x-goog-api-key": GEMINI_API_KEY},
                json=payload,
            )
            if resp.is_error:
                logger.warning(
                    "Gemini embedContent HTTP %d (%s): %s",
                    resp.status_code,
                    GEMINI_EMBED_MODEL,
                    resp.text[:300],
                )
                return None
            values = resp.json().get("embedding", {}).get("values")
            if not isinstance(values, list):
                return None
            return _l2_normalize([float(x) for x in values])
        except Exception as exc:
            logger.warning("Gemini embedContent gagal (%s): %s", GEMINI_EMBED_MODEL, exc)
            return None

    def _retrieve_supabase(self, q_vec: List[float], top_k: int) -> Optional[List[str]]:
        if not self._use_supabase:
            return None

        url = f"{SUPABASE_URL}/rest/v1/rpc/{SUPABASE_RPC_NAME}"
        headers = {
            "apikey": SUPABASE_KEY,
            "Authorization": f"Bearer {SUPABASE_KEY}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "query_embedding": q_vec,
            "match_threshold": RAG_MATCH_THRESHOLD,
            "match_count": top_k,
        }

        try:
            http = self._get_http()
            resp = http.post(url, headers=headers, json=payload)

            # Fallback if RPC signature omits match_threshold
            if resp.status_code == 404:
                resp = http.post(
                    url,
                    headers=headers,
                    json={"query_embedding": q_vec, "match_count": top_k},
                )

            # Fallback if PostgREST expects pgvector string literal
            if resp.status_code == 400:
                resp = http.post(
                    url,
                    headers=headers,
                    json={**payload, "query_embedding": json.dumps(q_vec)},
                )

            resp.raise_for_status()
            rows = resp.json()
            if not isinstance(rows, list):
                return None
            return [str(r["content"]).strip() for r in rows if isinstance(r, dict) and r.get("content")]
        except Exception as exc:
            logger.warning("Supabase RPC %s gagal, fallback ke vektor lokal: %s", SUPABASE_RPC_NAME, exc)
            return None

    def _retrieve_local(self, q_vec: List[float], top_k: int) -> List[str]:
        if not self.kb_vectors:
            return self.chunks[:top_k]

        dim = len(q_vec)
        scored: list[tuple[float, str]] = []
        for item in self.kb_vectors:
            emb = item["embedding"]
            if len(emb) != dim:
                continue
            score = sum(a * b for a, b in zip(q_vec, emb))
            scored.append((score, item["content"]))

        if not scored:
            return self.chunks[:top_k]

        scored.sort(key=lambda pair: pair[0], reverse=True)
        above_threshold = [content for score, content in scored if score >= RAG_MATCH_THRESHOLD]
        if above_threshold:
            return above_threshold[:top_k]
        return [content for _, content in scored[:top_k]]

    def retrieve(self, query: str, top_k: int = RAG_TOP_K) -> List[str]:
        q_vec = self._embed_query(query)
        if q_vec is None:
            return self.chunks[:top_k]

        if self._use_supabase:
            supa_chunks = self._retrieve_supabase(q_vec, top_k)
            if supa_chunks is not None:
                return supa_chunks if supa_chunks else self._retrieve_local(q_vec, top_k)

        if self.kb_vectors:
            return self._retrieve_local(q_vec, top_k)

        return self.chunks[:top_k]

    def generate(self, user_message: str, structured_context: str) -> Optional[str]:
        if not GEMINI_API_KEY or not self.ready:
            return None

        retrieved = self.retrieve(user_message, top_k=RAG_TOP_K)
        context_block = structured_context.strip()
        if retrieved:
            context_block += "\n\nREFERENSI KNOWLEDGE BASE:\n- " + "\n- ".join(retrieved)

        prompt = (
            f"KONTEKS FAKTA JEMPOL BAKERY:\n{context_block}\n\n"
            f"PERTANYAAN PELANGGAN:\n{user_message}\n\n"
            "JAWABAN ASISTEN:"
        )

        models_to_try = list(
            dict.fromkeys(
                m
                for m in (
                    GEMINI_MODEL,
                    GEMINI_FALLBACK_MODEL,
                    "gemini-3.1-flash-lite",
                    "gemini-3.5-flash-lite",
                    "gemini-flash-lite-latest",
                )
                if m
            )
        )
        http = self._get_http()
        for model_name in models_to_try:
            gen_cfg: dict[str, Any] = {
                "temperature": 0.2,
                "maxOutputTokens": 600,
            }
            if "gemini-2.5" in model_name:
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}

            body = {
                "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": gen_cfg,
            }
            try:
                resp = http.post(
                    f"{GEMINI_API_BASE}/{model_name}:generateContent",
                    headers={"x-goog-api-key": GEMINI_API_KEY},
                    json=body,
                )
                if resp.is_error:
                    logger.warning(
                        "Gemini generate HTTP %d (%s): %s",
                        resp.status_code,
                        model_name,
                        resp.text[:300],
                    )
                    continue
                data = resp.json()
                candidates = data.get("candidates") or []
                if not candidates:
                    logger.warning("Gemini generate tanpa candidates (%s): %s", model_name, str(data)[:300])
                    continue
                cand = candidates[0]
                parts = cand.get("content", {}).get("parts") or []
                text = "".join(
                    str(p.get("text", ""))
                    for p in parts
                    if isinstance(p, dict) and not p.get("thought")
                ).strip()
                if text:
                    return text
                logger.warning(
                    "Gemini generate respons kosong (%s, finishReason=%s): %s",
                    model_name,
                    cand.get("finishReason"),
                    str(cand)[:300],
                )
            except Exception as exc:
                logger.warning("Gemini generate gagal (%s): %s", model_name, exc)
        return None
