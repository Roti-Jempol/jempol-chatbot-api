import json
import logging
from pathlib import Path
from typing import Any, List, Optional

import numpy as np

from config import (
    GEMINI_API_KEY,
    GEMINI_EMBED_MODEL,
    GEMINI_FALLBACK_MODEL,
    GEMINI_MODEL,
    IG_HANDLE,
    RAG_CHUNKS_PATH,
    RAG_INDEX_PATH,
    RAG_TIMEOUT_MS,
    WA_NUMBER,
)

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    faiss = None
    HAS_FAISS = False

try:
    from google import genai
    from google.genai import types as genai_types
    HAS_GENAI = True
except ImportError:
    genai = None
    genai_types = None
    HAS_GENAI = False

logger = logging.getLogger("jempol-chatbot-api.rag")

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


class RagEngine:
    def __init__(self) -> None:
        self.client: Any = None
        self.index: Any = None
        self.chunks: List[str] = []
        self.ready: bool = False
        self.mode: str = "template-only"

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

    def _embed_texts(self, texts: List[str]) -> Optional[np.ndarray]:
        if not self.client:
            return None
        for model_name in [GEMINI_EMBED_MODEL, "gemini-embedding-001"]:
            try:
                resp = self.client.models.embed_content(model=model_name, contents=texts)
                vectors = np.array([e.values for e in resp.embeddings], dtype="float32")
                norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                norms = np.where(norms == 0, 1.0, norms)
                return vectors / norms
            except Exception as exc:
                logger.warning("Embedding gagal (%s): %s", model_name, exc)
        return None

    def initialize(
        self,
        produk_list: List[dict],
        populer_data: dict,
        info_toko: dict,
        index_path: Path = RAG_INDEX_PATH,
        chunks_path: Path = RAG_CHUNKS_PATH,
    ) -> None:
        self.chunks = self.build_chunks(produk_list, populer_data, info_toko)

        if not GEMINI_API_KEY or not HAS_GENAI:
            self.ready = False
            self.mode = "template-only"
            return

        try:
            self.client = genai.Client(api_key=GEMINI_API_KEY)
        except Exception as exc:
            logger.warning("Gagal init Gemini client: %s", exc)
            self.ready = False
            self.mode = "template-only"
            return

        if not HAS_FAISS:
            self.ready = True
            self.mode = "gemini-direct"
            return

        if index_path.exists() and chunks_path.exists():
            try:
                cached = json.loads(chunks_path.read_text(encoding="utf-8"))
                if cached == self.chunks:
                    self.index = faiss.read_index(str(index_path))
                    self.ready = True
                    self.mode = "faiss+gemini (cached)"
                    return
            except Exception as exc:
                logger.warning("Cache FAISS gagal dimuat: %s", exc)

        vectors = self._embed_texts(self.chunks)
        if vectors is not None and len(vectors) == len(self.chunks):
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
            self.index = index
            self.ready = True
            self.mode = "faiss+gemini"
            try:
                faiss.write_index(index, str(index_path))
                chunks_path.write_text(json.dumps(self.chunks, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception as exc:
                logger.warning("Gagal simpan cache FAISS: %s", exc)
        else:
            self.ready = True
            self.mode = "gemini-context-fallback"

    def retrieve(self, query: str, top_k: int = 4) -> List[str]:
        if not self.index or not self.client:
            return self.chunks[:top_k]
        q_vec = self._embed_texts([query])
        if q_vec is None:
            return self.chunks[:top_k]
        _, indices = self.index.search(q_vec, min(top_k, len(self.chunks)))
        return [self.chunks[i] for i in indices[0] if 0 <= i < len(self.chunks)]

    def generate(self, user_message: str, structured_context: str) -> Optional[str]:
        if not self.client or not self.ready:
            return None

        retrieved = self.retrieve(user_message, top_k=4)
        context_block = structured_context.strip()
        if retrieved:
            context_block += "\n\nREFERENSI KNOWLEDGE BASE (FAISS):\n- " + "\n- ".join(retrieved)

        prompt = (
            f"KONTEKS FAKTA JEMPOL BAKERY:\n{context_block}\n\n"
            f"PERTANYAAN PELANGGAN:\n{user_message}\n\n"
            "JAWABAN ASISTEN:"
        )

        config = None
        if genai_types is not None:
            config = genai_types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.2,
                max_output_tokens=220,
                http_options={"timeout": RAG_TIMEOUT_MS},
            )

        for model_name in [GEMINI_MODEL, GEMINI_FALLBACK_MODEL]:
            try:
                resp = self.client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
                text = (resp.text or "").strip()
                if text:
                    return text
            except Exception as exc:
                logger.warning("Gemini generate gagal (%s): %s", model_name, exc)
        return None
