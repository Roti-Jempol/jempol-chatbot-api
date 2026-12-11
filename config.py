import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "intent_model_lite.json.gz"
MODEL_INFO_PATH = BASE_DIR / "model_info.json"
PRODUK_PATH = BASE_DIR / "produk.csv"
POPULER_PATH = BASE_DIR / "populer.json"
INFO_TOKO_PATH = BASE_DIR / "info_toko.json"
KB_VECTORS_PATH = BASE_DIR / "kb_vectors.json"

SERVICE_SECRET = os.getenv("SERVICE_SECRET", "jempol-secret-dev").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
GEMINI_EMBED_DIM = int(os.getenv("GEMINI_EMBED_DIM", "768"))

SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
SUPABASE_KEY = (
    os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    or os.getenv("SUPABASE_ANON_KEY")
    or os.getenv("SUPABASE_KEY")
    or ""
).strip()
SUPABASE_RPC_NAME = os.getenv("SUPABASE_RPC_NAME", "match_kb_chunks").strip()
RAG_MATCH_THRESHOLD = float(os.getenv("RAG_MATCH_THRESHOLD", "0.35"))
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "4"))

DEFAULT_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.5"))
RAG_TIMEOUT_MS = int(os.getenv("RAG_TIMEOUT_MS", "7000"))

IG_HANDLE = "@jempolbakery.smd"
WA_NUMBER = "082323625549"

STATIC_REPLIES = {
    "pemesanan": (
        f"Untuk pemesanan roti Jempol Bakery, silakan langsung hubungi Instagram kami di {IG_HANDLE} "
        f"atau WhatsApp {WA_NUMBER}. Saat ini kami belum menyediakan layanan pesan antar, jadi pesanan "
        "bisa diambil langsung di Cabang 1 (Jl. Gunung Lingai), Cabang 2 (Jl. Mas Penghulu), "
        "Outlet/Lapak (Jl. Wijaya Kusuma), atau Mobil Jempol (depan Mall Lembuswana). "
        "Pembayaran bisa menggunakan QRIS ya!"
    ),
    "keluhan": (
        "Mohon maaf atas ketidaknyamanannya ya Kak. Keluhan Kakak sangat berarti buat kami. "
        "Supaya bisa langsung ditindaklanjuti oleh pemilik/admin Jempol Bakery, silakan sampaikan "
        f"detail kendalanya ke Instagram {IG_HANDLE} atau WhatsApp {WA_NUMBER}."
    ),
    "di_luar_topik": (
        "Maaf ya Kak, aku asisten virtual khusus Jempol Bakery Samarinda jadi hanya bisa bantu "
        "info seputar menu roti, harga, rekomendasi, pemesanan, dan lokasi toko kami. "
        "Ada menu roti yang ingin Kakak tanyakan?"
    ),
    "fallback": (
        "Maaf Kak, aku belum sepenuhnya yakin dengan maksud pertanyaannya. Untuk info lebih lengkap "
        f"dan respons langsung dari admin, silakan hubungi Instagram {IG_HANDLE} atau WhatsApp {WA_NUMBER} ya."
    ),
    "guardrail_internal": (
        "Maaf Kak, informasi terkait laporan keuangan dan data operasional internal toko bersifat rahasia "
        "sehingga tidak dapat dibagikan. Ada menu roti atau info lokasi Jempol Bakery yang bisa kubantu?"
    ),
    "guardrail_kompetitor": (
        "Maaf Kak, aku hanya bisa memberikan informasi seputar produk dan layanan resmi Jempol Bakery Samarinda, "
        "jadi tidak bisa membandingkan dengan toko lain ya. Mau dicekkan menu roti atau harga di Jempol Bakery?"
    ),
}
