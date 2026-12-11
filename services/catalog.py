import csv
import difflib
import json
import logging
import re
from pathlib import Path
from typing import List, Optional

from config import IG_HANDLE, WA_NUMBER
from services.intent import preprocess
from services.rag import RagEngine

logger = logging.getLogger("jempol-chatbot-api.catalog")

# Guardrail & pattern
RE_INTERNAL = re.compile(
    r"\b(omzet|omset|laba|profit|keuangan|modal|pendapatan|pemasukan|pengeluaran|"
    r"sisa harian|laporan penjualan|transaksi harian|gaji|hpp)\b",
    re.IGNORECASE,
)
RE_KOMPETITOR = re.compile(
    r"\b(holland bakery|breadtalk|roti\s*o|rotiboy|sari roti|mako|tous les jours|"
    r"toko sebelah|bakery lain|kompetitor)\b",
    re.IGNORECASE,
)
RE_STOK = re.compile(
    r"\b(ready|stok|stock|sisa|masih ada|tinggal berapa|habis|kosong)\b",
    re.IGNORECASE,
)
RE_DELIVERY = re.compile(
    r"\b(delivery|deliv|antar|anter|diantar|dianter|ngantar|nganter|kirim|dikirim|ongkir|"
    r"gofood|grabfood|shopeefood|cod)\b",
    re.IGNORECASE,
)
RE_PAYMENT = re.compile(
    r"\b(bayar\w*|pembayaran|qris|transfer|tunai|cash|cashless|ovo|gopay|shopeepay)\b",
    re.IGNORECASE,
)
RE_ALL_MENU = re.compile(
    r"\b(daftar menu|semua menu|menu lengkap|jual apa aja|jual apa saja|"
    r"varian roti|apa saja menunya|ada menu apa)\b",
    re.IGNORECASE,
)

PRODUCT_ALIASES = {
    "cokju": "Slice Sisir Cokju",
    "roti boy": "Boy",
    "ayam suir": "Roti Goreng Ayamsuir",
    "ayam suwir": "Roti Goreng Ayamsuir",
    "cum cum": "CumCum Fla",
    "dancow": "Cream Susu Dancow",
    "mocca": "Cream Mocca",
    "abon mayo": "Roll Abon Sapi Mayo",
    "roll abon": "Roll Abon Sapi Mayo",
    "gembong": "Roti Gembong",
    "burger": "Burger Daging",
}

CATEGORY_KEYWORDS = {
    "Roti Manis Isi": ["roti manis", "manis isi"],
    "Roti Gurih": ["roti gurih", "gurih", "asin"],
    "Roti Spesial": ["roti spesial", "spesial"],
    "Donat": ["donat", "donut"],
    "Slice Sisir": ["slice sisir", "sisir", "slice"],
}


# Kata generik yang tidak dipakai sebagai kata kunci rasa/varian
GENERIC_NAME_WORDS = {"roti", "slice", "sisir", "donat", "cream", "goreng", "roll"}


def format_rp(amount: int) -> str:
    return f"Rp{int(amount):,}".replace(",", ".")


def _fuzzy_score_product(query_phrase: str, product_name: str) -> float:
    """Compute best difflib similarity against full product name or its word/bigram parts."""
    pname_low = product_name.lower()
    best = difflib.SequenceMatcher(None, query_phrase, pname_low).ratio()
    if len(query_phrase) < 4:
        return best if best >= 0.72 else 0.0

    words = pname_low.split()
    candidates = [w for w in words if len(w) >= 4]
    candidates.extend(" ".join(words[i : i + 2]) for i in range(len(words) - 1))
    part_best = max(
        (difflib.SequenceMatcher(None, query_phrase, part).ratio() for part in candidates),
        default=0.0,
    )
    if best >= 0.72 or part_best >= 0.80:
        return max(best, part_best)
    return 0.0


class CatalogService:
    def __init__(self) -> None:
        self.produk_list: List[dict] = []
        self.populer_data: dict = {}
        self.populer_ranked: List[dict] = []
        self.info_toko: dict = {}

    def load(self, produk_path: Path, populer_path: Path, info_toko_path: Path) -> None:
        if produk_path.exists():
            rows: List[dict] = []
            with produk_path.open("r", encoding="utf-8-sig", newline="") as fh:
                for row in csv.DictReader(fh):
                    rows.append({
                        "id_produk": str(row.get("id_produk", "")).strip(),
                        "nama_produk": str(row.get("nama_produk", "")).strip(),
                        "kategori": str(row.get("kategori", "")).strip(),
                        "harga_jual": int(float(row.get("harga_jual", 0))),
                        "daya_tahan_hari": int(float(row.get("daya_tahan_hari", 2))),
                    })
            self.produk_list = rows
            logger.info("Katalog dimuat: %d produk", len(self.produk_list))

        if populer_path.exists():
            self.populer_data = json.loads(populer_path.read_text(encoding="utf-8"))
            self.populer_ranked = sorted(
                self.populer_data.get("produk", []),
                key=lambda x: x.get("rank", 999),
            )
            logger.info("Popularitas dimuat: %d produk", len(self.populer_ranked))
        elif self.produk_list:
            self.populer_ranked = [
                {**p, "rank": idx + 1, "is_bestseller": idx < 5}
                for idx, p in enumerate(self.produk_list)
            ]

        if info_toko_path.exists():
            self.info_toko = json.loads(info_toko_path.read_text(encoding="utf-8"))
            logger.info("Info toko dimuat: %d lokasi", len(self.info_toko.get("lokasi", [])))

    def detect_category(self, text: str) -> Optional[str]:
        low = text.lower()
        for cat, kws in CATEGORY_KEYWORDS.items():
            if any(kw in low for kw in kws):
                return cat
        return None

    def lookup_products(self, raw_text: str, limit: int = 6) -> tuple[List[dict], bool]:
        if not self.produk_list:
            return [], False

        low = raw_text.lower()
        is_full_menu = bool(RE_ALL_MENU.search(low))
        matched_by_id: dict[str, dict] = {}
        prod_by_name = {p["nama_produk"].lower(): p for p in self.produk_list}

        for alias, target_name in PRODUCT_ALIASES.items():
            if alias in low and target_name.lower() in prod_by_name:
                p = prod_by_name[target_name.lower()]
                matched_by_id[p["id_produk"]] = p

        sorted_prods = sorted(self.produk_list, key=lambda x: len(x["nama_produk"]), reverse=True)
        for p in sorted_prods:
            pname_low = p["nama_produk"].lower()
            if re.search(rf"\b{re.escape(pname_low)}\b", low):
                matched_by_id[p["id_produk"]] = p

        if len(matched_by_id) > 1 and "P04" in matched_by_id:
            if not re.search(r"\bcoklat\s+(ori|biasa|saja|doang)\b", low):
                cleaned_for_coklat = re.sub(
                    r"\b(coklat keju|kacang coklat|donat mesis coklat|slice sisir mesis coklat)\b",
                    "",
                    low,
                )
                if "coklat" not in cleaned_for_coklat:
                    matched_by_id.pop("P04", None)

        if matched_by_id:
            return list(matched_by_id.values())[:limit], is_full_menu

        cat = self.detect_category(low)
        if cat:
            return [p for p in self.produk_list if p["kategori"] == cat][:limit], is_full_menu

        cleaned_q = preprocess(raw_text)
        stopwords = {
            "harga", "berapa", "roti", "admin", "kak", "yang", "ada", "tidak",
            "info", "dong", "nih", "tanya", "beli", "pesan", "rekomendasi", "enak",
        }
        tokens = [w for w in cleaned_q.split() if w not in stopwords and len(w) >= 3]
        if tokens:
            query_phrase = " ".join(tokens)
            scored_hits: list[tuple[float, dict]] = []
            for p in self.produk_list:
                score = _fuzzy_score_product(query_phrase, p["nama_produk"])
                if score > 0.0:
                    scored_hits.append((score, p))
            scored_hits.sort(key=lambda item: item[0], reverse=True)
            for _, p in scored_hits[:3]:
                matched_by_id[p["id_produk"]] = p

        if matched_by_id:
            return list(matched_by_id.values())[:limit], is_full_menu

        keyword_hits = self._keyword_matches(low)
        if keyword_hits:
            return keyword_hits[:limit], is_full_menu

        if is_full_menu:
            return self.populer_ranked[:5], True

        return [], False

    def _keyword_matches(self, low: str) -> List[dict]:
        """Cocokkan kata rasa/varian (mis. 'keju', 'kacang') ke produk yang namanya memuat kata itu."""
        words = set(re.findall(r"[a-z]+", low))
        vocab = {
            w
            for p in self.produk_list
            for w in p["nama_produk"].lower().split()
            if len(w) >= 4 and w not in GENERIC_NAME_WORDS
        }
        keywords = words & vocab
        if not keywords:
            return []
        name_words = {p["id_produk"]: set(p["nama_produk"].lower().split()) for p in self.produk_list}
        all_match = [p for p in self.produk_list if keywords <= name_words[p["id_produk"]]]
        if all_match:
            return all_match
        return [p for p in self.produk_list if keywords & name_words[p["id_produk"]]]

    def build_delivery_reply(self, raw_text: str) -> tuple[str, List[dict]]:
        matched, _ = self.lookup_products(raw_text, limit=3)
        catatan = self.info_toko.get("pemesanan_dan_pengiriman", {}).get(
            "catatan_pengiriman",
            "Saat ini Jempol Bakery belum menyediakan layanan pengiriman atau pesan antar.",
        )
        reply = (
            f"{catatan} Pesanan bisa diambil di Cabang 1 (Jl. Gunung Lingai), Cabang 2 (Jl. Mas Penghulu), "
            "Outlet/Lapak (Jl. Wijaya Kusuma), atau Mobil Jempol (depan Mall Lembuswana) ya Kak."
        )
        if matched:
            daftar = ", ".join(f"{p['nama_produk']} ({format_rp(p['harga_jual'])})" for p in matched)
            reply += f" Sebagai info, harga {daftar}."
        return reply, matched

    def build_payment_reply(self) -> str:
        return self.info_toko.get("pembayaran", {}).get(
            "catatan",
            f"Pembayaran dapat menggunakan QRIS. Info lain silakan hubungi Instagram {IG_HANDLE} atau WhatsApp {WA_NUMBER}.",
        )

    def extract_budget(self, raw_text: str) -> Optional[int]:
        low = raw_text.lower()
        m = re.search(r"\b(\d+(?:[.,]\d+)?)\s*(?:jt|juta)\b", low)
        if m:
            return int(round(float(m.group(1).replace(",", ".")) * 1_000_000))

        m = re.search(r"\b(\d+(?:[.,]\d+)?)\s*(?:rb|ribu|k)\b", low)
        if m:
            return int(round(float(m.group(1).replace(",", ".")) * 1000))

        m = re.search(r"\brp\.?\s*(\d{1,3}(?:[.,]\d{3})+|\d{4,6})\b", low)
        if m:
            return int(re.sub(r"[.,]", "", m.group(1)))

        m = re.search(
            r"\b(?:budget|bajet|dana|uang|maksimal|maks|dibawah|di bawah|kurang dari)\s*(?:rp\.?\s*)?(\d+)\b",
            low,
        )
        if m:
            val = int(m.group(1))
            return val * 1000 if val < 100 else val

        return None

    def build_product_reply(self, raw_text: str, rag: RagEngine) -> tuple[str, List[dict], str]:
        matched, is_full_menu = self.lookup_products(raw_text)

        if is_full_menu and self.produk_list:
            by_cat: dict[str, List[str]] = {}
            for p in self.produk_list:
                by_cat.setdefault(p["kategori"], []).append(
                    f"{p['nama_produk']} ({format_rp(p['harga_jual'])})"
                )
            lines = [f"Jempol Bakery punya {len(self.produk_list)} varian roti (tahan 2 hari, halal, tanpa pengawet), Kak:"]
            for kat, items_str in by_cat.items():
                lines.append(f"• {kat}: {', '.join(items_str)}")
            template_reply = "\n".join(lines)
            rag_reply = rag.generate(raw_text, template_reply)
            return (rag_reply or template_reply), matched, ("rag" if rag_reply else "template")

        if matched:
            if len(matched) == 1:
                p = matched[0]
                template_reply = (
                    f"{p['nama_produk']} (kategori {p['kategori']}) harganya {format_rp(p['harga_jual'])} per pcs, Kak. "
                    f"Daya tahannya {p['daya_tahan_hari']} hari, bersertifikat halal, dan tanpa pengawet."
                )
            else:
                daftar = ", ".join(f"{p['nama_produk']} ({format_rp(p['harga_jual'])})" for p in matched)
                template_reply = (
                    f"Ini pilihan menu yang sesuai di Jempol Bakery, Kak: {daftar}. "
                    "Semua varian tahan 2 hari, bersertifikat halal, dan tanpa pengawet."
                )
            rag_reply = rag.generate(raw_text, template_reply)
            return (rag_reply or template_reply), matched, ("rag" if rag_reply else "template")

        top_names = ", ".join(
            f"{p['nama_produk']} ({format_rp(p['harga_jual'])})" for p in self.populer_ranked[:3]
        )
        template_reply = (
            f"Kami punya 33 varian roti dengan harga Rp5.000 – Rp13.000 (tahan 2 hari, halal, tanpa pengawet), Kak. "
            f"Menu favorit kami di antaranya {top_names}. Boleh sebutkan nama roti atau kategori yang Kakak cari?"
        )
        rag_reply = rag.generate(raw_text, template_reply)
        return (rag_reply or template_reply), self.populer_ranked[:3], ("rag" if rag_reply else "template")

    def build_recommendation_reply(self, raw_text: str, rag: RagEngine) -> tuple[str, List[dict], str]:
        budget = self.extract_budget(raw_text)
        cat = self.detect_category(raw_text)

        candidates = self.populer_ranked
        if cat:
            cat_filtered = [p for p in candidates if p["kategori"] == cat]
            if cat_filtered:
                candidates = cat_filtered

        if budget is not None:
            if budget < 5000:
                cheapest = [p for p in self.populer_ranked if p["harga_jual"] == 5000][:3]
                daftar = ", ".join(f"{p['nama_produk']} ({format_rp(p['harga_jual'])})" for p in cheapest)
                template_reply = (
                    f"Harga roti di Jempol Bakery mulai dari Rp5.000 per pcs ya Kak. "
                    f"Untuk harga Rp5.000 yang paling favorit ada {daftar}."
                )
                return template_reply, cheapest, "template"

            affordable = [p for p in candidates if p["harga_jual"] <= budget]
            top_single = affordable[:3]

            combo: List[dict] = []
            sisa = budget
            for p in affordable:
                if p["harga_jual"] <= sisa and len(combo) < 4:
                    combo.append(p)
                    sisa -= p["harga_jual"]

            single_str = ", ".join(f"{p['nama_produk']} ({format_rp(p['harga_jual'])})" for p in top_single)
            if len(combo) >= 2:
                total_combo = sum(p["harga_jual"] for p in combo)
                combo_str = " + ".join(f"{p['nama_produk']} ({format_rp(p['harga_jual'])})" for p in combo)
                template_reply = (
                    f"Dengan budget {format_rp(budget)}, Kakak bisa pilih menu terlaris satuan seperti {single_str}, "
                    f"atau paket kombinasi hemat: {combo_str} (total {format_rp(total_combo)})."
                )
                items_out = combo
            else:
                template_reply = (
                    f"Dengan budget {format_rp(budget)}, rekomendasi terlaris kami adalah {single_str}, Kak."
                )
                items_out = top_single

            rag_reply = rag.generate(raw_text, template_reply)
            return (rag_reply or template_reply), items_out, ("rag" if rag_reply else "template")

        top_picks = candidates[:3]
        daftar = ", ".join(f"{p['nama_produk']} ({format_rp(p['harga_jual'])})" for p in top_picks)
        label_kat = f" kategori {cat}" if cat else ""
        template_reply = (
            f"Menu paling favorit{label_kat} di Jempol Bakery Samarinda adalah {daftar}, Kak. "
            "Semuanya dibuat tanpa pengawet dan tahan 2 hari!"
        )
        rag_reply = rag.generate(raw_text, template_reply)
        return (rag_reply or template_reply), top_picks, ("rag" if rag_reply else "template")

    def build_store_info_reply(self, raw_text: str, rag: RagEngine) -> tuple[str, str]:
        low = raw_text.lower()
        lokasi_list = self.info_toko.get("lokasi", [])

        specific_locs = []
        if any(k in low for k in ["gunung lingai", "gn lingai", "cabang 1"]):
            specific_locs = [l for l in lokasi_list if "Lingai" in l["alamat"]]
        elif any(k in low for k in ["mas penghulu", "mangkupalas", "masjid tua", "cabang 2"]):
            specific_locs = [l for l in lokasi_list if "Penghulu" in l["alamat"]]
        elif any(k in low for k in ["mobil", "lembuswana", "vorvoo", "keliling"]):
            specific_locs = [l for l in lokasi_list if l["jenis"] == "mobil_roti"]
        elif any(k in low for k in ["wijaya", "ngopiboss", "outlet", "lapak"]):
            specific_locs = [l for l in lokasi_list if "Wijaya" in l["alamat"]]

        target_locs = specific_locs or lokasi_list
        loc_lines = [
            f"• {l['nama']}: {l['alamat']} ({l['patokan']}) — buka {l['jam_buka']}"
            for l in target_locs
        ]

        notes = []
        if any(k in low for k in ["qris", "bayar", "pembayaran", "transfer", "tunai", "cash"]):
            notes.append(self.info_toko.get("pembayaran", {}).get("catatan", ""))
        if any(k in low for k in ["antar", "delivery", "gofood", "grabfood", "ongkir", "kirim"]):
            notes.append(self.info_toko.get("pemesanan_dan_pengiriman", {}).get("catatan_pengiriman", ""))
        if any(k in low for k in ["minggu", "libur", "tanggal merah"]):
            notes.append(self.info_toko.get("catatan_operasional", {}).get("catatan_realtime", ""))

        template_reply = "Lokasi & jam operasional Jempol Bakery Samarinda, Kak:\n" + "\n".join(loc_lines)
        if notes:
            template_reply += "\n\n" + " ".join(n for n in notes if n)
        else:
            template_reply += f"\n\nKontak resmi: Instagram {IG_HANDLE} atau WhatsApp {WA_NUMBER}."

        rag_reply = rag.generate(raw_text, template_reply)
        return (rag_reply or template_reply), ("rag" if rag_reply else "template")
