import re

def reply(message: str) -> str:
    """Small Indonesian starter assistant; replace with the trained model later."""
    text = message.strip()
    normalized = re.sub(r"\s+", " ", text.lower())

    if re.search(r"\b(halo|hai|hello|hi|pagi|siang|sore|malam)\b", normalized):
        return "Halo! Saya NEXUS AI. Senang bertemu denganmu. Ada yang bisa saya bantu?"
    if "siapa kamu" in normalized or "nama kamu" in normalized:
        return "Saya NEXUS AI, asisten untuk membantu coding dan keperluan sehari-hari. Saat ini saya masih dalam tahap awal pengembangan."
    if re.search(r"\b(terima kasih|makasih|thanks)\b", normalized):
        return "Sama-sama! Senang bisa membantu."
    if re.search(r"\b(apa kabar|gimana kabar)\b", normalized):
        return "Saya baik dan siap membantu. Kamu sendiri bagaimana?"
    if re.search(r"\b(bantuan|bisa apa|kemampuan)\b", normalized):
        return "Saya bisa membantu menjelaskan konsep, menyusun teks, merangkum, menerjemahkan, dan membantu coding sederhana. Kemampuan saya masih terbatas karena model belum selesai dilatih."
    if normalized.endswith("?") or normalized.startswith(("apa ", "bagaimana ", "kenapa ", "mengapa ", "siapa ", "kapan ", "dimana ", "di mana ")):
        return "Saya menangkap pertanyaanmu: \"" + text + "\". Saya masih versi awal dan belum memiliki pengetahuan yang cukup untuk menjawabnya dengan andal. Nanti kemampuan ini akan ditingkatkan melalui training."
    return "Saya menerima pesanmu: \"" + text + "\". Saya masih NEXUS versi awal. Saya sudah bisa merespons percakapan sederhana, dan sedang disiapkan agar nantinya mampu menjawab lebih banyak hal."
