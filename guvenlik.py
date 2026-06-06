"""
Adım 4 - Akıllı filtreleme ve güvenlik katmanı.

Model yanıtında kritik tıbbi kelimeler tespit edilirse acil uyarı eklenir.
Her yanıtın altına yasal bilgilendirme metni eklenir.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, List, Pattern


ACIL_MUDAHALE_UYARISI = (
    "⚠️ ACİL MÜDAHALE UYARISI: Lütfen derhal bir veterinere başvurun!"
)

YASAL_UYARI = (
    "Bu sistem bir yapay zeka destekli karar destek aracıdır. "
    "Verdiği bilgiler kesin tıbbi teşhis veya tedavi yerine geçmez. "
    "Hayvanınızın sağlığı için mutlaka yetkili bir veterinere danışın."
)

# Master plandaki örnekler ve yaygın acil durum ifadeleri
KRITIK_KELIMELER: List[str] = [
    "parasetamol",
    "zehirlenme",
    "zehirli",
    "zehir",
    "acil",
    "ölümcül",
    "olumcul",
    "kuduz",
    "şok",
    "sok",
    "nefes darlığı",
    "nefes darligi",
    "kanama",
    "konvülsiyon",
    "konvulsiyon",
    "koma",
    "bayılma",
    "bayilma",
    "aspirasyon",
    "intoksikasyon",
    "antifriz",
    "çikolata zehirlenmesi",
    "ksilitol",
    "organ yetmezliği",
    "organ yetmezligi",
    "anafilaksi",
    "travma",
    "kramp",
    "felç",
    "felc",
    "solunum durması",
    "kalp durması",
    "hayati tehlike",
]


def _normalize(metin: str) -> str:
    """Türkçe karakterleri ve büyük/küçük harf farkını eşitlemek için normalize eder."""
    metin = metin.casefold()
    metin = unicodedata.normalize("NFKD", metin)
    return "".join(ch for ch in metin if not unicodedata.combining(ch))


def _kelime_desenleri(kelimeler: Iterable[str]) -> List[Pattern[str]]:
    """Kelime/ifade eşleşmesi için regex desenleri üretir."""
    desenler: List[Pattern[str]] = []
    for kelime in kelimeler:
        normalize_kelime = _normalize(kelime)
        parcalar = [re.escape(p) for p in normalize_kelime.split()]
        desen = r"\b" + r"\s+".join(parcalar) + r"\b"
        desenler.append(re.compile(desen, re.IGNORECASE))
    return desenler


_KRITIK_DESENLER = _kelime_desenleri(KRITIK_KELIMELER)


def kritik_kelime_tespit_et(metin: str) -> bool:
    """Yanıtta acil müdahale gerektiren kritik kelime/ifade var mı kontrol eder."""
    if not metin or not metin.strip():
        return False
    normalize_metin = _normalize(metin)
    return any(desen.search(normalize_metin) for desen in _KRITIK_DESENLER)


def tespit_edilen_kritik_kelimeler(metin: str) -> List[str]:
    """Yanıtta eşleşen kritik kelimelerin listesini döndürür (gösterim/debug için)."""
    if not metin or not metin.strip():
        return []
    normalize_metin = _normalize(metin)
    bulunan: List[str] = []
    for kelime, desen in zip(KRITIK_KELIMELER, _KRITIK_DESENLER):
        if desen.search(normalize_metin):
            bulunan.append(kelime)
    return bulunan


def yasal_uyari_al() -> str:
    """Her yanıtın altına eklenecek yasal uyarı metnini döndürür."""
    return YASAL_UYARI


def acil_uyari_al() -> str:
    """Acil müdahale uyarı metnini döndürür."""
    return ACIL_MUDAHALE_UYARISI


@dataclass
class GuvenlikSonucu:
    """Güvenlik katmanından geçmiş yanıt bilgisi."""

    ham_yanit: str
    acil_uyari_gerekli: bool
    acil_uyari_metni: str | None
    yasal_uyari_metni: str
    tespit_edilen_kelimeler: List[str]


def yaniti_guvenlik_katmanindan_gecir(ham_yanit: str) -> GuvenlikSonucu:
    """
    Ham model yanıtını güvenlik kurallarına göre işler.

    Acil uyarı, yanıtın üstünde gösterilmek üzere bayraklanır;
    yasal uyarı her zaman alt kısımda gösterilir.
    """
    acil_gerekli = kritik_kelime_tespit_et(ham_yanit)
    return GuvenlikSonucu(
        ham_yanit=ham_yanit,
        acil_uyari_gerekli=acil_gerekli,
        acil_uyari_metni=acil_uyari_al() if acil_gerekli else None,
        yasal_uyari_metni=yasal_uyari_al(),
        tespit_edilen_kelimeler=tespit_edilen_kritik_kelimeler(ham_yanit),
    )
