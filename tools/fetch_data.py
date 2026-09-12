"""Fetch the public community card/location catalogues.

These files are reference data only: they tell us which cards and locations
exist and what their printed text is. They are deliberately NOT committed to
the repository (see ``.gitignore``); re-run this script to refresh them.

    python tools/fetch_data.py
"""

from __future__ import annotations

import html
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARD_DIR = ROOT / "data" / "cards"
LOCATION_DIR = ROOT / "data" / "locations"

CARDS_URL = "https://raw.githubusercontent.com/jboscomendoza/marvel-snap-cards/HEAD/marvel-snap-cards.json"
LOCATIONS_URL = "https://marvelsnapzone.com/locations/"

USER_AGENT = "Mozilla/5.0 (compatible; snapbot-research/0.1)"


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 - fixed public URLs
        return response.read()


def fetch_cards() -> Path:
    CARD_DIR.mkdir(parents=True, exist_ok=True)
    payload = _get(CARDS_URL)
    parsed = json.loads(payload)
    out = CARD_DIR / "community_cards.json"
    out.write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"cards: {len(parsed)} -> {out}")
    return out


LOCATION_RE = re.compile(r'<a class="msz-ct" href="(?P<url>[^"]+)"(?P<body>.*?)</a>', re.S)
ATTR_RE = re.compile(r'data-(?P<key>[a-z]+)="(?P<value>[^"]*)"')
ABILITY_RE = re.compile(r'<span class="msz-ct__ab">(?P<text>.*?)</span>', re.S)


def fetch_locations() -> Path:
    LOCATION_DIR.mkdir(parents=True, exist_ok=True)
    page = _get(LOCATIONS_URL).decode("utf-8", errors="replace")
    locations = []
    for match in LOCATION_RE.finditer(page):
        body = match.group("body")
        attrs = {m.group("key"): m.group("value") for m in ATTR_RE.finditer(body)}
        ability_match = ABILITY_RE.search(body)
        ability = html.unescape(re.sub(r"<[^>]+>", "", ability_match.group("text"))).strip() if ability_match else ""
        locations.append(
            {
                "def_id": attrs.get("defid", ""),
                "name": attrs.get("n", "").title(),
                "status": attrs.get("st", ""),
                "difficulty": attrs.get("dif", ""),
                "rarity": attrs.get("rar", ""),
                "ability": ability,
            }
        )
    out = LOCATION_DIR / "community_locations.json"
    out.write_text(json.dumps(locations, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"locations: {len(locations)} -> {out}")
    return out


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    targets = set(argv) or {"cards", "locations"}
    if "cards" in targets:
        fetch_cards()
    if "locations" in targets:
        fetch_locations()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
