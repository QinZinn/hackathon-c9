"""Download official VALORANT 2D minimap PNGs & coordinate transforms from valorant-api.com.

Caches assets locally in ``frontend/assets/maps/`` so the Eval Engine web UI renders
pixel-accurate tactical minimaps offline without touching GRID data.

Usage:
    uv run python scripts/fetch_map_assets.py
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "frontend" / "assets" / "maps"
API_URL = "https://valorant-api.com/v1/maps"
USER_AGENT = "valorant-eval-engine/1.0"

# Standard competitive / VCT maps (includes all 13 maps present in GRID VCT/GC corpus).
TARGET_MAPS: frozenset[str] = frozenset(
    {
        "abyss",
        "ascent",
        "bind",
        "breeze",
        "corrode",
        "fracture",
        "haven",
        "icebox",
        "lotus",
        "pearl",
        "split",
        "summit",
        "sunset",
    }
)


def _fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = json.loads(_fetch_bytes(API_URL).decode("utf-8"))
    entries: list[dict[str, Any]] = raw.get("data") or []

    meta_out: dict[str, dict[str, Any]] = {}
    for item in entries:
        display_name = str(item.get("displayName") or "").strip()
        key = display_name.lower()
        if not key:
            continue

        icon_url = item.get("displayIcon")
        x_mult = item.get("xMultiplier")
        y_mult = item.get("yMultiplier")
        x_add = item.get("xScalarToAdd")
        y_add = item.get("yScalarToAdd")

        # Keep all target maps + any standard map with valid transform & icon
        if not icon_url or x_mult is None or y_mult is None or x_add is None or y_add is None:
            continue
        if key not in TARGET_MAPS:
            continue

        png_name = f"{key}.png"
        png_path = OUT_DIR / png_name
        img_bytes = _fetch_bytes(str(icon_url))
        png_path.write_bytes(img_bytes)

        # Extract Site callout locations (A/B/C Site) for crisp site markers & verification
        callouts_out: list[dict[str, Any]] = []
        for c in item.get("callouts") or []:
            region = str(c.get("regionName") or "")
            super_region = str(c.get("superRegionName") or "")
            loc = c.get("location") or {}
            if region.lower() == "site" and "x" in loc and "y" in loc:
                rx = float(loc["x"])
                ry = float(loc["y"])
                callouts_out.append(
                    {
                        "label": super_region or region,
                        "raw_x": rx,
                        "raw_y": ry,
                        "u": round(ry * float(x_mult) + float(x_add), 5),
                        "v": round(rx * float(y_mult) + float(y_add), 5),
                    }
                )

        meta_out[key] = {
            "name": display_name,
            "uuid": str(item.get("uuid") or ""),
            "image_url": f"/static/assets/maps/{png_name}",
            "xMultiplier": float(x_mult),
            "yMultiplier": float(y_mult),
            "xScalarToAdd": float(x_add),
            "yScalarToAdd": float(y_add),
            "sites": callouts_out,
        }
        print(f"Saved {png_path.name:14s} ({len(img_bytes) / 1024:6.1f} KB) · {len(callouts_out)} site callouts")

    meta_path = OUT_DIR / "maps_meta.json"
    meta_path.write_text(json.dumps(meta_out, indent=2, sort_keys=True), encoding="utf-8")
    print(f"\nWrote {len(meta_out)} map transforms to {meta_path}")


if __name__ == "__main__":
    main()
