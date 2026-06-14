"""
GET /tiles/{layer}/{z}/{x}/{y}.png  — XYZ tile proxy to TiTiler COG service.
GET /tiles/metadata                 — available layers and their COG paths.

In production: TiTiler at http://localhost:8080 reads COG from MinIO.
In tests / dev without Docker: returns a 256×256 transparent PNG stub.
"""
from __future__ import annotations

import io
import os
import struct
import zlib
from typing import Optional

import httpx
from fastapi import APIRouter, HTTPException, Path, Query
from fastapi.responses import JSONResponse, Response

from api.models.responses import TILE_LAYER_REGISTRY, TileMetadata
from core.contracts import ProvenanceBlock

router = APIRouter(prefix="/tiles", tags=["tiles"])

TITILER_BASE: str = os.getenv("TITILER_URL", "http://localhost:8080")

# COG paths served via TiTiler (MinIO s3:// or local file://)
COG_REGISTRY: dict[str, str] = {
    layer: os.getenv(
        f"COG_{layer.upper()}_PATH",
        f"s3://fasal-netra/tiles/{layer}_nizamabad_kharif2024.tif",
    )
    for layer in TILE_LAYER_REGISTRY
}

_PROVENANCE = ProvenanceBlock(
    sources=["COG raster (FASAL-NETRA ML output)", "TiTiler tile server"],
    acquisition_date="2024-08-15",
    model_version="v1.0.0",
    confidence=0.80,
)


@router.get("/metadata", response_model=dict)
async def tiles_metadata() -> dict:
    """Return available tile layers, COG paths, colourmaps, and value ranges."""
    return {
        "layers":     {k: v.model_dump() for k, v in TILE_LAYER_REGISTRY.items()},
        "titiler_url": TITILER_BASE,
        "provenance":  _PROVENANCE.model_dump(),
    }


@router.get("/{layer}/{z}/{x}/{y}.png")
async def get_tile(
    layer: str = Path(description="Layer name: crop_type | stress | phenology | irrigation"),
    z: int     = Path(ge=0, le=20),
    x: int     = Path(ge=0),
    y: int     = Path(ge=0),
    colormap: Optional[str] = Query(default=None, description="Override colourmap name"),
) -> Response:
    """
    Return a 256×256 PNG tile for the requested layer.

    In production: proxies to TiTiler COG endpoint.
    Fallback (TiTiler unavailable): returns a transparent stub PNG so the
    frontend always gets a valid image response.
    """
    if layer not in TILE_LAYER_REGISTRY:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown layer '{layer}'. Valid: {list(TILE_LAYER_REGISTRY)}",
        )

    meta = TILE_LAYER_REGISTRY[layer]
    cog_path = COG_REGISTRY.get(layer)
    cm = colormap or meta.colormap

    # Try TiTiler proxy
    try:
        tile_bytes = await _proxy_titiler(cog_path, z, x, y, cm)
        return Response(content=tile_bytes, media_type="image/png")
    except Exception:
        # Graceful degradation — return stub tile
        return Response(content=_stub_png(), media_type="image/png")


@router.get("/{layer}/preview")
async def layer_preview(layer: str) -> JSONResponse:
    """Return TiTiler preview URL for a layer (useful for frontend map init)."""
    if layer not in TILE_LAYER_REGISTRY:
        raise HTTPException(status_code=404, detail=f"Unknown layer '{layer}'")
    cog_path = COG_REGISTRY.get(layer)
    preview_url = f"{TITILER_BASE}/cog/preview?url={cog_path}"
    return JSONResponse({
        "layer":       layer,
        "preview_url": preview_url,
        "tile_url":    f"/tiles/{layer}/{{z}}/{{x}}/{{y}}.png",
        "cog_path":    cog_path,
        "provenance":  _PROVENANCE.model_dump(),
    })


# ── Helpers ───────────────────────────────────────────────────────────────────

async def _proxy_titiler(cog_path: str, z: int, x: int, y: int, colormap: str) -> bytes:
    """Forward the tile request to the TiTiler COG service."""
    url = (
        f"{TITILER_BASE}/cog/tiles/{z}/{x}/{y}.png"
        f"?url={cog_path}&colormap_name={colormap}"
    )
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.get(url)
    resp.raise_for_status()
    return resp.content


def _stub_png() -> bytes:
    """Return a minimal valid 256×256 transparent PNG (no Pillow dependency)."""
    # PNG header + IHDR + IDAT (transparent) + IEND
    def chunk(name: bytes, data: bytes) -> bytes:
        c = name + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    width, height = 256, 256
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)  # 8-bit RGBA
    # One row: filter byte 0 + width*4 zeros
    row = b"\x00" + b"\x00" * (width * 4)
    raw = row * height
    idat_data = zlib.compress(raw)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr_data)
        + chunk(b"IDAT", idat_data)
        + chunk(b"IEND", b"")
    )
