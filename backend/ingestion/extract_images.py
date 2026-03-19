"""
extract_images.py
-----------------
Extracts raster images and vector-rendered page clips from a PDF using
PyMuPDF (fitz). Each extracted image is saved as a PNG and paired with
a generated description produced by a BLIP / vision model.

Design decisions
----------------
* Images smaller than MIN_AREA_PX pixels are considered decorative and
  are skipped (icons, bullets, page dividers).
* Each image is deduplicated by its raw xref hash so the same figure
  that appears on multiple pages is stored only once.
* Page numbers are 1-based to match human-readable references.
"""

from __future__ import annotations

import hashlib
import io
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import fitz  # PyMuPDF
from PIL import Image


# ── Constants ─────────────────────────────────────────────────────────────────

MIN_AREA_PX: int = 8_000          # width × height threshold (pixels²)
IMAGE_DPI: int = 150               # resolution when rendering a page clip
OUTPUT_FORMAT: str = "PNG"


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class ExtractedImage:
    image_id: str
    page: int                      # 1-based page number
    file_path: str                 # relative path under images/
    caption: str                   # nearby text extracted from the page
    description: str               # auto-generated vision description
    width: int
    height: int
    xref_hash: str                 # dedup key
    module_id: Optional[str] = None
    chunk_ids: List[str] = field(default_factory=list)


# ── Caption extraction ────────────────────────────────────────────────────────

def _extract_nearby_caption(page: fitz.Page, rect: fitz.Rect, margin: float = 30.0) -> str:
    """
    Returns text found within *margin* points below or above the image rect,
    which typically contains a figure caption.
    """
    # Look below the image first (most common for captions)
    below = fitz.Rect(rect.x0, rect.y1, rect.x1, rect.y1 + margin)
    above = fitz.Rect(rect.x0, rect.y0 - margin, rect.x1, rect.y0)

    for region in (below, above):
        text = page.get_text("text", clip=region).strip()
        if text:
            # Truncate very long strings that are unlikely to be captions
            return text[:300]
    return ""


# ── Image hash ────────────────────────────────────────────────────────────────

def _image_hash(raw_bytes: bytes) -> str:
    return hashlib.sha256(raw_bytes).hexdigest()[:16]


# ── Core extraction ───────────────────────────────────────────────────────────

def extract_images_from_pdf(
    pdf_path: str | Path,
    output_dir: str | Path,
    describe_fn=None,
) -> List[ExtractedImage]:
    """
    Extracts all significant images from *pdf_path*, saves them under
    *output_dir*, and returns a list of :class:`ExtractedImage` metadata objects.

    Parameters
    ----------
    pdf_path   : Path to the source PDF.
    output_dir : Directory where PNG files are written.
    describe_fn: Optional callable ``(pil_image) -> str`` that generates a
                 textual description of the image. If None the description
                 field is left empty.

    Returns
    -------
    List[ExtractedImage]
    """
    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    doc: fitz.Document = fitz.open(str(pdf_path))
    seen_hashes: set[str] = set()
    results: List[ExtractedImage] = []

    for page_num in range(len(doc)):
        page: fitz.Page = doc[page_num]
        page_1based = page_num + 1

        image_list = page.get_images(full=True)
        for img_info in image_list:
            xref: int = img_info[0]

            try:
                base_image = doc.extract_image(xref)
            except Exception:
                continue

            raw_bytes: bytes = base_image["image"]
            img_hash = _image_hash(raw_bytes)

            # Skip duplicates
            if img_hash in seen_hashes:
                continue

            # Load via PIL to inspect dimensions
            try:
                pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            except Exception:
                continue

            width, height = pil_img.size
            if width * height < MIN_AREA_PX:
                continue  # skip decorative / tiny images

            seen_hashes.add(img_hash)

            # Persist as PNG
            image_id = str(uuid.uuid4())
            filename = f"{image_id}.png"
            file_path = output_dir / filename
            pil_img.save(str(file_path), format=OUTPUT_FORMAT)

            # Attempt to locate the image rectangle on the page for caption
            img_rects = page.get_image_rects(xref)
            caption = ""
            if img_rects:
                caption = _extract_nearby_caption(page, img_rects[0])

            # Generate description via vision model (if provided)
            description = ""
            if describe_fn is not None:
                try:
                    description = describe_fn(pil_img)
                except Exception as exc:
                    description = f"[description failed: {exc}]"

            results.append(
                ExtractedImage(
                    image_id=image_id,
                    page=page_1based,
                    file_path=str(file_path.relative_to(output_dir.parent))
                    if output_dir.parent in file_path.parents
                    else str(file_path),
                    caption=caption,
                    description=description,
                    width=width,
                    height=height,
                    xref_hash=img_hash,
                )
            )

    doc.close()
    return results


# ── Vision description helper ─────────────────────────────────────────────────

def build_blip_describer(device: str = "cpu"):
    """
    Returns a callable that accepts a PIL Image and returns a descriptive
    string generated by Salesforce BLIP (image captioning).

    The model is loaded lazily so this function can be imported without
    triggering a download at import time.
    """
    from transformers import BlipProcessor, BlipForConditionalGeneration
    import torch

    processor = BlipProcessor.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )
    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    ).to(device)
    model.eval()

    def describe(pil_image: Image.Image) -> str:
        inputs = processor(images=pil_image, return_tensors="pt").to(device)
        with torch.no_grad():
            ids = model.generate(**inputs, max_new_tokens=60)
        return processor.decode(ids[0], skip_special_tokens=True)

    return describe


def images_to_dict(images: List[ExtractedImage]) -> List[dict]:
    """Serialise a list of ExtractedImage objects to plain dicts (JSON-safe)."""
    return [
        {
            "image_id": img.image_id,
            "page": img.page,
            "file_path": img.file_path,
            "caption": img.caption,
            "description": img.description,
            "width": img.width,
            "height": img.height,
            "xref_hash": img.xref_hash,
            "module_id": img.module_id,
            "chunk_ids": img.chunk_ids,
        }
        for img in images
    ]
