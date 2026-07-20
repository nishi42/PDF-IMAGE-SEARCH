"""
extractor.py
Extract embedded raster images from a PDF using PyMuPDF (fitz), along with
useful OSINT-relevant metadata (page number, position, size).

Small/blank images (icons, masks, decorative bullets) are filtered out
using a minimum pixel-dimension threshold, since these rarely matter for
similarity search and only add noise.
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass, asdict
from typing import List

import fitz  # PyMuPDF
from PIL import Image


@dataclass
class ExtractedImage:
    id: str  # unique id, e.g. "p3_i1"
    page: int  # 1-based page number
    index_on_page: int
    width: int
    height: int
    bbox: List[float]  # [x0, y0, x1, y1] in PDF points, may be empty if unknown
    file_path: str  # where the PNG was saved on disk

    def to_dict(self):
        return asdict(self)


MIN_DIM = 40  # px - filters out tiny icons / mask images / decorative dots


def extract_images_from_pdf(pdf_path: str, output_dir: str) -> List[ExtractedImage]:
    """
    Extract all embedded raster images from a PDF.

    Args:
        pdf_path: path to the source PDF
        output_dir: directory where extracted PNGs will be saved
                     (created if it doesn't exist)

    Returns:
        List of ExtractedImage metadata objects, one per kept image.
    """
    os.makedirs(output_dir, exist_ok=True)
    doc = fitz.open(pdf_path)

    results: List[ExtractedImage] = []
    seen_xrefs_per_page = {}

    for page_index in range(len(doc)):
        page = doc[page_index]
        page_number = page_index + 1

        # bbox lookup: maps xref -> bbox, when available
        bbox_by_xref = {}
        try:
            for info in page.get_image_info(xrefs=True):
                xref = info.get("xref")
                if xref:
                    bbox_by_xref[xref] = info.get("bbox", [])
        except Exception:
            pass

        image_list = page.get_images(full=True)
        seen_xrefs_per_page.setdefault(page_index, set())

        local_idx = 0
        for img in image_list:
            xref = img[0]
            if xref in seen_xrefs_per_page[page_index]:
                continue  # avoid duplicate entries referencing the same image on a page
            seen_xrefs_per_page[page_index].add(xref)

            try:
                pix = fitz.Pixmap(doc, xref)
            except Exception:
                continue

            # Convert CMYK / other colorspaces to RGB for consistent PNG output
            if pix.n - pix.alpha > 3:
                try:
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                except Exception:
                    continue

            if pix.width < MIN_DIM or pix.height < MIN_DIM:
                continue  # skip tiny icons / masks / decorative artifacts

            try:
                img_bytes = pix.tobytes("png")
                pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            except Exception:
                continue

            local_idx += 1
            image_id = f"p{page_number}_i{local_idx}"
            file_path = os.path.join(output_dir, f"{image_id}.png")
            pil_img.save(file_path)

            results.append(
                ExtractedImage(
                    id=image_id,
                    page=page_number,
                    index_on_page=local_idx,
                    width=pix.width,
                    height=pix.height,
                    bbox=list(bbox_by_xref.get(xref, [])),
                    file_path=file_path,
                )
            )

    doc.close()
    return results
