# PDF Image Similarity Search

A small, fully **offline** tool for OSINT-style workflows: extract every
embedded image from a PDF, then find the closest visual matches to a query
image you provide — ranked by similarity.

- 100% local — no data ever leaves your machine (after the one-time model download)
- Open-source CLIP models for image embeddings (no API keys, no cloud calls)
- **Switchable model** — pick between speed and accuracy right in the sidebar; the app always shows which model is currently active
- Simple Streamlit UI
- Works well on Apple Silicon (Mac Mini M4, MacBooks, etc.) — automatically uses the GPU (MPS) if available

## How it works

1. You upload a PDF.
2. The tool extracts every embedded raster image, along with the page number
   it came from.
3. Each image is converted into a numeric vector ("embedding") using
   [CLIP](https://github.com/openai/CLIP) (`clip-ViT-B-32`, via
   [sentence-transformers](https://www.sbert.net/)) — a model that captures
   visual meaning, not just pixel-for-pixel similarity.
4. You upload a query image (a photo, logo, screenshot, etc.).
5. The tool embeds the query the same way and ranks every extracted image by
   cosine similarity, returning the top matches.

Vectors and thumbnails are cached under `data/` per-PDF, so re-opening the
same PDF doesn't re-run extraction/embedding.

## Requirements

- Python 3.10+
- ~2 GB free disk space (mostly for the CLIP model weights, downloaded once)
- Internet connection **only** for the very first run (to download the model).
  After that, the tool works fully offline.

## Setup

```bash
git clone https://github.com/<your-username>/pdf-image-search.git
cd pdf-image-search

python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

## Running

```bash
streamlit run app.py
```

This opens the app in your browser (usually at `http://localhost:8501`).

1. **Step 1** — upload a PDF. The app extracts and indexes its embedded images.
2. **Step 2** — upload a query image and adjust how many results you want.
3. Review the ranked matches, each labeled with its similarity score and the
   PDF page it came from.

## Choosing a vectorization model

The sidebar lets you switch between CLIP variants:

| Model | Speed | Notes |
|---|---|---|
| `clip-ViT-B-32` | Fastest | Default. Great for dozens–hundreds of images. |
| `clip-ViT-B-16` | Medium | Generally more accurate than B/32. |
| `clip-ViT-L-14` | Slowest | Largest, most accurate, noticeably slower on CPU. |

The currently active model is always shown at the top of the app. Each
model has its own on-disk cache per PDF (`data/<pdf_id>/<model_name>/`), so
switching models re-indexes once and then reuses that cache afterward —
switching back and forth doesn't cost you anything twice.

Note: embeddings from different models are **not comparable** — a vector
from `clip-ViT-B-32` can't be compared against one from `clip-ViT-L-14`,
which is why each gets its own separate index.

## Notes & limitations

- Only **raster (embedded) images** are extracted. Vector graphics — charts
  or diagrams drawn directly as PDF page content (common from
  matplotlib/Excel exports) — are not picked up. If you need those, you'd
  need to rasterize whole pages instead (not currently implemented here).
- Very small images (under ~40px in either dimension) are filtered out
  automatically, since these are almost always icons, bullets, or
  transparency masks rather than meaningful content.
- Similarity search here uses a simple in-memory/on-disk vector index
  (fine for up to a few thousand images). For much larger corpora, swap in
  a proper vector database like FAISS or Qdrant — the `VectorIndex` class in
  `core/index.py` is written so that swap is straightforward.

## Performance notes

- The CLIP model is loaded once per model choice (via `st.cache_resource`)
  and kept warm in memory — switching back to a previously used model is
  instant, not a reload.
- Extraction + embedding only runs once per (PDF, model) pair; results are
  cached to disk under `data/` and reused on subsequent runs.
- The slowest steps are unavoidable one-offs: the first-ever model download,
  and embedding a new PDF's images for the first time under a given model.
- The underlying image-embedding logic (`core/`) is UI-framework-agnostic,
  so if you'd rather use Gradio or a different frontend, you can reuse
  `core/extractor.py`, `core/embedder.py`, and `core/index.py` as-is.

## Project structure

```
pdf-image-search/
├── app.py                 # Streamlit UI
├── core/
│   ├── extractor.py       # PDF -> embedded images (PyMuPDF)
│   ├── embedder.py        # image -> CLIP vector (sentence-transformers)
│   └── index.py           # vector storage + cosine similarity search
├── data/                  # per-PDF cache (extracted images, saved indexes)
├── requirements.txt
└── LICENSE
```

## License

MIT — see [LICENSE](LICENSE). This covers the code in this repository only.

The CLIP model weights are **not bundled or redistributed** here — they're
downloaded separately by `sentence-transformers`/Hugging Face on first run,
under their own terms. OpenAI's original CLIP is MIT-licensed, but the
`sentence-transformers/clip-ViT-*` checkpoints used here don't carry an
explicit license tag on their Hugging Face model cards, so if you plan to
redistribute this tool with the weights pre-downloaded, or otherwise rely on
the weights' licensing, verify the terms yourself rather than assuming MIT.
