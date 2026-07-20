"""
PDF Image Similarity Search
----------------------------
An offline, local tool for OSINT-style workflows:
  1. Upload a PDF -> extract every embedded image.
  2. Upload a query image -> find the most visually similar images
     extracted from the PDF, ranked by similarity.

Everything runs locally. The only network access needed is the ONE-TIME
download of each open-source CLIP model on its first use; after that, no
internet connection is required.
"""

import hashlib
import os

import streamlit as st

from core.extractor import extract_images_from_pdf
from core.embedder import (
    AVAILABLE_MODELS,
    DEFAULT_MODEL_NAME,
    embed_images,
    embed_single_image,
    get_model,
)
from core.index import VectorIndex

DATA_DIR = "data"
UPLOAD_TMP = os.path.join(DATA_DIR, "_tmp_uploads")

st.set_page_config(page_title="PDF Image Similarity Search", layout="wide")


def _pdf_hash(file_bytes: bytes) -> str:
    """Stable id for a PDF's content, used to cache/reuse its index on disk."""
    return hashlib.sha256(file_bytes).hexdigest()[:16]


def _paths_for(pdf_id: str, model_name: str):
    # Each (PDF, model) combination gets its own cache dir, since different
    # models produce different, non-comparable vector spaces.
    base = os.path.join(DATA_DIR, pdf_id, model_name)
    return {
        "base": base,
        "images": os.path.join(base, "images"),
        "index": os.path.join(base, "index"),
    }


@st.cache_resource(show_spinner=False)
def cached_get_model(model_name: str):
    """
    Streamlit-cached model loader. st.cache_resource persists the loaded
    model object across reruns and across user interactions for the life of
    the server process, so switching back to a previously-used model is
    instant instead of reloading from disk.
    """
    return get_model(model_name)


def build_index_for_pdf(pdf_path: str, pdf_id: str, model_name: str, progress_cb=None) -> VectorIndex:
    paths = _paths_for(pdf_id, model_name)
    os.makedirs(paths["images"], exist_ok=True)

    if progress_cb:
        progress_cb(0.1, "Extracting embedded images from PDF...")
    extracted = extract_images_from_pdf(pdf_path, paths["images"])

    idx = VectorIndex()
    if not extracted:
        return idx  # empty

    if progress_cb:
        progress_cb(0.4, f"Embedding {len(extracted)} images with {model_name}...")
    image_paths = [e.file_path for e in extracted]
    embeddings = embed_images(image_paths, model_name=model_name)

    idx.build(embeddings, extracted, model_name=model_name)

    if progress_cb:
        progress_cb(0.9, "Saving index to disk...")
    idx.save(paths["index"])

    return idx


def load_or_build_index(pdf_bytes: bytes, model_name: str, progress_cb=None) -> tuple[VectorIndex, str]:
    pdf_id = _pdf_hash(pdf_bytes)
    paths = _paths_for(pdf_id, model_name)

    idx = VectorIndex()
    if idx.load(paths["index"]):
        if progress_cb:
            progress_cb(1.0, "Loaded cached index from disk.")
        return idx, pdf_id

    os.makedirs(UPLOAD_TMP, exist_ok=True)
    tmp_pdf_path = os.path.join(UPLOAD_TMP, f"{pdf_id}.pdf")
    with open(tmp_pdf_path, "wb") as f:
        f.write(pdf_bytes)

    idx = build_index_for_pdf(tmp_pdf_path, pdf_id, model_name, progress_cb=progress_cb)
    return idx, pdf_id


# ---------------------------------------------------------------------------
# Sidebar: model selection (always visible, so it's clear what's being used)
# ---------------------------------------------------------------------------
st.sidebar.header("⚙️ Vectorization model")

model_names = list(AVAILABLE_MODELS.keys())
model_labels = [AVAILABLE_MODELS[m]["label"] for m in model_names]

if "model_name" not in st.session_state:
    st.session_state.model_name = DEFAULT_MODEL_NAME

selected_label = st.sidebar.selectbox(
    "Model used to vectorize images",
    options=model_labels,
    index=model_names.index(st.session_state.model_name),
)
selected_model = model_names[model_labels.index(selected_label)]

if selected_model != st.session_state.model_name:
    st.session_state.model_name = selected_model
    # Force re-indexing under the new model on next run
    st.session_state.pop("index", None)
    st.session_state.pop("pdf_id", None)

st.sidebar.caption(AVAILABLE_MODELS[selected_model]["description"])
st.sidebar.markdown(
    f"**Embedding dimension:** {AVAILABLE_MODELS[selected_model]['dimension']}"
)

with st.sidebar.expander("What is this?"):
    st.write(
        "This tool converts each image into a numeric vector (an "
        "'embedding') using an open-source **CLIP** model, run fully "
        "offline on your machine. Images with similar visual content end "
        "up with similar vectors, which is how the similarity search "
        "works. Different models trade off speed for accuracy — larger "
        "models are slower but can produce more accurate rankings."
    )

# Warm the model in the background so the first search doesn't stall on
# model loading (cached — instant on subsequent reruns/model switches back).
with st.spinner(f"Loading {selected_model}..."):
    cached_get_model(selected_model)

# ---------------------------------------------------------------------------
st.title("🔎 PDF Image Similarity Search")
st.caption(
    "Extracts every embedded image from a PDF, then finds the closest visual "
    "matches to a query image you provide — fully offline, using an "
    "open-source CLIP model."
)
st.info(f"**Currently using:** {AVAILABLE_MODELS[selected_model]['label']}", icon="🧠")

# ---------------------------------------------------------------------------
# Step 1: Upload & index the PDF
# ---------------------------------------------------------------------------
st.header("1. Upload PDF")
pdf_file = st.file_uploader("Choose a PDF", type=["pdf"])

if "index" not in st.session_state:
    st.session_state.index = None
    st.session_state.pdf_id = None

if pdf_file is not None:
    pdf_bytes = pdf_file.getvalue()
    pdf_id_candidate = _pdf_hash(pdf_bytes)

    need_rebuild = (
        st.session_state.pdf_id != pdf_id_candidate
        or st.session_state.index is None
        or st.session_state.index.model_name != selected_model
    )

    if need_rebuild:
        progress_bar = st.progress(0.0)
        status = st.empty()

        def progress_cb(frac, msg):
            progress_bar.progress(frac)
            status.write(msg)

        with st.spinner("Processing PDF..."):
            idx, pdf_id = load_or_build_index(pdf_bytes, selected_model, progress_cb=progress_cb)

        st.session_state.index = idx
        st.session_state.pdf_id = pdf_id
        progress_bar.empty()
        status.empty()

    idx: VectorIndex = st.session_state.index

    if idx.is_empty():
        st.warning(
            "No embedded raster images were found in this PDF (or they were "
            "all smaller than the size filter). Vector-drawn charts/diagrams "
            "won't be picked up by this tool."
        )
    else:
        st.success(
            f"Indexed {len(idx.metadata)} images from this PDF using "
            f"**{AVAILABLE_MODELS[idx.model_name]['label']}**."
        )
        with st.expander("Preview extracted images"):
            cols = st.columns(6)
            for i, meta in enumerate(idx.metadata):
                with cols[i % 6]:
                    st.image(meta["file_path"], caption=f"p{meta['page']}", use_container_width=True)

# ---------------------------------------------------------------------------
# Step 2: Query image + search
# ---------------------------------------------------------------------------
st.header("2. Upload a query image")

query_file = st.file_uploader("Choose an image to search for", type=["png", "jpg", "jpeg", "webp"])
top_k = st.slider("Number of results", min_value=5, max_value=30, value=10)

if query_file is not None:
    if st.session_state.index is None or st.session_state.index.is_empty():
        st.error("Please upload and index a PDF first (Step 1).")
    else:
        os.makedirs(UPLOAD_TMP, exist_ok=True)
        query_path = os.path.join(UPLOAD_TMP, f"query_{query_file.name}")
        with open(query_path, "wb") as f:
            f.write(query_file.getvalue())

        col_a, col_b = st.columns([1, 3])
        with col_a:
            st.image(query_path, caption="Query image", use_container_width=True)

        with st.spinner("Embedding query and searching..."):
            query_vec = embed_single_image(query_path, model_name=selected_model)
            results = st.session_state.index.search(query_vec, top_k=top_k)

        st.subheader(f"Top {len(results)} matches")
        st.caption(f"Ranked using **{AVAILABLE_MODELS[selected_model]['label']}** embeddings.")

        n_cols = 5
        result_cols = st.columns(n_cols)
        for i, res in enumerate(results):
            with result_cols[i % n_cols]:
                st.image(res.metadata["file_path"], use_container_width=True)
                st.markdown(
                    f"**#{i + 1}** — similarity `{res.score:.3f}`  \n"
                    f"page {res.metadata['page']}"
                )

st.divider()
st.caption(
    "Tip: results are cached per PDF **and** per model under `data/`, so "
    "switching models will re-index once, then reuse the cache afterward."
)
