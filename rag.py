"""Document parsing, chunking, embeddings, ingestion and workspace-scoped retrieval."""
import logging
import re
import zlib
from pathlib import Path

import numpy as np
from pypdf import PdfReader

import config
from db import execute, query_all

log = logging.getLogger(__name__)

EMBEDDING_DIM = 384  # all-MiniLM-L6-v2 output size (also used by the offline test backend)
_embedder = None


# ----------------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------------
def parse_document(path, ext):
    """Return a list of (page_number, text). .txt/.md are treated as a single page."""
    ext = ext.lower().lstrip(".")
    if ext == "pdf":
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise ValueError("Encrypted PDFs are not supported.")
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((number, text))
        return pages
    if ext in ("txt", "md"):
        text = Path(path).read_text(encoding="utf-8").strip()
        return [(1, text)] if text else []
    raise ValueError(f"Unsupported file type: {ext}")


# ----------------------------------------------------------------------------
# Chunking
# ----------------------------------------------------------------------------
def chunk_pages(pages, chunk_size=None, chunk_overlap=None):
    """Split page text into overlapping character windows, preferring whitespace boundaries.

    Returns dicts with page_number, chunk_index (global within the document) and content.
    """
    chunk_size = chunk_size or config.CHUNK_SIZE
    chunk_overlap = config.CHUNK_OVERLAP if chunk_overlap is None else chunk_overlap
    if chunk_overlap >= chunk_size:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")

    chunks, index = [], 0
    for page_number, raw in pages:
        text = re.sub(r"[ \t]+", " ", raw)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        n, start = len(text), 0
        while start < n:
            end = min(start + chunk_size, n)
            if end < n:  # try to end on a newline/space in the last 20% of the window
                window_start = start + int(chunk_size * 0.8)
                cut = max(text.rfind("\n", window_start, end), text.rfind(" ", window_start, end))
                if cut > start:
                    end = cut
            piece = text[start:end].strip()
            if piece:
                chunks.append({"page_number": page_number, "chunk_index": index, "content": piece})
                index += 1
            if end >= n:
                break
            start = max(end - chunk_overlap, start + 1)
    return chunks


# ----------------------------------------------------------------------------
# Embeddings
# ----------------------------------------------------------------------------
def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer  # imported lazily (slow import)

        log.info("Loading embedding model %s", config.EMBEDDING_MODEL)
        _embedder = SentenceTransformer(config.EMBEDDING_MODEL)
    return _embedder


def _hashing_embed(texts):
    """Deterministic bag-of-words hashing embedder. Offline TEST backend only."""
    out = np.zeros((len(texts), EMBEDDING_DIM), dtype=np.float32)
    for i, text in enumerate(texts):
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            out[i, zlib.crc32(token.encode("utf-8")) % EMBEDDING_DIM] += 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return out / norms


def embed_texts(texts):
    """Return an (n, dim) float32 matrix of L2-normalised embeddings (dot product == cosine)."""
    if config.EMBEDDING_BACKEND == "hashing":
        return _hashing_embed(texts)
    vectors = get_embedder().encode(
        texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
    )
    return vectors.astype(np.float32)


def warm_up():
    """Load the model once at startup so the first user request is fast."""
    if config.EMBEDDING_BACKEND != "hashing":
        try:
            embed_texts(["warm up"])
        except Exception:  # noqa: BLE001 - never block app start-up
            log.exception("Embedding model warm-up failed")


# ----------------------------------------------------------------------------
# Ingestion
# ----------------------------------------------------------------------------
def ingest_document(conn, document_id, workspace_id, path, ext):
    """Parse -> chunk -> embed -> store. Sets documents.status to 'ready' or 'failed'."""
    try:
        pages = parse_document(path, ext)
        if not pages:
            raise ValueError("No extractable text found (is this a scanned PDF?).")
        chunks = chunk_pages(pages)
        vectors = embed_texts([c["content"] for c in chunks])
        rows = [
            (document_id, workspace_id, c["page_number"], c["chunk_index"], c["content"], vectors[i].tobytes())
            for i, c in enumerate(chunks)
        ]
        with conn:  # one transaction: chunks + status flip succeed or fail together
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            conn.executemany(
                "INSERT INTO chunks (document_id, workspace_id, page_number, chunk_index, content, embedding) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                rows,
            )
            conn.execute(
                "UPDATE documents SET status = 'ready', chunk_count = ?, error_message = NULL WHERE id = ?",
                (len(rows), document_id),
            )
        return len(rows)
    except Exception as exc:  # noqa: BLE001 - record any failure on the document row
        log.exception("Ingestion failed for document %s", document_id)
        execute(
            conn,
            "UPDATE documents SET status = 'failed', error_message = ? WHERE id = ?",
            (str(exc)[:500], document_id),
        )
        return 0


# ----------------------------------------------------------------------------
# Retrieval
# ----------------------------------------------------------------------------
def retrieve(conn, workspace_id, question, top_k=None):
    """Top-K chunks by cosine similarity, strictly limited to one workspace's ready documents."""
    top_k = top_k or config.TOP_K
    rows = query_all(
        conn,
        "SELECT c.id, c.document_id, c.page_number, c.chunk_index, c.content, c.embedding, d.filename "
        "FROM chunks c JOIN documents d ON d.id = c.document_id "
        "WHERE c.workspace_id = ? AND d.workspace_id = ? AND d.status = 'ready'",
        (workspace_id, workspace_id),
    )
    if not rows:
        return []
    query_vec = embed_texts([question])[0]
    rows = [r for r in rows if len(r["embedding"]) == query_vec.nbytes]  # skip other-model vectors
    if not rows:
        return []
    matrix = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
    scores = matrix @ query_vec
    order = np.argsort(-scores)[:top_k]
    return [
        {
            "chunk_id": rows[i]["id"],
            "document_id": rows[i]["document_id"],
            "filename": rows[i]["filename"],
            "page_number": rows[i]["page_number"],
            "chunk_index": rows[i]["chunk_index"],
            "content": rows[i]["content"],
            "score": round(float(scores[i]), 4),
        }
        for i in order
    ]
