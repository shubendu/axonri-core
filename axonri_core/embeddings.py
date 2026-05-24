from __future__ import annotations
import os, threading
import numpy as np
from pathlib import Path
from typing import Sequence

_session   = None
_tokenizer = None
_lock = threading.Lock()

REPO      = "Teradata/bge-m3"
CACHE_DIR = Path(os.environ.get("HF_HOME", "/data/models")) / "teradata-bge-m3"


def _download_model() -> Path:
    from huggingface_hub import hf_hub_download
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for repo_path, local_name in [
        ("onnx/model_int8.onnx", "model_int8.onnx"),
        ("tokenizer.json",       "tokenizer.json"),
    ]:
        dest = CACHE_DIR / local_name
        if dest.exists() and dest.stat().st_size > 10000:
            print(f"[embeddings] {local_name} already cached")
            continue
        print(f"[embeddings] Downloading {local_name} ...")
        hf_hub_download(repo_id=REPO, filename=repo_path, local_dir=str(CACHE_DIR))
        downloaded = CACHE_DIR / repo_path
        if downloaded.exists() and not dest.exists():
            downloaded.rename(dest)
        print(f"[embeddings] {local_name} ready ({dest.stat().st_size // 1024 // 1024}MB)")
    return CACHE_DIR


def _get_input_names() -> list[str]:
    """Find what inputs this ONNX model actually accepts."""
    return [inp.name for inp in _session.get_inputs()]


def _load() -> None:
    global _session, _tokenizer
    import onnxruntime as ort
    from tokenizers import Tokenizer

    model_dir = _download_model()
    onnx_path = model_dir / "model_int8.onnx"
    mb = onnx_path.stat().st_size // 1024 // 1024
    print(f"[embeddings] Loading BGE-M3 int8 ({mb}MB)...")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = os.cpu_count() or 4
    opts.inter_op_num_threads = 1
    _session = ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )

    # Log what inputs this model actually has
    input_names = _get_input_names()
    print(f"[embeddings] Model inputs: {input_names}")

    _tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    _tokenizer.enable_padding(pad_id=0, pad_token="<pad>", length=512)
    _tokenizer.enable_truncation(max_length=512)
    print("[embeddings] BGE-M3 ready")


def get_embedder():
    global _session
    if _session is None:
        with _lock:
            if _session is None:
                _load()
    return _session


def embed_texts(texts: Sequence[str]) -> list[list[float]]:
    get_embedder()
    encoded        = _tokenizer.encode_batch(list(texts))
    input_ids      = np.array([e.ids for e in encoded],           dtype=np.int64)
    attention_mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)

    # Only pass inputs the model actually accepts
    # Some ONNX models don't have token_type_ids
    input_names = _get_input_names()
    feed = {"input_ids": input_ids, "attention_mask": attention_mask}
    if "token_type_ids" in input_names:
        feed["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

    outputs = _session.run(None, feed)

    token_embeddings = outputs[0]                          # (batch, seq, 1024)
    mask   = attention_mask[:, :, None].astype(np.float32)
    pooled = (token_embeddings * mask).sum(axis=1) / mask.sum(axis=1)
    norms  = np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
    return (pooled / norms).tolist()


def embed_query(query: str) -> list[float]:
    return embed_texts([query])[0]
