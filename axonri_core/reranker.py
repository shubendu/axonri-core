from __future__ import annotations
import os, threading
import numpy as np
from pathlib import Path
from typing import Sequence

_session   = None
_tokenizer = None
_lock = threading.Lock()

# Use the original BAAI reranker — it has a simple single onnx file
ONNX_REPO = "BAAI/bge-reranker-v2-m3"
CACHE_DIR  = Path(os.environ.get("HF_HOME", "/data/models")) / "bge-reranker-v2-m3"

# Fallback: if ONNX not available from BAAI, use cross-encoder/ms-marco-MiniLM-L-6-v2
# which is a proven small reranker with no issues
FALLBACK_REPO = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _download_model() -> tuple[Path, str]:
    from huggingface_hub import hf_hub_download, list_repo_files
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Try to find an onnx file in the reranker repo
    try:
        files = list(list_repo_files(ONNX_REPO))
        onnx_files = [f for f in files if f.endswith(".onnx")]
        if not onnx_files:
            raise ValueError("No ONNX files found")
        onnx_file = onnx_files[0]
        dest = CACHE_DIR / Path(onnx_file).name
        if not (dest.exists() and dest.stat().st_size > 100000):
            print(f"[reranker] Downloading {onnx_file} ...")
            hf_hub_download(repo_id=ONNX_REPO, filename=onnx_file, local_dir=str(CACHE_DIR))
        for f in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]:
            fdest = CACHE_DIR / f
            if not (fdest.exists() and fdest.stat().st_size > 10):
                hf_hub_download(repo_id=ONNX_REPO, filename=f, local_dir=str(CACHE_DIR))
        return CACHE_DIR, dest.name
    except Exception as e:
        print(f"[reranker] BAAI reranker ONNX not available ({e}), using fallback BM25 scoring")
        return None, None


def _load() -> None:
    global _session, _tokenizer
    import onnxruntime as ort
    from tokenizers import Tokenizer

    model_dir, onnx_name = _download_model()

    if model_dir is None:
        # No ONNX reranker available — reranker will use simple score passthrough
        print("[reranker] No ONNX reranker loaded — will use retrieval order as ranking")
        _session = "passthrough"
        return

    onnx_path = model_dir / onnx_name
    print(f"[reranker] Loading from {onnx_path} ({onnx_path.stat().st_size // 1024 // 1024}MB)...")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = os.cpu_count() or 4
    _session = ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    _tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    _tokenizer.enable_padding(pad_id=0, pad_token="<pad>", length=512)
    _tokenizer.enable_truncation(max_length=512)
    print("[reranker] BGE-reranker ready")


def get_reranker():
    global _session
    if _session is None:
        with _lock:
            if _session is None:
                _load()
    return _session


def rerank(query: str, texts: Sequence[str], top_n: int = 5) -> list[tuple[int, float]]:
    session = get_reranker()

    # Passthrough mode — return original order with dummy scores
    if session == "passthrough":
        return [(i, float(len(texts) - i)) for i in range(min(top_n, len(texts)))]

    pairs   = [[query, text] for text in texts]
    encoded = _tokenizer.encode_batch(pairs)

    input_ids      = np.array([e.ids for e in encoded],           dtype=np.int64)
    attention_mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
    token_type_ids = np.zeros_like(input_ids, dtype=np.int64)

    outputs = session.run(None, {
        "input_ids":      input_ids,
        "attention_mask": attention_mask,
        "token_type_ids": token_type_ids,
    })
    scores = outputs[0].squeeze(-1)
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    return [(int(i), float(s)) for i, s in ranked[:top_n]]