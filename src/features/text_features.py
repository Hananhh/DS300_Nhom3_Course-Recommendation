"""Trích xuất đặc trưng văn bản tiếng Việt: TF-IDF, Dense Embeddings, PhoBERT-Sentiment và Semantic KG."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def build_tfidf_matrix(
    courses_df: pd.DataFrame,
    text_col: str = "text_segmented",
    stopwords: Optional[Set[str]] = None,
    max_features: int = 8000,
    ngram_range: Tuple[int, int] = (1, 2),
    min_df: int = 2,
    max_df: float = 0.85,
) -> Tuple[sparse.csr_matrix, TfidfVectorizer]:
    """Xây ma trận TF-IDF chuẩn hóa L2 từ văn bản khóa học đã tách từ tiếng Việt."""
    texts = courses_df[text_col].fillna("").astype(str).tolist()
    sw_list = sorted(stopwords) if stopwords else None
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        stop_words=sw_list,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w+\b",
    )
    mat = vectorizer.fit_transform(texts).astype(np.float32)
    mat = normalize(mat, norm="l2", axis=1)
    return mat.tocsr(), vectorizer


def extract_dense_embeddings(
    courses_df: pd.DataFrame,
    model_name: str,
    text_col: str = "text_full",
    cache_path: Optional[Path] = None,
    batch_size: int = 32,
    max_length: Optional[int] = None,
    device: str = "auto",
) -> np.ndarray:
    """Trích xuất embedding ngữ nghĩa (BGE-M3 hoặc vietnamese-bi-encoder), chuẩn hóa L2 và cache ra đĩa."""
    cache_file = Path(cache_path) if cache_path is not None else None
    if cache_file is not None and cache_file.exists():
        arr = np.load(cache_file).astype(np.float32)
        if arr.shape[0] == len(courses_df):
            return arr

    import torch
    from sentence_transformers import SentenceTransformer

    dev = "cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device)
    model_kwargs = {"torch_dtype": torch.float16} if dev == "cuda" else {}
    model = SentenceTransformer(model_name, device=dev, model_kwargs=model_kwargs)
    if max_length is not None:
        model.max_seq_length = max_length

    texts = courses_df[text_col].fillna("").astype(str).tolist()
    embs = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, embs.astype(np.float16))
    return embs


def _split_signature(df: pd.DataFrame) -> str:
    """Tạo mã băm duy nhất cho danh sách (user_id, course_id) nhằm tránh dùng nhầm cache giữa các split."""
    pairs = (df["user_id"].astype(str) + "|" + df["course_id"].astype(str)).tolist()
    digest = hashlib.sha256("\n".join(pairs).encode("utf-8")).hexdigest()[:12]
    return f"{len(df)}_{digest}"


def extract_review_sentiment_weights(
    train_df: pd.DataFrame,
    model_name: str = "wonrax/phobert-base-vietnamese-sentiment",
    cache_path: Optional[Path] = None,
    batch_size: int = 64,
    max_length: int = 256,
    device: str = "auto",
) -> np.ndarray:
    """Chấm điểm cảm xúc review tiếng Việt CHỈ TRÊN TẬP TRAIN (Zero-Leakage).

    Quy tắc ánh xạ điểm mềm:
    - Dòng chỉ chấm sao không viết chữ (has_text_review == 0): trọng số trung tính = 1.0.
    - Dòng có chữ: s = P(POS) - P(NEG) thuộc [-1, 1].
        * s >= 0 -> w = 1.0 + 0.2 * s  (tối đa 1.2: nhấn mạnh review khen thật tâm)
        * s < 0  -> w = 1.0 + 0.4 * s  (tối thiểu 0.6: giảm nhẹ review 4-5* nhưng chê trong nội dung)
    """
    sig = _split_signature(train_df)
    cache_file = Path(cache_path) if cache_path is not None else None
    meta_file = cache_file.with_suffix(".sig") if cache_file is not None else None
    if cache_file is not None and cache_file.exists() and meta_file is not None and meta_file.exists():
        if meta_file.read_text(encoding="utf-8").strip() == sig:
            cached = np.load(cache_file).astype(np.float32)
            if len(cached) == len(train_df):
                return cached

    weights = np.ones(len(train_df), dtype=np.float32)
    has_text = (
        train_df["has_text_review"].fillna(0).to_numpy(dtype=np.int64) == 1
        if "has_text_review" in train_df.columns
        else train_df["review_content"].fillna("").astype(str).str.strip().str.len().to_numpy() > 0
    )
    text_indices = np.where(has_text)[0]
    if len(text_indices) == 0:
        return weights

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dev = torch.device(
        "cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device)
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(dev)
    model.eval()

    # Xác định chỉ số nhãn POS/NEG trực tiếp từ cấu hình mô hình
    id2label = {int(k): str(v).upper() for k, v in model.config.id2label.items()}
    pos_idx = next((idx for idx, lbl in id2label.items() if "POS" in lbl), 1)
    neg_idx = next((idx for idx, lbl in id2label.items() if "NEG" in lbl), 0)

    texts = train_df["review_content"].iloc[text_indices].fillna("").astype(str).tolist()
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_txt = texts[start : start + batch_size]
            enc = tokenizer(
                batch_txt,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(dev)
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            s = probs[:, pos_idx] - probs[:, neg_idx]
            w_batch = np.where(s >= 0.0, 1.0 + 0.2 * s, 1.0 + 0.4 * s).astype(np.float32)
            weights[text_indices[start : start + batch_size]] = np.clip(w_batch, 0.6, 1.2)

    if cache_file is not None and meta_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, weights)
        meta_file.write_text(sig, encoding="utf-8")
    return weights


def augment_kg_with_semantic_edges(
    kg_df: pd.DataFrame,
    course_ids: Sequence[str],
    embeddings: np.ndarray,
    top_k: int = 5,
    min_sim: float = 0.75,
) -> pd.DataFrame:
    """Bổ sung cạnh ngữ nghĩa (course_a, 'similar_to', course_b) vào KG từ embedding nội dung tĩnh.

    Chỉ dùng embedding mô tả khóa học (không dùng tương tác), nên hợp lệ tuyệt đối cho Item Cold-Start.
    """
    embs = normalize(np.asarray(embeddings, dtype=np.float32), norm="l2", axis=1)
    sim_mat = embs @ embs.T
    np.fill_diagonal(sim_mat, -1.0)

    n_items = len(course_ids)
    k_eff = min(top_k, max(1, n_items - 1))
    rows = []
    for i in range(n_items):
        row = sim_mat[i]
        top_idx = np.argpartition(-row, k_eff - 1)[:k_eff]
        top_idx = top_idx[np.argsort(-row[top_idx])]
        src = str(course_ids[i])
        for j in top_idx:
            if float(row[j]) >= min_sim:
                rows.append((src, "similar_to", str(course_ids[int(j)])))

    if not rows:
        return kg_df.copy()

    sem_df = pd.DataFrame(rows, columns=["head", "relation", "tail"])
    combined = pd.concat([kg_df[["head", "relation", "tail"]], sem_df], ignore_index=True)
    return combined.drop_duplicates().reset_index(drop=True)
