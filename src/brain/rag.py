from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from storage.db import Database

if TYPE_CHECKING:
    from brain.reranker import BaseReranker

E5_DEFAULT_DIM = 384
E5_QUERY_PREFIX = "query: "
E5_PASSAGE_PREFIX = "passage: "
RRF_K = 60.0

_TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)

_SOURCE_FILTER_MAP: dict[str, tuple[str, ...]] = {
    "meetings": (
        "meeting_summary",
        "meeting_facts",
        "meeting_chapter",
        "meeting_segment",
        "calendar_event",
    ),
    "calendar": ("calendar_event",),
    "notes": ("note",),
    "action_items": ("action_item",),
}

_FACT_COMMITMENT_RE = re.compile(
    r"(?:договор|обязат|подпиш|пришл[её]м|подготов|согласу|коммерческ|"
    r"предложен|калькуляц|передад|предостав|неразглаш|nda)",
    flags=re.IGNORECASE,
)
_FACT_TIMELINE_RE = re.compile(
    r"(?:срок|дедлайн|до\s+конца|старт|выходн|недел|квартал|"
    r"январ|феврал|март|апрел|ма[йя]|июн|июл|август|сентябр|октябр|ноябр|декабр|"
    r"понедельник|вторник|среду|четверг|пятниц)",
    flags=re.IGNORECASE,
)
_FACT_CONSTRAINT_METRIC_RE = re.compile(
    r"(?:огранич|лимит|тендер|бюджет|порог|ставк|"
    r"\d+\s*(?:%|процент|тыс|млн|руб|доллар|евро|час|мест|дн|недел|месяц|лет))",
    flags=re.IGNORECASE,
)
_FACT_HYPOTHETICAL_RE = re.compile(
    r"(?:я\s+фантазиру|просто\s+фантазиру|допустим,?\s+здесь)",
    flags=re.IGNORECASE,
)


def score_factual_density(text: str) -> float:
    """Estimate [0.0, 1.0] density of concrete deadlines, commitments, limits, and metrics."""
    if not text:
        return 0.0
    score = 0.0
    if _FACT_COMMITMENT_RE.search(text):
        score += 0.35
    if _FACT_TIMELINE_RE.search(text):
        score += 0.35
    if _FACT_CONSTRAINT_METRIC_RE.search(text):
        score += 0.30
    if _FACT_HYPOTHETICAL_RE.search(text):
        score -= 0.20
    return max(0.0, min(1.0, score))


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Return float32 L2-normalized vector (or zero vector if norm is 0)."""
    arr = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0 or not np.isfinite(norm):
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / norm).astype(np.float32)


def serialize_float32(vector: np.ndarray, expected_dim: int = E5_DEFAULT_DIM) -> bytes:
    """Validate shape and pack a 1D float32 numpy vector into raw bytes for sqlite-vec."""
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    if arr.shape[0] != expected_dim:
        raise ValueError(f"Expected embedding dim {expected_dim}, got {arr.shape[0]}")
    return arr.tobytes()


def sanitize_fts5_query(query: str) -> str:
    """Sanitize arbitrary user text into a safe FTS5 MATCH expression.

    Strips FTS5 syntax operators (quotes, *, :, (), -, ^, ?, etc.) and joins
    quoted Unicode word tokens with OR so partial matches still rank via BM25.
    """
    tokens = _TOKEN_RE.findall(query)
    if not tokens:
        return ""
    seen: set[str] = set()
    unique_tokens: list[str] = []
    for tok in tokens:
        lower = tok.lower()
        if lower not in seen:
            seen.add(lower)
            unique_tokens.append(f'"{tok}"')
    return " OR ".join(unique_tokens)


class BaseEmbedder(ABC):
    """Abstract embedder enforcing E5 query/passage prefixes and L2 normalization."""

    dim: int = E5_DEFAULT_DIM
    query_prefix: str = E5_QUERY_PREFIX
    passage_prefix: str = E5_PASSAGE_PREFIX

    @abstractmethod
    def _encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Encode already-prefixed texts into float32 array of shape (len(texts), dim)."""

    def embed_passage(self, text: str) -> np.ndarray:
        prefixed = f"{self.passage_prefix}{text}"
        vec = self._encode_texts([prefixed])[0]
        return l2_normalize(vec)

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        prefixed = [f"{self.passage_prefix}{t}" for t in texts]
        vecs = self._encode_texts(prefixed)
        return np.stack([l2_normalize(v) for v in vecs], axis=0)

    def embed_query(self, query: str) -> np.ndarray:
        prefixed = f"{self.query_prefix}{query}"
        vec = self._encode_texts([prefixed])[0]
        return l2_normalize(vec)


class OnnxE5Embedder(BaseEmbedder):
    """ONNX Runtime embedder for intfloat/multilingual-e5-small (384d, no PyTorch)."""

    def __init__(
        self,
        model_dir: str | Path,
        dim: int = E5_DEFAULT_DIM,
        query_prefix: str = E5_QUERY_PREFIX,
        passage_prefix: str = E5_PASSAGE_PREFIX,
        max_length: int = 512,
        providers: list[str] | None = None,
    ) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.model_dir = Path(model_dir)
        self.dim = dim
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.max_length = max_length

        onnx_path = self._resolve_onnx_path(self.model_dir)
        tokenizer_path = self.model_dir / "tokenizer.json"
        if not tokenizer_path.exists():
            raise FileNotFoundError(f"tokenizer.json not found in {self.model_dir}")

        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self._tokenizer.enable_truncation(max_length=self.max_length)
        self._tokenizer.enable_padding(pad_id=1, pad_token="<pad>")

        session_providers = providers or ["CPUExecutionProvider"]
        self._session = ort.InferenceSession(str(onnx_path), providers=session_providers)
        self._input_names = {inp.name for inp in self._session.get_inputs()}

    @staticmethod
    def _resolve_onnx_path(model_dir: Path) -> Path:
        candidates = [
            model_dir / "model_quantized.onnx",
            model_dir / "model_int8.onnx",
            model_dir / "model.onnx",
            model_dir / "onnx" / "model_quantized.onnx",
            model_dir / "onnx" / "model.onnx",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"No ONNX model file found in {model_dir}")

    def _encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        encodings = self._tokenizer.encode_batch(list(texts))
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)

        ort_inputs: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self._input_names:
            ort_inputs["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        outputs = self._session.run(None, ort_inputs)
        last_hidden = np.asarray(outputs[0], dtype=np.float32)

        # Mean pooling with attention mask (standard for E5)
        mask_expanded = attention_mask[:, :, None].astype(np.float32)
        summed = np.sum(last_hidden * mask_expanded, axis=1)
        counts = np.clip(np.sum(mask_expanded, axis=1), a_min=1e-9, a_max=None)
        pooled = summed / counts
        return pooled.astype(np.float32)


class LocalFallbackEmbedder(BaseEmbedder):
    """Lightweight char-trigram hashing embedder (384d) used when E5 ONNX weights aren't on disk."""

    def __init__(
        self,
        dim: int = E5_DEFAULT_DIM,
        query_prefix: str = E5_QUERY_PREFIX,
        passage_prefix: str = E5_PASSAGE_PREFIX,
    ) -> None:
        self.dim = dim
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix

    def _encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        import hashlib

        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, raw in enumerate(texts):
            # Strip E5 prefix before hashing n-grams so query & passage share vector space
            text = raw
            for pref in (self.query_prefix, self.passage_prefix):
                if text.startswith(pref):
                    text = text[len(pref) :]
                    break
            tokens = _TOKEN_RE.findall(text.lower().replace("ё", "е"))
            for tok in tokens:
                grams = [tok]
                if len(tok) >= 3:
                    grams.extend(tok[i : i + 3] for i in range(len(tok) - 2))
                for g in grams:
                    digest = hashlib.blake2b(g.encode("utf-8"), digest_size=4).digest()
                    bucket = int.from_bytes(digest, "little") % self.dim
                    out[row_idx, bucket] += 1.0
        return out


def create_embedder(
    model_path: str | Path,
    *,
    dim: int = E5_DEFAULT_DIM,
    query_prefix: str = E5_QUERY_PREFIX,
    passage_prefix: str = E5_PASSAGE_PREFIX,
    allow_fallback: bool = True,
) -> BaseEmbedder:
    """Instantiate OnnxE5Embedder if weights exist, else fall back cleanly."""
    path = Path(model_path)
    if path.exists() and (path / "tokenizer.json").exists():
        try:
            return OnnxE5Embedder(
                model_dir=path,
                dim=dim,
                query_prefix=query_prefix,
                passage_prefix=passage_prefix,
            )
        except FileNotFoundError:
            if not allow_fallback:
                raise
    elif not allow_fallback:
        raise FileNotFoundError(f"E5 ONNX model directory not found: {path}")
    return LocalFallbackEmbedder(dim=dim, query_prefix=query_prefix, passage_prefix=passage_prefix)


@dataclass(slots=True)
class RagSearchResult:
    chunk_id: int
    source_type: str
    source_id: str
    title: str
    content: str
    metadata: dict[str, Any]
    rrf_score: float
    vec_rank: int | None
    fts_rank: int | None


class HybridRagStore:
    """Hybrid FTS5 (BM25) + sqlite-vec (cosine) RAG store combined via RRF."""

    def __init__(
        self,
        db: Database,
        embedder: BaseEmbedder,
        embedding_dim: int = E5_DEFAULT_DIM,
        *,
        reranker: BaseReranker | None = None,
        rerank_candidates_k: int = 12,
    ) -> None:
        if embedder.dim != embedding_dim:
            raise ValueError(
                f"Embedder dim ({embedder.dim}) does not match store dim ({embedding_dim})"
            )
        self.db = db
        self.embedder = embedder
        self.embedding_dim = embedding_dim
        self.reranker = reranker
        self.rerank_candidates_k = max(4, int(rerank_candidates_k))

    def index_chunk(
        self,
        source_type: str,
        source_id: str,
        title: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Insert a chunk into rag_chunks (triggering FTS5) and rag_chunks_vec."""
        text_for_embedding = f"{title}\n{content}".strip() if title else content
        embedding = self.embedder.embed_passage(text_for_embedding)
        embedding_bytes = serialize_float32(embedding, expected_dim=self.embedding_dim)
        meta_json = json.dumps(metadata or {}, ensure_ascii=False)

        with self.db.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO rag_chunks (source_type, source_id, title, content, metadata_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (source_type, source_id, title, content, meta_json),
            )
            chunk_id = int(cur.lastrowid)
            conn.execute(
                "INSERT INTO rag_chunks_vec (chunk_id, embedding) VALUES (?, ?)",
                (chunk_id, embedding_bytes),
            )
        return chunk_id

    def delete_source_chunks(self, source_type: str, source_id: str) -> int:
        """Delete all chunks (and vectors) belonging to a given source."""
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT id FROM rag_chunks WHERE source_type = ? AND source_id = ?",
                (source_type, source_id),
            ).fetchall()
            chunk_ids = [int(r["id"]) for r in rows]
            if not chunk_ids:
                return 0
            placeholders = ",".join("?" for _ in chunk_ids)
            conn.execute(
                f"DELETE FROM rag_chunks_vec WHERE chunk_id IN ({placeholders})",
                chunk_ids,
            )
            conn.execute(
                f"DELETE FROM rag_chunks WHERE id IN ({placeholders})",
                chunk_ids,
            )
            return len(chunk_ids)

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidates_k: int = 20,
        source_filter: str = "all",
        date_from: str | None = None,
        use_reranker: bool = True,
    ) -> list[RagSearchResult]:
        """Execute hybrid FTS5 + sqlite-vec RRF search, refined by optional ONNX cross-encoder."""
        if not query.strip() or top_k <= 0:
            return []

        fetch_limit = (
            max(top_k, self.rerank_candidates_k)
            if (self.reranker is not None and use_reranker)
            else top_k
        )
        effective_candidates_k = max(candidates_k, fetch_limit)

        query_vec = self.embedder.embed_query(query)
        query_vec_bytes = serialize_float32(query_vec, expected_dim=self.embedding_dim)
        fts_query = sanitize_fts5_query(query)

        filter_clauses: list[str] = []
        filter_params: list[Any] = []

        if source_filter != "all":
            allowed_types = _SOURCE_FILTER_MAP.get(source_filter)
            if allowed_types is None:
                raise ValueError(f"Unsupported source_filter: {source_filter}")
            placeholders = ",".join("?" for _ in allowed_types)
            filter_clauses.append(f"c.source_type IN ({placeholders})")
            filter_params.extend(allowed_types)

        if date_from:
            filter_clauses.append(
                "COALESCE(json_extract(c.metadata_json, '$.date'), "
                "substr(c.created_at, 1, 10)) >= ?"
            )
            filter_params.append(date_from)

        where_sql = f"WHERE {' AND '.join(filter_clauses)}" if filter_clauses else ""

        if fts_query:
            sql = f"""
            WITH vec_matches AS (
                SELECT
                    chunk_id AS id,
                    row_number() OVER (ORDER BY distance ASC) AS rank_num,
                    distance
                FROM rag_chunks_vec
                WHERE embedding MATCH ?
                  AND k = ?
            ),
            fts_matches AS (
                SELECT
                    rowid AS id,
                    row_number() OVER (ORDER BY rank ASC) AS rank_num,
                    rank AS fts_score
                FROM rag_chunks_fts
                WHERE rag_chunks_fts MATCH ?
                ORDER BY rank ASC
                LIMIT ?
            )
            SELECT
                c.id,
                c.source_type,
                c.source_id,
                c.title,
                c.content,
                c.metadata_json,
                v.rank_num AS vec_rank,
                f.rank_num AS fts_rank,
                (
                    COALESCE(1.0 / ({RRF_K} + v.rank_num), 0.0) +
                    COALESCE(1.0 / ({RRF_K} + f.rank_num), 0.0)
                ) AS rrf_score
            FROM vec_matches v
            FULL OUTER JOIN fts_matches f ON v.id = f.id
            JOIN rag_chunks c ON c.id = COALESCE(v.id, f.id)
            {where_sql}
            ORDER BY rrf_score DESC, c.id ASC
            LIMIT ?;
            """
            params: list[Any] = [
                query_vec_bytes,
                effective_candidates_k,
                fts_query,
                effective_candidates_k,
                *filter_params,
                fetch_limit,
            ]
        else:
            sql = f"""
            WITH vec_matches AS (
                SELECT
                    chunk_id AS id,
                    row_number() OVER (ORDER BY distance ASC) AS rank_num,
                    distance
                FROM rag_chunks_vec
                WHERE embedding MATCH ?
                  AND k = ?
            )
            SELECT
                c.id,
                c.source_type,
                c.source_id,
                c.title,
                c.content,
                c.metadata_json,
                v.rank_num AS vec_rank,
                NULL AS fts_rank,
                (1.0 / ({RRF_K} + v.rank_num)) AS rrf_score
            FROM vec_matches v
            JOIN rag_chunks c ON c.id = v.id
            {where_sql}
            ORDER BY rrf_score DESC, c.id ASC
            LIMIT ?;
            """
            params = [query_vec_bytes, effective_candidates_k, *filter_params, fetch_limit]

        with self.db.connection() as conn:
            rows = conn.execute(sql, params).fetchall()

        results = [
            RagSearchResult(
                chunk_id=int(row["id"]),
                source_type=row["source_type"],
                source_id=row["source_id"],
                title=row["title"],
                content=row["content"],
                metadata=json.loads(row["metadata_json"]),
                rrf_score=float(row["rrf_score"]),
                vec_rank=int(row["vec_rank"]) if row["vec_rank"] is not None else None,
                fts_rank=int(row["fts_rank"]) if row["fts_rank"] is not None else None,
            )
            for row in rows
        ]
        if self.reranker is not None and use_reranker and len(results) > 1:
            return self.reranker.rerank(query, results, top_k=top_k)
        return results[:top_k]

    def search_within_source(
        self,
        source_id: str,
        query: str,
        *,
        source_types: Sequence[str] = ("meeting_segment",),
        top_k: int = 3,
        fact_boost: float = 0.0,
        use_reranker: bool = True,
    ) -> list[RagSearchResult]:
        """Rank chunks strictly inside one `source_id` by cosine similarity + factual boost."""
        if not source_id or not query.strip() or top_k <= 0 or not source_types:
            return []

        placeholders = ",".join("?" for _ in source_types)
        with self.db.connection() as conn:
            chunk_rows = conn.execute(
                f"""
                SELECT id, source_type, source_id, title, content, metadata_json
                FROM rag_chunks
                WHERE source_id = ? AND source_type IN ({placeholders})
                ORDER BY id ASC
                """,
                [source_id, *source_types],
            ).fetchall()
            if not chunk_rows:
                return []

            chunk_ids = [int(r["id"]) for r in chunk_rows]
            id_placeholders = ",".join("?" for _ in chunk_ids)
            vec_rows = conn.execute(
                "SELECT chunk_id, embedding FROM rag_chunks_vec "
                f"WHERE chunk_id IN ({id_placeholders})",
                chunk_ids,
            ).fetchall()

        vec_map: dict[int, np.ndarray] = {}
        for vr in vec_rows:
            blob = vr["embedding"]
            if blob is not None:
                vec = np.frombuffer(blob, dtype=np.float32)
                if vec.shape[0] == self.embedding_dim:
                    vec_map[int(vr["chunk_id"])] = vec

        query_vec = self.embedder.embed_query(query)
        q_stems = {
            tok.lower().replace("ё", "е")[:5]
            for tok in _TOKEN_RE.findall(query)
            if len(tok) >= 3
        }

        scored: list[tuple[float, Any]] = []
        for row in chunk_rows:
            cid = int(row["id"])
            vec = vec_map.get(cid)
            cos_sim = float(np.dot(vec, query_vec)) if vec is not None else 0.0
            lex_bonus = 0.0
            if q_stems:
                chunk_text = f"{row['title']} {row['content']}".lower().replace("ё", "е")
                chunk_stems = {
                    tok[:5] for tok in _TOKEN_RE.findall(chunk_text) if len(tok) >= 3
                }
                overlap = len(q_stems & chunk_stems) / float(len(q_stems))
                lex_bonus = 0.08 * overlap
            bonus = fact_boost * score_factual_density(row["content"]) if fact_boost > 0.0 else 0.0
            # Give pre-extracted meeting_facts / meeting_chapter a small priority tie-breaker
            type_bonus = (
                0.03
                if row["source_type"] == "meeting_facts"
                else (0.02 if row["source_type"] == "meeting_chapter" else 0.0)
            )
            scored.append((cos_sim + lex_bonus + bonus + type_bonus, row))

        scored.sort(key=lambda item: item[0], reverse=True)
        pool_k = (
            max(top_k, self.rerank_candidates_k)
            if (self.reranker is not None and use_reranker)
            else top_k
        )
        out: list[RagSearchResult] = []
        for rank_idx, (score, row) in enumerate(scored[:pool_k], start=1):
            out.append(
                RagSearchResult(
                    chunk_id=int(row["id"]),
                    source_type=row["source_type"],
                    source_id=row["source_id"],
                    title=row["title"],
                    content=row["content"],
                    metadata=json.loads(row["metadata_json"]),
                    rrf_score=float(score),
                    vec_rank=rank_idx,
                    fts_rank=None,
                )
            )
        if self.reranker is not None and use_reranker and len(out) > 1:
            return self.reranker.rerank(query, out, top_k=top_k)
        return out[:top_k]
