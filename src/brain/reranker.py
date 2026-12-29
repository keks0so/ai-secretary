from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from brain.rag import RagSearchResult
    from config import RerankerModelConfig

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[^\W_]{3,}", flags=re.UNICODE)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


class BaseReranker(ABC):
    """Cross-encoder reranker interface for refining hybrid RAG candidates."""

    @abstractmethod
    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float]:
        """Return relevance scores in [0.0, 1.0] for each (query, passage) pair."""

    def rerank(
        self,
        query: str,
        results: list[RagSearchResult],
        *,
        top_k: int,
    ) -> list[RagSearchResult]:
        """Re-score candidate `RagSearchResult` items and return top `top_k`."""
        if not results or top_k <= 0 or not query.strip():
            return results[: max(0, top_k)]

        passages = [f"{r.title}\n{r.content}".strip() if r.title else r.content for r in results]
        ce_scores = self.score_pairs(query, passages)

        max_base = max((r.rrf_score for r in results), default=1.0) or 1.0
        rescored: list[tuple[float, RagSearchResult]] = []
        for res, ce in zip(results, ce_scores, strict=True):
            norm_base = max(0.0, res.rrf_score / max_base)
            # Cross-encoder drives ordering; tiny 5% hybrid tie-breaker keeps stability
            combined = 0.95 * float(ce) + 0.05 * norm_base
            res.rrf_score = combined
            rescored.append((combined, res))

        rescored.sort(key=lambda pair: pair[0], reverse=True)
        # Preserve source-type diversity: cap secondary summaries/chapters to <= 2 when
        # verbatim `meeting_segment` chunks are present, so exact quotes never get crowded out!
        has_segments = any(item.source_type == "meeting_segment" for _, item in rescored)
        if not has_segments or top_k <= 2:
            return [item for _, item in rescored[:top_k]]

        selected: list[RagSearchResult] = []
        overflow: list[RagSearchResult] = []
        chapter_count = 0
        max_chapters = max(1, top_k // 2)
        for _, item in rescored:
            if item.source_type in {"meeting_chapter", "meeting_summary"}:
                if chapter_count >= max_chapters:
                    overflow.append(item)
                    continue
                chapter_count += 1
            selected.append(item)
            if len(selected) >= top_k:
                break
        if len(selected) < top_k:
            selected.extend(overflow[: top_k - len(selected)])
        return selected

    def unload(self) -> None:  # noqa: B027
        """Optional hook to release model memory."""


class OnnxCrossEncoderReranker(BaseReranker):
    """Zero-PyTorch multilingual ONNX Runtime INT8 cross-encoder (e.g. BGE-M3 EN-RU)."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        max_length: int = 512,
        threads: int = 4,
    ) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.model_dir = Path(model_dir)
        self.max_length = max_length
        self.threads = max(1, int(threads))

        onnx_path = self._resolve_onnx_path(self.model_dir)
        tokenizer_path = self.model_dir / "tokenizer.json"
        if not tokenizer_path.exists():
            raise FileNotFoundError(f"tokenizer.json not found in {self.model_dir}")

        pad_id = 1
        pad_token = "<pad>"
        cfg_path = self.model_dir / "config.json"
        if cfg_path.exists():
            try:
                cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
                if cfg_data.get("pad_token_id") is not None:
                    pad_id = int(cfg_data["pad_token_id"])
            except Exception:
                pass

        self._tokenizer: Any = Tokenizer.from_file(str(tokenizer_path))
        self._tokenizer.enable_truncation(max_length=self.max_length)
        self._tokenizer.enable_padding(pad_id=pad_id, pad_token=pad_token)

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = self.threads
        sess_options.inter_op_num_threads = 1
        # Disable arena pre-allocation to stay lean under the 8 GB RAM ceiling
        sess_options.enable_cpu_mem_arena = False
        sess_options.enable_mem_pattern = False

        self._session: Any = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {inp.name for inp in self._session.get_inputs()}
        logger.info("Loaded ONNX Cross-Encoder reranker from %s", onnx_path)

    @staticmethod
    def _resolve_onnx_path(model_dir: Path) -> Path:
        candidates = [
            model_dir / "model.int8.onnx",
            model_dir / "model_int8.onnx",
            model_dir / "model_quantized.onnx",
            model_dir / "model.onnx",
            model_dir / "onnx" / "model.int8.onnx",
            model_dir / "onnx" / "model_int8.onnx",
            model_dir / "onnx" / "model_quantized.onnx",
            model_dir / "onnx" / "model.onnx",
        ]
        for cand in candidates:
            if cand.exists():
                return cand
        found = sorted(model_dir.rglob("*.onnx"))
        if found:
            return found[0]
        raise FileNotFoundError(f"No ONNX reranker weights found in {model_dir}")

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages or self._session is None or self._tokenizer is None:
            return [0.0 for _ in passages]

        q_clean = query.strip()[:500]
        pairs = [(q_clean, (p or "").strip()[:1600]) for p in passages]
        encodings = self._tokenizer.encode_batch(pairs)

        input_ids = np.asarray([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.asarray([e.attention_mask for e in encodings], dtype=np.int64)

        feed: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = np.asarray([e.type_ids for e in encodings], dtype=np.int64)

        outputs = self._session.run(None, feed)
        logits = np.asarray(outputs[0], dtype=np.float32)
        if logits.ndim == 2 and logits.shape[1] >= 2:
            # 2-class cross-encoder: positive class logit
            scores = _sigmoid(logits[:, 1] - logits[:, 0])
        else:
            scores = _sigmoid(logits.reshape(-1))
        return [float(s) for s in scores]

    def unload(self) -> None:
        self._session = None
        self._tokenizer = None


class LexicalOverlapReranker(BaseReranker):
    """Lightweight deterministic reranker for unit tests / offline CI without ONNX weights."""

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float]:
        q_stems = {t.lower().replace("ё", "е")[:5] for t in _TOKEN_RE.findall(query)}
        if not q_stems:
            return [0.0 for _ in passages]
        scores: list[float] = []
        for p in passages:
            p_stems = {t.lower().replace("ё", "е")[:5] for t in _TOKEN_RE.findall(p)}
            scores.append(len(q_stems & p_stems) / float(len(q_stems)))
        return scores


def create_reranker(config: RerankerModelConfig) -> BaseReranker | None:
    """Instantiate configured ONNX cross-encoder reranker if enabled and weights exist."""
    if not config.enabled or config.engine == "none":
        return None
    path = Path(config.model_path)
    if not path.exists() or not (path / "tokenizer.json").exists():
        logger.info("Reranker weights not found at %s; running without cross-encoder", path)
        return None
    try:
        return OnnxCrossEncoderReranker(
            model_dir=path,
            max_length=config.max_length,
            threads=config.threads,
        )
    except Exception as exc:
        logger.warning("Failed to initialize ONNX reranker at %s: %s", path, exc)
        return None
