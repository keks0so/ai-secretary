from __future__ import annotations

from pathlib import Path

import pytest

from config import AppConfig, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_example_config() -> None:
    cfg = load_config(REPO_ROOT / "config.example.yaml")

    assert isinstance(cfg, AppConfig)
    assert cfg.app.name == "PrivateDeskAI"
    assert cfg.app.memory_profile == "8gb_target"
    assert cfg.app.ram_budget_mb == 5200
    assert cfg.models.stt.engine == "parakeet_tdt_v3"
    assert cfg.models.stt.language == "ru"
    assert cfg.models.llm.model_name == "Qwen3-4B-Q4_K_M"
    assert cfg.models.llm.ctx_size == 8192
    assert cfg.models.llm.summary_chunk_tokens == 2000
    assert cfg.models.embeddings.engine == "e5-small"
    assert cfg.models.embeddings.dim == 384
    assert cfg.models.embeddings.query_prefix == "query: "
    assert cfg.models.embeddings.passage_prefix == "passage: "


def test_load_missing_config_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")
