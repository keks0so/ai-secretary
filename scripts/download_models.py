#!/usr/bin/env python3
"""Download 8 GB profile GGUF and ONNX models into ./models/ from HuggingFace.

Usage examples:
    uv run python scripts/download_models.py --list
    uv run python scripts/download_models.py --dry-run
    uv run python scripts/download_models.py --only embeddings piper
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ModelAsset:
    key: str
    description: str
    repo_id: str
    files: tuple[str, ...]
    target_subdir: str
    approx_size_mb: int


MODEL_CATALOG: tuple[ModelAsset, ...] = (
    ModelAsset(
        key="llm",
        description="Qwen3-4B-Instruct Q4_K_M GGUF (llama-server, ~2.5 GB)",
        repo_id="Qwen/Qwen3-4B-GGUF",
        files=("Qwen3-4B-Q4_K_M.gguf",),
        target_subdir="",
        approx_size_mb=2500,
    ),
    ModelAsset(
        key="embeddings",
        description="intfloat/multilingual-e5-small INT8 ONNX (384d, ~120 MB)",
        repo_id="Xenova/multilingual-e5-small",
        files=("onnx/model_quantized.onnx", "tokenizer.json", "config.json"),
        target_subdir="multilingual-e5-small-int8-onnx",
        approx_size_mb=120,
    ),
    ModelAsset(
        key="piper",
        description="Piper TTS Russian voice ru_RU-dmitri-medium (ONNX, ~65 MB)",
        repo_id="rhasspy/piper-voices",
        files=(
            "ru/ru_RU/dmitri/medium/ru_RU-dmitri-medium.onnx",
            "ru/ru_RU/dmitri/medium/ru_RU-dmitri-medium.onnx.json",
        ),
        target_subdir="piper",
        approx_size_mb=65,
    ),
    ModelAsset(
        key="stt_tinyasr",
        description=(
            "Telegram TinyASR en-ru-uk INT4 + Silero VAD (~38 MB; "
            "build lib via scripts/build_tinyasr.sh)"
        ),
        repo_id="TelegramMessenger/TinyASR",
        files=("models/en-ru-uk.tzf.gz", "models/silero_vad.onnx.gz"),
        target_subdir="tinyasr",
        approx_size_mb=38,
    ),
)


def download_asset(asset: ModelAsset, models_dir: Path, *, dry_run: bool = False) -> list[Path]:
    target_dir = (models_dir / asset.target_subdir) if asset.target_subdir else models_dir
    if dry_run:
        planned = [target_dir / Path(f).name for f in asset.files] if asset.files else [target_dir]
        print(
            f"[dry-run] {asset.key}: {asset.repo_id} -> {target_dir} "
            f"(~{asset.approx_size_mb} MB)"
        )
        for p in planned:
            print(f"          - {p}")
        return planned

    target_dir.mkdir(parents=True, exist_ok=True)
    import gzip
    import shutil

    from huggingface_hub import hf_hub_download

    downloaded: list[Path] = []
    for filename in asset.files:
        print(f"[download] {asset.repo_id}/{filename} -> {target_dir}")
        cached_path = Path(hf_hub_download(repo_id=asset.repo_id, filename=filename))
        raw_name = Path(filename).name
        if raw_name.endswith(".gz"):
            dest = target_dir / raw_name[:-3]
            with gzip.open(cached_path, "rb") as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        else:
            dest = target_dir / raw_name
            shutil.copy2(cached_path, dest)
        downloaded.append(dest)
    return downloaded


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download local ONNX/GGUF models for PrivateDeskAI (8 GB RAM profile)."
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("./models"),
        help="Destination directory for downloaded model files (default: ./models).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=[a.key for a in MODEL_CATALOG],
        default=None,
        help="Download only selected component(s).",
    )
    parser.add_argument("--list", action="store_true", help="List available models and exit.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned downloads without downloading files.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    selected = (
        [a for a in MODEL_CATALOG if a.key in set(args.only)]
        if args.only
        else list(MODEL_CATALOG)
    )

    if args.list:
        total_mb = sum(a.approx_size_mb for a in selected)
        for asset in selected:
            print(f"- {asset.key:<14} | ~{asset.approx_size_mb:>4} MB | {asset.description}")
        print(f"Total approx size: ~{total_mb} MB")
        return 0

    for asset in selected:
        download_asset(asset, args.models_dir, dry_run=args.dry_run)

    print("Done.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
