from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSection(BaseModel):
    name: str = "PrivateDeskAI"
    timezone: str = "Europe/Moscow"
    location_city: str | None = None
    location_lat: float | None = None
    location_lon: float | None = None
    data_dir: Path = Path("./data")
    obsidian_export_dir: Path | None = None
    memory_profile: str = "8gb_target"
    ram_budget_mb: int = Field(default=5200, gt=0)


class AudioSection(BaseModel):
    sample_rate: int = 16000
    frame_ms: int = 32
    mic_device: str | int = "default"
    loopback_device: str | int | None = None
    output_device: str | int = "default"
    ducking_volume: float = Field(default=0.15, ge=0.0, le=1.0)
    vad_silence_ms: int = 650
    meeting_chunk_target_sec: int = 25
    meeting_chunk_max_sec: int = 35


class WakeWordModelConfig(BaseModel):
    engine: Literal["name_gate", "openwakeword", "push_to_talk"] = "openwakeword"
    assistant_name: str = "Виктор"
    aliases: list[str] = Field(default_factory=lambda: ["виктор", "витя", "викторыч"])
    armed_window_sec: float = Field(default=8.0, ge=1.0, le=30.0)
    post_tts_cooldown_sec: float = Field(default=0.8, ge=0.0, le=5.0)
    model_path: Path = Path("./models/wakeword/hey_jarvis.onnx")
    threshold: float = Field(default=0.55, ge=0.0, le=1.0)


class SttModelConfig(BaseModel):
    engine: Literal["tinyasr", "faster_whisper"] = "tinyasr"
    language: str = "ru"
    tinyasr_dir: Path = Path("./models/tinyasr")
    tinyasr_model: str = "en-ru-uk.tzf"
    tinyasr_threads: int = Field(default=4, ge=1, le=16)
    tinyasr_beam: int = Field(default=4, ge=1, le=8)
    whisper_model: str = "large-v3-turbo"
    device: Literal["cpu", "cuda", "coreml", "auto"] = "auto"


class DiarizationModelConfig(BaseModel):
    engine: Literal["sortformer", "wespeaker", "none"] = "sortformer"
    model_path: Path = Path("./models/diar_streaming_sortformer_4spk.onnx")
    max_speakers: int = 4
    release_after_meeting: bool = True


class LlmModelConfig(BaseModel):
    base_url: str = "http://127.0.0.1:8081/v1"
    model_name: str = "Qwen3-4B-Q4_K_M"
    ctx_size: int = 8192
    interactive_thinking: bool = False
    summary_thinking: bool = False
    max_tool_iterations: int = 4
    summary_chunk_tokens: int = 3000
    routing_mode: Literal["structured_output", "native_tools"] = "structured_output"
    semantic_filter_min_tools: int = Field(default=20, ge=1, le=200)
    semantic_tool_top_k: int = Field(default=4, ge=1, le=12)
    semantic_tool_threshold: float = Field(default=0.22, ge=0.0, le=1.0)
    use_template_replies: bool = True
    lora_path: Path | None = None
    lora_routing_scale: float = Field(default=0.0, ge=0.0, le=2.0)
    lora_synthesis_scale: float = Field(default=0.75, ge=0.0, le=2.0)


class EmbeddingsModelConfig(BaseModel):
    engine: str = "e5-small"
    dim: int = Field(default=384, gt=0)
    query_prefix: str = "query: "
    passage_prefix: str = "passage: "
    model_path: Path = Path("./models/multilingual-e5-small-int8-onnx")


class RerankerModelConfig(BaseModel):
    enabled: bool = True
    engine: Literal["onnx_cross_encoder", "none"] = "onnx_cross_encoder"
    model_path: Path = Path("./models/mmbert-reranker-small-int8-onnx")
    max_length: int = Field(default=256, ge=128, le=2048)
    candidates_k: int = Field(default=8, ge=4, le=40)
    threads: int = Field(default=4, ge=1, le=16)


class TtsModelConfig(BaseModel):
    engine: Literal["vosk", "piper", "silero"] = "piper"
    voice_path: Path = Path("./models/piper/ru_RU-dmitri-medium.onnx")
    vosk_model: str = "vosk-model-tts-ru-0.7-multi"
    vosk_speaker_id: int = 4
    speech_rate: float = 1.0
    ruaccent_enabled: bool = True
    ruaccent_model: str = "small"
    ruaccent_workdir: Path = Path("./models/ruaccent")


class ModelsSection(BaseModel):
    wakeword: WakeWordModelConfig = Field(default_factory=WakeWordModelConfig)
    stt: SttModelConfig = Field(default_factory=SttModelConfig)
    diarization: DiarizationModelConfig = Field(default_factory=DiarizationModelConfig)
    llm: LlmModelConfig = Field(default_factory=LlmModelConfig)
    embeddings: EmbeddingsModelConfig = Field(default_factory=EmbeddingsModelConfig)
    reranker: RerankerModelConfig = Field(default_factory=RerankerModelConfig)
    tts: TtsModelConfig = Field(default_factory=TtsModelConfig)


class CalDavIntegrationConfig(BaseModel):
    enabled: bool = False
    url: str = ""
    username: str = ""
    password_env: str = "CALDAV_PASSWORD"


class WebSearchIntegrationConfig(BaseModel):
    enabled: bool = True
    provider: Literal["duckduckgo", "searxng"] = "duckduckgo"
    searxng_url: str = ""


class MusicAssistantIntegrationConfig(BaseModel):
    enabled: bool = False
    base_url: str = "http://127.0.0.1:8095"
    default_player_id: str = ""


class IntegrationsSection(BaseModel):
    caldav: CalDavIntegrationConfig = Field(default_factory=CalDavIntegrationConfig)
    web_search: WebSearchIntegrationConfig = Field(default_factory=WebSearchIntegrationConfig)
    music_assistant: MusicAssistantIntegrationConfig = Field(
        default_factory=MusicAssistantIntegrationConfig
    )


class WebSection(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000


class AppConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AI_SECRETARY_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    app: AppSection = Field(default_factory=AppSection)
    audio: AudioSection = Field(default_factory=AudioSection)
    models: ModelsSection = Field(default_factory=ModelsSection)
    integrations: IntegrationsSection = Field(default_factory=IntegrationsSection)
    web: WebSection = Field(default_factory=WebSection)

    @property
    def db_path(self) -> Path:
        return self.app.data_dir / "assistant.db"


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load configuration from YAML file (falling back to defaults if absent)."""
    if config_path is None:
        default_local = Path("config.yaml")
        path = default_local if default_local.exists() else None
    else:
        path = Path(config_path)

    raw_data: dict = {}
    if path is not None:
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        if loaded is not None:
            if not isinstance(loaded, dict):
                raise ValueError(f"Expected mapping in YAML config: {path}")
            raw_data = loaded

    return AppConfig.model_validate(raw_data)
