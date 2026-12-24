# PrivateDeskAI

Локальный приватный голосовой AI-ассистент и станция переговоров (MVP), спроектированный под целевой бюджет памяти **8 ГБ RAM (`<= 5.2 ГБ` RSS)** и архитектуру **ONNX-first + `llama.cpp` + SQLite** без PyTorch и без Node.js/CDN.

Полная инженерная спецификация: [`docs/SPEC.md`](docs/SPEC.md).

## Архитектура

- **Voice & Audio (ONNX-first):** `AudioCapture` (1-ch / 2-ch BlackHole loopback) → `openWakeWord` → `Silero VAD v5` → `Parakeet-TDT-0.6b-v3` (INT8 ONNX, RTF `0.021` на Apple M3 Pro) / `faster-whisper` → `Streaming Sortformer` + `Word-Speaker Aligner` → `Piper TTS`.
- **Brain & Memory:** `FastRouter` (`< 400 мс` без LLM) → `Qwen3-4B-Q4_K_M` через `llama-server` (`ctx=8192`, `enable_thinking=false`) → гибридный локальный RAG (`SQLite WAL` + `FTS5` + `sqlite-vec` `float[384]` с префиксами `multilingual-e5-small` через RRF).
- **Privacy Gate (Zero-Leak):** все внешние вызовы (`web_search`, `caldav`, `music_assistant`) проходят через единый шлюз `PrivacyGate` с блокировкой при `OFFLINE_MODE` и журналом аудита (`privacy_audit_log`).
- **Web UI (Zero-CDN):** `FastAPI + Jinja2 + HTMX` (`htmx.min.js`, `ws.js`, `pico.min.css` хранятся локально в `src/web/static/vendor/`), живая расшифровка по WebSocket `/ws/live`, плеер с HTTP `Range` перемоткой и экспорт протоколов в Markdown/Obsidian.

## Быстрый старт (macOS M3 Pro / Linux)

```bash
# 1. Установка зависимостей через uv
uv sync --extra dev --extra stt

# 2. Создать локальный конфиг
cp config.example.yaml config.yaml

# 3. Проверка тестов, линтера и лимита RAM (<= 5.2 ГБ)
uv run ruff check src scripts tests
uv run pytest -v
uv run python scripts/profile_ram.py --run -- uv run pytest -q
```

### Загрузка моделей и запуск

```bash
# Посмотреть список моделей 8 ГБ профиля и скачать нужные
uv run python scripts/download_models.py --list
uv run python scripts/download_models.py --only embeddings piper

# Запуск локального llama-server (Qwen3-4B Q4_K_M, Metal / CUDA)
./scripts/start_llama_server.sh ./models/Qwen3-4B-Q4_K_M.gguf

# Запуск Web UI (http://127.0.0.1:8000)
uv run python src/main.py --web-only

# Запуск текстового REPL (для отладки без микрофона)
uv run python src/main.py --text-mode

# Полный запуск (микрофон + Web UI) под контролем RAM <= 5.2 ГБ
uv run python scripts/profile_ram.py --run -- uv run python src/main.py --with-web
```

### Бенчмарки и Soak-тест

```bash
# Сравнение Parakeet-TDT-v3 INT8 ONNX vs faster-whisper
uv run python scripts/benchmark_stt.py --generate-fixtures --engines parakeet_tdt_v3 faster_whisper

# Тест стабильности и отсутствия утечек памяти
uv run python scripts/soak_test.py --cycles 20
```

## Деплой на автономное железо (Jetson Orin Nano 8 ГБ / mini-PC)

Юниты `systemd` находятся в `deploy/`:
- [`deploy/llama-server.service`](deploy/llama-server.service)
- [`deploy/private-desk-ai.service`](deploy/private-desk-ai.service)

```bash
sudo cp deploy/llama-server.service deploy/private-desk-ai.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now llama-server private-desk-ai
```
