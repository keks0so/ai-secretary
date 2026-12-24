# Audio Test Fixtures

Place 16 kHz mono WAV files here for `scripts/benchmark_stt.py`:

- `ru_clean.wav` — clean Russian voice commands
- `ru_en_tech.wav` — Russian speech with English IT/business terms (KPI, деплой, Kubernetes, P&L)
- `meeting_3spk.wav` — multi-speaker meeting excerpt

Optional reference transcripts with matching `.txt` filenames (`ru_clean.txt`, etc.) enable automatic WER calculation.

On macOS, you can generate synthetic starter fixtures automatically via:

```bash
uv run python scripts/benchmark_stt.py --generate-fixtures --engines parakeet_tdt_v3 faster_whisper
```
