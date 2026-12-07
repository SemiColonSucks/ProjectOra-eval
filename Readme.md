# Project Ora — Commitment Extraction & Lifecycle Tracking Benchmark

End-to-end evaluation harness comparing an on-device CPU model (`qwen2.5:3b` via Ollama) against a hosted cloud model (`openai/gpt-oss-120b` via Groq) on cross-app Hinglish workplace commitment extraction and lifecycle tracking.

## Repository Structure
* `data/dataset.jsonl` — 171 annotated messages across Call transcripts, WhatsApp group, WhatsApp DMs, and Email (49 gold promises, 50 updates, 71 hard-negative messages).
* `data/raw_messages.jsonl` — Unlabelled raw messages generated prior to annotation.
* `LABELLING_GUIDE.md` — One-page annotation guide (v1.2).
* `REPORT.md` — 2-page evaluation report, error analysis, privacy/cost analysis, and 4-week roadmap.
* `schemas.py` — Pydantic schemas for extracted commitments and lifecycle state updates.
* `models.py` — Shared system prompt, temporal rules, `OllamaBackend`, and `GroqBackend`.
* `evaluate.py` — One-command runner and scorer with auto-save/resume support.
* `error_analysis.py` — Failure-mode breakdown and example sampler across both models.
* `results/` — Cached per-message predictions (`preds_ollama.jsonl`, `preds_groq.jsonl`).

## One-Command Evaluation (CMD / PowerShell / Bash)
```bash
pip install pydantic openai requests python-dotenv
python evaluate.py