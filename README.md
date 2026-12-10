# NEXUS AI

NEXUS AI is a starter project for building an independently branded general-purpose and coding assistant.

## What this starter contains
- Mobile-friendly chat UI
- FastAPI backend with an OpenAI-compatible model endpoint adapter
- Environment-based model configuration (no API key committed)
- JSONL training-data format for future supervised fine-tuning
- Evaluation prompts for general reasoning and software engineering
- Initial roadmap

## Important model decision
The initial research candidate is `Qwen/Qwen3.5-9B-Base` (Apache-2.0 on its Hugging Face model card). It is a candidate foundation, not a trained NEXUS model yet. We must verify the exact model card, supported training stack, compute requirements, and license before running a training job.

The first milestone is to get the app shell working. The model endpoint is intentionally configurable; no provider or paid GPU is assumed.

## Run locally / in a cloud development environment

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`.

## Configure inference
Set these in `.env`:
- `MODEL_API_BASE`: OpenAI-compatible base URL, e.g. a deployed inference server ending in `/v1`
- `MODEL_API_KEY`: secret token for that server
- `MODEL_NAME`: model name exposed by that server

Do not put secrets in GitHub or commit `.env`.

Until a compatible endpoint is configured, the app returns a clear setup message rather than pretending to generate model responses.

## Training data format
Add one JSON object per line to `training/data/train.jsonl`:

```json
{"messages":[{"role":"user","content":"Explain a Python list."},{"role":"assistant","content":"A Python list is..."}],"tags":["general","indonesian"]}
```

Use only data you own, have permission to use, or that is properly licensed. Remove private information. Keep a separate validation set. Do not train on private user chats without explicit consent.

## Roadmap
1. App shell and secure configuration.
2. Connect a real hosted model endpoint.
3. Build a curated Indonesian/English general + coding dataset.
4. Run a small LoRA/SFT experiment on suitable GPU compute.
5. Evaluate against held-out general and coding tasks.
6. Add repository tools in a sandbox with explicit user approval.
7. Add memory, file analysis, image input, and deployment hardening.

## Current status
Starter scaffold only. No model weights have been downloaded or trained, and no cloud service has been deployed.
