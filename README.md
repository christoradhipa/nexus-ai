# NEXUS AI

NEXUS AI is an independently branded general-purpose and coding assistant.

## Model provider
NEXUS AI connects to the Kilo AI Gateway using its OpenAI-compatible API. The app retrieves the live model catalog and displays models whose input and output prices are both zero. This avoids hardcoding a free model ID that may become unavailable or paid later.

Free model availability and rate limits can change. Kilo Gateway API requests require a Kilo API key; check your Kilo account's current free access and balance before use.

## Features
- Responsive chat interface
- FastAPI backend
- Kilo AI Gateway integration
- Live catalog of zero-priced models
- Conversation history within the current browser session
- API key stored in environment configuration

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`.

## Configuration
Create a Kilo Gateway API key from your Kilo account and set `KILO_API_KEY` in your local `.env` file. Never commit API keys or `.env`.

The app fetches the current catalog from Kilo and filters for models with zero input and output token pricing. Select one in the model picker.

## Training roadmap
NEXUS AI's application and tools are developed independently. Kilo provides hosted model inference; this does not mean NEXUS owns or trains the underlying model weights.

## Current status
Kilo Gateway integration is committed. A Kilo API key and deployment are still required to use live chat.
