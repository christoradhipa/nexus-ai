# NEXUS AI

NEXUS AI is an independently branded general-purpose and coding assistant.

## Current model
NEXUS AI uses Anthropic Claude Sonnet 5.5 through the official Anthropic Messages API. Model ID: `claude-sonnet-5-5`.

NEXUS owns its application, interface, system prompts, tools, and product identity. Model inference is provided by Anthropic; Claude's proprietary weights are not downloaded or fine-tuned by this project.

## Features
- Responsive chat interface
- FastAPI backend
- Anthropic Messages API integration
- Conversation history within the current browser session
- Environment-based API key configuration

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
Set `ANTHROPIC_API_KEY` in your local `.env` file. The default model is `claude-sonnet-5-5`; change `ANTHROPIC_MODEL` only when selecting another model available to your API account.

Never commit API keys or the `.env` file. API usage is billed separately by Anthropic; a Claude chat subscription does not automatically include API credits.

## Training roadmap
This starter does not train Claude. Future NEXUS-specific capabilities can be developed through system prompts, tools, retrieval, evaluations, and (where appropriate) fine-tuning a separately licensed open-weight model.

## Current status
The app scaffold and Anthropic API integration are committed. A valid Anthropic API key and deployment are still required to use live chat.
