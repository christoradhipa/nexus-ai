# NEXUS AI

NEXUS AI is an independently branded general-purpose and coding assistant.

## Model provider
NEXUS AI uses the Google Gemini API through Google's OpenAI-compatible endpoint. The default model is `gemini-3.8-flash`, which is listed with free-tier input and output pricing in Google's current Gemini API pricing documentation. Free-tier access is subject to rate limits, model availability, and Google's terms; Google states that free-tier content may be used to improve its products.

## Features
- Responsive chat interface
- FastAPI backend
- Google Gemini API integration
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
Create a Gemini API key in Google AI Studio and set `GEMINI_API_KEY` in your local `.env` file. Never commit API keys or `.env`. You can change `GEMINI_MODEL` to another model enabled for your API key.

## Privacy and limits
The Gemini API free tier has limited quotas and rate limits. Google's pricing page says free-tier content may be used to improve its products; do not send secrets or sensitive personal data through the free tier.

## Training roadmap
NEXUS AI's application and tools are developed independently. Google provides hosted model inference; this project does not own or train Gemini's model weights.

## Current status
Gemini API integration is committed. A valid Google AI Studio API key and deployment are still required to use live chat.
