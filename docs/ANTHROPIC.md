# Anthropic API setup

1. Create an API key in the Anthropic Console.
2. Copy `.env.example` to `.env`.
3. Put the key in `ANTHROPIC_API_KEY`. Never commit `.env`.
4. The configured model is `claude-sonnet-5-5`.
5. Install requirements and start the FastAPI server.

Anthropic lists `claude-sonnet-5-5` as the Claude Sonnet 5.5 API model ID. API usage is billed separately and requires an eligible API account with billing or credits. A Claude chat subscription does not automatically include API credits.
