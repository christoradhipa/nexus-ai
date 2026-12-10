# Anthropic API setup

1. Create an API key in the Anthropic Console.
2. Copy .env.example to .env.
3. Put the key in ANTHROPIC_API_KEY. Never commit .env.
4. Keep ANTHROPIC_MODEL=claude-opus-5 unless Anthropic's current model documentation specifies a different available ID for your account.
5. Install requirements and start the FastAPI server.

API usage is billed by Anthropic and requires an eligible API account with available billing or credits. A Claude chat subscription does not automatically include API credits.
