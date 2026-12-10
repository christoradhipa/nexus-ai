import os
from pathlib import Path
from dotenv import load_dotenv
from anthropic import Anthropic
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
load_dotenv()
app = FastAPI(title="NEXUS AI")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20000)
    history: list[dict] = Field(default_factory=list)

@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")

@app.get("/api/health")
def health():
    return {"ok": True, "provider": "anthropic", "model": os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")}

@app.post("/api/chat")
def chat(req: ChatRequest):
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="ANTHROPIC_API_KEY belum diatur di environment.")
    model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    try:
        client = Anthropic(api_key=api_key)
        messages = []
        for item in req.history[-20:]:
            role, content = item.get("role"), item.get("content")
            if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content[:20000]})
        messages.append({"role": "user", "content": req.message})
        response = client.messages.create(
            model=model, max_tokens=int(os.getenv("MAX_TOKENS", "2048")),
            system="You are NEXUS AI, a helpful general and coding assistant. Reply in the user's language. Be accurate and never claim to have performed actions you did not perform.",
            messages=messages,
        )
        answer = "\n".join(block.text for block in response.content if block.type == "text")
        return {"answer": answer, "model": model}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Anthropic API error: {str(exc)}")
