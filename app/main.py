import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
load_dotenv()
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
app = FastAPI(title="NEXUS AI")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20000)
    history: list[dict] = Field(default_factory=list)
    model: str | None = None

@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")

@app.get("/api/health")
def health():
    return {"ok": True, "provider": "google-gemini", "model": DEFAULT_MODEL}

@app.post("/api/chat")
def chat(req: ChatRequest):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY belum diatur di environment.")
    model = req.model or DEFAULT_MODEL
    try:
        client = OpenAI(api_key=api_key, base_url=GEMINI_BASE_URL)
        messages = [{"role": "system", "content": "You are NEXUS AI, a helpful general and coding assistant. Reply in the user's language. Be accurate and never claim to have performed actions you did not perform."}]
        for item in req.history[-20:]:
            role, content = item.get("role"), item.get("content")
            if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content[:20000]})
        messages.append({"role": "user", "content": req.message})
        response = client.chat.completions.create(
            model=model, messages=messages, max_tokens=int(os.getenv("MAX_TOKENS", "2048"))
        )
        answer = response.choices[0].message.content or ""
        return {"answer": answer, "model": model}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini API error: {str(exc)}")
