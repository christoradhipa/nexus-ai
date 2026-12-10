import os
from pathlib import Path
import httpx
from dotenv import load_dotenv
from openai import OpenAI
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
load_dotenv()
KILO_BASE_URL = "https://ai-gateway.kilo.ai/api/v1"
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
    return {"ok": True, "provider": "kilo-gateway"}

@app.get("/api/models")
def models():
    try:
        response = httpx.get(f"{KILO_BASE_URL}/models", timeout=20)
        response.raise_for_status()
        entries = response.json().get("data", [])
        free = []
        for item in entries:
            pricing = item.get("pricing") or {}
            try:
                if float(pricing.get("prompt", -1)) == 0 and float(pricing.get("completion", -1)) == 0:
                    free.append({"id": item.get("id"), "name": item.get("name") or item.get("id")})
            except (TypeError, ValueError):
                continue
        return {"models": free}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Tidak bisa mengambil katalog model Kilo: {exc}")

@app.post("/api/chat")
def chat(req: ChatRequest):
    api_key = os.getenv("KILO_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="KILO_API_KEY belum diatur di environment.")
    model = req.model or os.getenv("KILO_MODEL")
    if not model:
        raise HTTPException(status_code=400, detail="Pilih model gratis Kilo terlebih dahulu.")
    try:
        client = OpenAI(api_key=api_key, base_url=KILO_BASE_URL)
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
        raise HTTPException(status_code=502, detail=f"Kilo Gateway error: {str(exc)}")
