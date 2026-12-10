from pathlib import Path
import torch
import sentencepiece as spm
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from training.model import NexusGPT
from app.assistant import reply as starter_reply

PROJECT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT / ".env")
CHECKPOINT = PROJECT / "training" / "checkpoints" / "nexus-latest.pt"
TOKENIZER = PROJECT / "training" / "tokenizer" / "nexus.model"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
app = FastAPI(title="NEXUS AI")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://christoradhipa.github.io"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
app.mount("/static", StaticFiles(directory=Path(__file__).resolve().parent / "static"), name="static")
_model = None
_tokenizer = None

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    max_new_tokens: int = Field(default=160, ge=1, le=512)

@app.get("/")
def home():
    return FileResponse(Path(__file__).resolve().parent / "static" / "index.html")

@app.get("/api/health")
def health():
    return {"ok": True, "provider": "nexus-self-trained", "trained_checkpoint_available": CHECKPOINT.exists(), "device": DEVICE}

def load_model():
    global _model, _tokenizer
    if _model is not None:
        return _model, _tokenizer
    if not CHECKPOINT.exists() or not TOKENIZER.exists():
        raise HTTPException(status_code=503, detail="Model NEXUS belum selesai dilatih. Jalankan pipeline training terlebih dahulu.")
    checkpoint = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True)
    _model = NexusGPT(checkpoint["vocab_size"], checkpoint["block_size"], checkpoint["dim"], checkpoint["layers"], checkpoint["heads"]).to(DEVICE)
    _model.load_state_dict(checkpoint["model"])
    _model.eval()
    _tokenizer = spm.SentencePieceProcessor(model_file=str(TOKENIZER))
    return _model, _tokenizer

@app.post("/api/chat")
def chat(req: ChatRequest):
    if not CHECKPOINT.exists() or not TOKENIZER.exists():
        return {"answer": starter_reply(req.message), "model": "NEXUS Starter (rule-based)", "trained": False, "device": DEVICE}
    model, tokenizer = load_model()
    prompt = tokenizer.encode(req.message, out_type=int)
    if not prompt:
        raise HTTPException(status_code=400, detail="Pesan tidak dapat ditokenisasi.")
    idx = torch.tensor([prompt[-model.block_size:]], dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        for _ in range(req.max_new_tokens):
            context = idx[:, -model.block_size:]
            logits, _ = model(context)
            next_token = torch.multinomial(torch.softmax(logits[:, -1, :], dim=-1), num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
            if next_token.item() == tokenizer.eos_id():
                break
    generated = idx[0, len(prompt[-model.block_size:]):].tolist()
    answer = tokenizer.decode(generated).strip()
    return {"answer": answer, "model": "NEXUS-GPT-from-scratch", "device": DEVICE}
