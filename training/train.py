from pathlib import Path
import math
import numpy as np
import sentencepiece as spm
import torch
from model import NexusGPT

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "train.npy"
TOKENIZER = ROOT / "tokenizer" / "nexus.model"
if not DATA.exists() or not TOKENIZER.exists():
    raise SystemExit("Run train_tokenizer.py and encode_corpus.py first.")

device = "cuda" if torch.cuda.is_available() else "cpu"
tokens = torch.from_numpy(np.load(DATA).astype(np.int64))
split = int(len(tokens) * 0.98)
train_data, val_data = tokens[:split], tokens[split:]
if len(val_data) < 100:
    raise SystemExit("Add more corpus data; validation split is too small.")

sp = spm.SentencePieceProcessor(model_file=str(TOKENIZER))
vocab_size = sp.get_piece_size()
block_size, batch_size = 256, 8
max_steps, eval_interval, learning_rate = 2000, 100, 3e-4
model = NexusGPT(vocab_size, block_size).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
use_amp = device == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

def batch(data):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix]).to(device)
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]).to(device)
    return x, y

@torch.no_grad()
def estimate(data, batches=20):
    model.eval()
    losses = []
    for _ in range(batches):
        x, y = batch(data)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)

checkpoint_dir = ROOT / "checkpoints"
checkpoint_dir.mkdir(exist_ok=True)
model.train()
for step in range(1, max_steps + 1):
    x, y = batch(train_data)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
        _, loss = model(x, y)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    if step % eval_interval == 0 or step == 1:
        train_loss = estimate(train_data)
        val_loss = estimate(val_data)
        print(f"step {step}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")
        torch.save({"model": model.state_dict(), "step": step,
                    "vocab_size": vocab_size, "block_size": block_size,
                    "dim": 256, "layers": 6, "heads": 8},
                   checkpoint_dir / "nexus-latest.pt")
print(f"Training complete on {device}. Checkpoint: {checkpoint_dir / 'nexus-latest.pt'}")
