"""Train Velnex-Nano-v0.1 from random weights with validation early stopping."""
from pathlib import Path
import numpy as np
import torch
from training.model import NexusGPT

ROOT = Path(__file__).resolve().parent
TRAIN_PATH, VAL_PATH = ROOT / "data/train.npy", ROOT / "data/validation.npy"
TOKENIZER = ROOT / "tokenizer/nexus-v2.model"
if not all(path.exists() for path in (TRAIN_PATH, VAL_PATH, TOKENIZER)):
    raise SystemExit("Run prepare_data, train_tokenizer, and encode_data first.")

torch.manual_seed(2026)
device = "cuda" if torch.cuda.is_available() else "cpu"
train_data = torch.from_numpy(np.load(TRAIN_PATH).astype(np.int64))
val_data = torch.from_numpy(np.load(VAL_PATH).astype(np.int64))
block_size, batch_size = 128, 8
if min(len(train_data), len(val_data)) <= block_size + 1:
    raise SystemExit("Train/validation sequences are too short.")
vocab_size = 8000
import sentencepiece as spm
vocab_size = spm.SentencePieceProcessor(model_file=str(TOKENIZER)).get_piece_size()
dim, layers, heads = 128, 4, 4
model = NexusGPT(vocab_size, block_size, dim=dim, layers=layers, heads=heads).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
use_amp = device == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
max_steps, eval_interval, eval_batches = 3000, 100, 20
checkpoint_dir = ROOT / "checkpoints"
checkpoint_dir.mkdir(exist_ok=True)

def batch(data):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix]).to(device)
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]).to(device)
    return x, y

@torch.no_grad()
def estimate(data):
    model.eval()
    losses = []
    # Fixed seed per evaluation makes comparisons less noisy and reproducible.
    generator = torch.Generator().manual_seed(9001)
    for _ in range(eval_batches):
        ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)
        x = torch.stack([data[i:i+block_size] for i in ix]).to(device)
        y = torch.stack([data[i+1:i+block_size+1] for i in ix]).to(device)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)

best_val = float("inf")
rising_intervals = 0
history = []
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
        history.append({"step": step, "train_loss": train_loss, "validation_loss": val_loss})
        print(f"step={step} train_loss={train_loss:.4f} validation_loss={val_loss:.4f}", flush=True)
        checkpoint = {
            "model": model.state_dict(), "step": step, "vocab_size": vocab_size,
            "block_size": block_size, "dim": dim, "layers": layers, "heads": heads,
            "train_loss": train_loss, "validation_loss": val_loss, "history": history,
            "version": "Velnex-Nano-v0.1",
        }
        torch.save(checkpoint, checkpoint_dir / f"velnex-nano-v0.1-langkah-{step:04d}.pt")
        if val_loss < best_val:
            best_val = val_loss
            rising_intervals = 0
            torch.save(checkpoint, checkpoint_dir / "velnex-nano-v0.1-best.pt")
        else:
            rising_intervals += 1
        if rising_intervals >= 3:
            print("Early stopping: validation loss rose for three consecutive evaluation intervals.", flush=True)
            break
print(f"Training finished on {device}; best validation loss={best_val:.4f}")
