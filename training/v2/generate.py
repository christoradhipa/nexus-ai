"""Run interactive inference with a trained Velnex Nano v0.1 checkpoint.

After training:
    python -m training.v2.generate --checkpoint training/v2/checkpoints/velnex-nano-v0.1-best.pt
"""
import argparse
from pathlib import Path

import sentencepiece as spm
import torch

from training.model import NexusGPT

ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "velnex-nano-v0.1-best.pt"
DEFAULT_TOKENIZER = ROOT / "tokenizer" / "nexus-v2.model"


def load_model(checkpoint_path: Path, tokenizer_path: Path, device: str):
    if not checkpoint_path.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint_path}. Train Velnex v2 first.")
    if not tokenizer_path.is_file():
        raise SystemExit(f"Tokenizer not found: {tokenizer_path}. Run train_tokenizer first.")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    required = ("vocab_size", "block_size", "dim", "layers", "heads", "model")
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise SystemExit("Invalid checkpoint; missing: " + ", ".join(missing))

    model = NexusGPT(
        checkpoint["vocab_size"],
        checkpoint["block_size"],
        dim=checkpoint["dim"],
        layers=checkpoint["layers"],
        heads=checkpoint["heads"],
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    if tokenizer.get_piece_size() != checkpoint["vocab_size"]:
        raise SystemExit("Tokenizer vocabulary does not match the checkpoint.")
    return model, tokenizer


@torch.inference_mode()
def generate(model, tokenizer, question: str, max_new_tokens: int,
             temperature: float, top_k: int, device: str) -> str:
    prompt = f"User: {question.strip()}\nAssistant:"
    prompt_ids = tokenizer.encode(prompt, out_type=int)
    if not prompt_ids:
        raise SystemExit("The prompt produced no tokens.")

    context = torch.tensor(
        [prompt_ids[-model.block_size:]], dtype=torch.long, device=device
    )
    prompt_length = context.shape[1]
    for _ in range(max_new_tokens):
        logits, _ = model(context[:, -model.block_size:])
        next_logits = logits[:, -1, :] / temperature
        if top_k > 0:
            cutoff = torch.topk(next_logits, min(top_k, next_logits.size(-1))).values[:, -1]
            next_logits[next_logits < cutoff[:, None]] = -float("inf")
        probabilities = torch.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probabilities, num_samples=1)
        context = torch.cat((context, next_token), dim=1)
        if next_token.item() == tokenizer.eos_id():
            break

    generated_ids = context[0, prompt_length:].tolist()
    return tokenizer.decode(generated_ids).strip()


def main():
    parser = argparse.ArgumentParser(description="Chat with a trained Velnex Nano model.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    if not 1 <= args.max_new_tokens <= 512:
        parser.error("--max-new-tokens must be between 1 and 512")
    if not 0.1 <= args.temperature <= 2.0:
        parser.error("--temperature must be between 0.1 and 2.0")
    if args.top_k < 0:
        parser.error("--top-k cannot be negative")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model(args.checkpoint, args.tokenizer, device)
    print(f"Velnex Nano v0.1 ready on {device}. Type /exit to stop.")
    while True:
        try:
            question = input("\nAnda: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"/exit", "/quit"}:
            break
        if not question:
            continue
        answer = generate(
            model, tokenizer, question, args.max_new_tokens,
            args.temperature, args.top_k, device
        )
        print(f"Velnex: {answer or '[model tidak menghasilkan teks]'}")


if __name__ == "__main__":
    main()
