import torch

from training.model import NexusGPT


def main():
    torch.manual_seed(7)
    model = NexusGPT(vocab_size=128, block_size=32, dim=64, layers=2, heads=4)
    tokens = torch.randint(0, 128, (2, 16))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 16, 128), logits.shape
    assert loss is not None and torch.isfinite(loss), loss
    loss.backward()
    print(f"NEXUS model smoke test passed; loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
