"""CPU smoke test for the Velnex v2 model before any corpus is available."""
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from training.model import NexusGPT


def main():
    torch.manual_seed(2026)
    model = NexusGPT(vocab_size=128, block_size=32, dim=64, layers=2, heads=4)
    model.eval()

    tokens = torch.randint(0, 128, (2, 16))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 16, 128), tuple(logits.shape)
    assert loss is not None and torch.isfinite(loss), loss

    # A causal decoder must not let later tokens change earlier-token logits.
    changed = tokens.clone()
    changed[:, 8:] = torch.randint(0, 128, changed[:, 8:].shape)
    changed_logits, _ = model(changed)
    if not torch.allclose(logits[:, :8], changed_logits[:, :8], atol=1e-6, rtol=1e-5):
        raise AssertionError("Causal-mask check failed: future tokens changed earlier logits.")

    loss.backward()
    if not any(parameter.grad is not None for parameter in model.parameters()):
        raise AssertionError("Backpropagation produced no parameter gradients.")

    with TemporaryDirectory() as temp_dir:
        checkpoint = Path(temp_dir) / "velnex-smoke.pt"
        torch.save({"model": model.state_dict(), "version": "Velnex-Nano-v0.1"}, checkpoint)
        restored = NexusGPT(vocab_size=128, block_size=32, dim=64, layers=2, heads=4)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        restored.load_state_dict(payload["model"])
        restored.eval()
        restored_logits, _ = restored(tokens)
        if not torch.allclose(logits.detach(), restored_logits, atol=1e-6, rtol=1e-5):
            raise AssertionError("Checkpoint round-trip changed model output.")

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(
        "Velnex v2 model smoke test passed: "
        f"parameters={parameter_count:,}, loss={loss.item():.4f}, "
        "causal_mask=passed, backward=passed, checkpoint=passed"
    )


if __name__ == "__main__":
    main()
