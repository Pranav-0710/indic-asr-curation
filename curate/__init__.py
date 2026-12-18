"""Turn unlabelled multilingual call audio into a validated, supervised ASR dataset."""

try:
    import torch

    # Near-silent telephone audio is full of denormal floats, which made every neural stage
    # 5-10x slower on CPU (measured: speaker embeddings 170 s -> ~20 s on one call).
    torch.set_flush_denormal(True)
except ImportError:  # the pure-logic modules and tests do not need torch
    pass
