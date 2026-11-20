"""CSE437 P5 planogram compliance package."""
import os

# DINOv2 uses bicubic pos-embed interpolation, which Apple MPS lacks; run that one op on CPU.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
