"""VLA policy implementations for the extraction Pareto curve.

Each policy implements `predict_chunk(image, state, instruction) -> [H, 7]`.

    base.VLAPolicy             abstract interface
    base.BaseGemmaPolicy       shared vision tower + embed_vision loader
    frozen_slice.FrozenSlicePolicy   S1: frozen slice + mean-pool + MLP
    spatial_slice.SpatialSlicePolicy S1+G1: frozen slice + attn-pool + MLP
    lora_slice.LoRASlicePolicy       S5: LoRA on slice + instruction + spatial head
    full_gemma.FullGemmaPolicy       S4: full frozen Gemma + LoRA + instruction
"""
from .base import VLAPolicy, BaseGemmaPolicy  # noqa: F401
from .frozen_slice import FrozenSlicePolicy   # noqa: F401
from .composite_policy import CompositeHeadPolicy  # noqa: F401
from .proper_schema import ProperSchemaPolicy  # noqa: F401
