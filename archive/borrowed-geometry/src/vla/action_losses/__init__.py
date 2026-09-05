"""Pluggable action-loss + head pairs for VLA training.

Per [V19] confound C4, MSE on raw action chunks is the floor: it averages over
modes (multiple valid trajectories → predict the mean → robot fails). Every
production VLA replaces MSE with something better:

    Pi π0 / π0.5    → flow matching (Pi recipe)
    Pi π0-FAST      → cross-entropy on FAST+ discrete tokens
    Octo / ACT      → diffusion head
    OpenVLA         → per-dim discrete tokens

This module exposes each as a `LossHead` — a single nn.Module that:
    - takes a "feature" tensor [B, F] (post-pool of slice activations)
    - exposes `training_loss(features, action_target) -> scalar`
    - exposes `sample(features) -> action_chunk [B, H, 7]` for inference

The training loop and policy classes consume the LossHead interface without
caring about what's inside.

    MSEHead           — baseline, current behaviour
    FlowMatchingHead  — Pi recipe, conditional flow matching
    DiffusionHead     — DDPM-style
    FASTTokenHead     — discrete tokens via FAST+ tokenizer (separate file)
"""
from .mse import MSEHead          # noqa: F401
from .flow_matching import FlowMatchingHead  # noqa: F401
from .diffusion import DiffusionHead         # noqa: F401
# FAST+ imports are inside fast_tokens.py — `from .fast_tokens import X` requires
# the HF FAST+ tokenizer to be installable; importing the symbol here lazily so
# we only pay the import cost (sentencepiece etc) when we actually use FAST+.
from .fast_tokens import FASTTokenHead, FASTTokenizer, probe_fast_tokenizer  # noqa: F401
