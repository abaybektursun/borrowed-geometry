"""FullTrainDT: apples-to-apples control for GemmaDT.

Same arch, same student head, same inference cost. Only difference:
  - GemmaDT:      Gemma 4 L24-29 pretrained + frozen
  - FullTrainDT:  Gemma 4 L24-29 random init + fully trainable

Tests the "pretraining signal is load-bearing" claim at matched deploy
size (2.93B inference params either way). All 2.93B body params update
via AdamW.

Designed to fit on L40S 46GB with bf16 + gradient checkpointing + 8-bit
AdamW optimizer state. See configs/FullTrainDT_*.yaml.
"""
import torch
import torch.nn as nn
from torch import Tensor

from ..backbone import InputStatsMatcher, TrainableRandomSlice
from .gemma_decision_transformer import GemmaDecisionTransformer


class FullTrainDecisionTransformer(GemmaDecisionTransformer):
    """Same architecture as GemmaDecisionTransformer but body is
    TrainableRandomSlice (random-init, unfrozen) instead of frozen
    pretrained GemmaSlice.

    Every parameter — body + student head — is trainable. Total
    trainable ≈ 2.93B (body) + 521K (head).
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        context_length: int = 20,
        gemma_start: int = 24,
        gemma_end: int = 29,
        model_dir: str = "/home/ubuntu/models/gemma-4-31B",
        stats_path: str = "data/gemma_stats.pt",
        gradient_checkpointing: bool = False,
    ):
        nn.Module.__init__(self)  # skip GemmaDT init (which builds frozen body)
        self.context_length = context_length
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gradient_checkpointing = gradient_checkpointing

        # Random-init + trainable body. Same arch as GemmaSlice L24-29.
        # model_dir still needed because TrainableRandomSlice reads the
        # Gemma config.json to build layers with correct dims + rope setup.
        self.gemma = TrainableRandomSlice(
            start=gemma_start, end=gemma_end, model_dir=model_dir,
            dtype=torch.bfloat16,
        )
        hidden_dim = self.gemma.hidden_dim

        stats = torch.load(stats_path, weights_only=False)
        self.stats_matcher = InputStatsMatcher(stats["mean_ref"], stats["std_ref"])

        self.r_embed = nn.Linear(1, hidden_dim)
        self.s_embed = nn.Linear(state_dim, hidden_dim)
        self.a_embed = nn.Linear(action_dim, hidden_dim)
        self.pos_embed = nn.Embedding(3 * context_length, hidden_dim)
        self.embed_ln = nn.LayerNorm(hidden_dim)
        self.action_head = nn.Linear(hidden_dim, action_dim)

    def forward(self, returns_to_go: Tensor, states: Tensor, actions: Tensor,
                timesteps=None) -> Tensor:
        B, K = states.shape[0], states.shape[1]
        r = self.r_embed(returns_to_go)
        s = self.s_embed(states)
        a = self.a_embed(actions)
        tokens = torch.stack([r, s, a], dim=2).reshape(B, 3 * K, -1)
        positions = torch.arange(3 * K, device=tokens.device)
        tokens = tokens + self.pos_embed(positions)
        tokens = self.embed_ln(tokens)
        tokens = self.stats_matcher(tokens)

        # Body forward: optionally grad-checkpoint each layer.
        if self.gradient_checkpointing and self.training:
            h = self._forward_body_ckpt(tokens.float())
        else:
            h = self.gemma(tokens.float())
        h = h.float()

        s_positions = torch.arange(1, 3 * K, 3)
        h_s = h[:, s_positions, :]
        return self.action_head(h_s)

    def _forward_body_ckpt(self, x: Tensor) -> Tensor:
        """Per-layer gradient checkpointing: recompute forward during
        backward instead of retaining activations. Cuts activation memory
        ~4x at ~30% training-time cost."""
        from torch.utils.checkpoint import checkpoint
        g = self.gemma
        B, T, H = x.shape
        h = x.to(g.target_dtype)
        position_ids = torch.arange(T, device=x.device).unsqueeze(0).expand(B, -1)
        pos_emb_by_type = {
            lt: g.rotary(h, position_ids, lt) for lt in g.unique_layer_types
        }
        mask = torch.zeros(B, 1, T, T, device=x.device, dtype=g.target_dtype)
        mask.masked_fill_(
            torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1),
            float("-inf"),
        )
        shared_kv_states: dict = {}

        def _run_layer(layer, lt, h_in):
            return layer(
                hidden_states=h_in,
                position_embeddings=pos_emb_by_type[lt],
                attention_mask=mask,
                position_ids=position_ids,
                past_key_values=None,
                shared_kv_states=shared_kv_states,
            )

        for layer, lt in zip(g.layers, g.layer_types):
            h = checkpoint(_run_layer, layer, lt, h, use_reentrant=False)
        return h
