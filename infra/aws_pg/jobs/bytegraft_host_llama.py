"""BYTEGRAFT `wire`: the host adapter for Llama-type models (`LlamaForCausalLM`: SmolLM2-1.7B, DeepSeek-Coder 1.3B), beside `OlmoHost`
and `NeoXHost` in `bytegraft_wire.py`. Checked against the model's own forward by `bytegraft_dryrun_host_llama.py`."""
from __future__ import annotations

from infra.aws_pg.jobs import bytegraft_heads as H
from infra.aws_pg.jobs import bytegraft_route as R
from infra.aws_pg.jobs.bytegraft_wire import NeoXWrites, OlmoHost


class LlamaHost(OlmoHost):
    """The host adapter for `LlamaForCausalLM`, against transformers 4.57.3's `models/llama/modeling_llama.py` (md5 57111dc4) and
    `modeling_rope_utils.py` (md5 b0334966). Line numbers are of modeling_llama.py unless named.
    - Layers at model.model.layers (:341-343), as OLMo-2's (`T.body`); the final norm model.model.norm (:344, applied once after the
      layer loop, :405); lm_head without bias (:422).
    - The decoder layer is pre-norm with a sequential residual (:291-311): x = x + self_attn(input_layernorm(x)), then
      x = x + mlp(post_attention_layernorm(x)). post_attention_layernorm is the MLP's input norm, not a norm on the attention output as
      in OLMo-2, so diff_1's `DiffHybrid` (a hook on that norm's output) must not be used. `out` writes at o_proj's output instead
      (`NeoXWrites`), which :304 adds into the residual. Unlike GPT-NeoX's parallel residual, this layer's own MLP reads the write.
    - The attention `self_attn` is called with keywords only: its input input_layernorm(x) as `hidden_states=` and the rotary terms as
      `position_embeddings=` (:294-303), as OLMo-2's (`OlmoHost.attn_input`).
    - Separate q_proj, k_proj and v_proj, each an nn.Linear with bias = config.attention_bias (:210-218); each output viewed as
      [rows, heads, head_dim] (:234-238). No q or k norm (OLMo-2 has them; `bytegraft_route.qkv` calls them, so it is not used here).
    - Rotary on the whole head: cos, sin = position_embeddings; q · cos + rotate_half(q) · sin, the same for k (:240-241, :136-139),
      with rotate_half = cat(−second half, first half) (:109-113), the same as `bytegraft_route.rotate_half`.
    - cos and sin are made once per forward by LlamaRotaryEmbedding (:73-106, called at :392), in float32, then cast to the hidden
      dtype. The inverse frequencies come from ROPE_INIT_FUNCTIONS[rope_type] (:87-89). For rope_scaling of type linear,
      `_compute_linear_scaling_rope_parameters` (modeling_rope_utils.py :135-175) divides the default inverse frequencies
      1 / rope_theta^(2i / head_dim) by `factor`, so position p is read as p / factor; its attention_scaling is 1.0. The scaling is in
      effect in this version. The adapter reads cos and sin from the call, so it applies whatever the model computed.
    - Scores q kᵀ · head_dim^-0.5 (:206), a causal softmax (eager in float32, :189; sdpa with is_causal), times v.
    - Grouped-query attention would repeat each key-value head over num_key_value_groups query heads (:159-168, :205). The adapter
      requires as many key-value heads as heads (both hosts have that): values are read per head, and the prefix cache holds one value
      head per key-value head (`WeightsSwap` indexes it by host head).
    - o_proj is an nn.Linear(heads · head_dim → hidden, bias = config.attention_bias), applied once after the heads are joined head by
      head (:263-264), so one head's slice of its input is that head's output and a bias, if any, is added once.
    - LlamaRMSNorm (:53-67) casts its input to float32 inside and returns the input's dtype; `float64_norms` matches it by name for the
      float64 pass. The final norm is an RMS norm, so `final_scale` reads the RMS (not the centered standard deviation).
    - With tie_word_embeddings (SmolLM2), lm_head.weight is embed_tokens.weight; `BJ.unembed` reads lm_head.weight times the final
      norm's gain, which is correct either way, and nothing in the service writes it."""
    name = "llama"

    def geometry(self, m) -> tuple:
        c = m.config
        assert c.num_key_value_heads == c.num_attention_heads, \
            f"grouped-query attention ({c.num_key_value_heads} key-value heads for {c.num_attention_heads} heads): values are read per head"
        return H.geometry(m)

    def split(self, attn, h, nh: int) -> tuple:
        """[heads, rows, head_dim] q, k, v before rotary."""
        return tuple(t.view(h.shape[0], nh, -1).transpose(0, 1) for t in (attn.q_proj(h), attn.k_proj(h), attn.v_proj(h)))

    def qkv(self, attn, h, pe, nh: int) -> tuple:
        q, k, v = self.split(attn, h, nh)
        cos, sin = pe
        assert cos.shape[-1] == q.shape[-1], (cos.shape, q.shape)
        return q * cos + R.rotate_half(q) * sin, k * cos + R.rotate_half(k) * sin, v

    def qkv_plain(self, attn, h, nh: int) -> tuple:
        return self.split(attn, h, nh)

    def writes(self, O, rows: list, adds: dict, total) -> list:
        """out at o_proj's output of each layer in `adds`, direct at the final norm's input (`NeoXWrites`; its code reads the host only
        through this adapter)."""
        return [NeoXWrites(O, self, rows, adds, total)]
