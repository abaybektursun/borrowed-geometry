"""OLMO_DIFFERENCES Part A: architecture facts read from the installed modeling code (transformers 5.20.2 in the harvest venv) and the
pinned config.json files. Offline; no weights. Each entry records the file, the line number and the line as it stands.

Configs (text files, read before this script; their fields are copied below with their sources):
  olmo   https://huggingface.co/allenai/Olmo-3-1025-7B/raw/373bad25002f1624757a73235c5ca844c6375c25/{config,tokenizer_config}.json
         (branch stage1-step1413814; not in the S3 weight cache)
  gemma  s3://pg-lineage-769063704696/weights/hf/hub/models--google--gemma-3-4b-pt/snapshots/cc012e0a6d0787b4adcc0fa2c4da74402494554d/config.json
         (text_config gives hidden 2560, intermediate 10240, 34 layers, sliding_window 1024, rope linear x8; every other field is the
         Gemma3TextConfig default, read from configuration_gemma3.py below)
  qwen   s3://pg-lineage-769063704696/weights/hf/hub/models--Qwen--Qwen3-4B-Base/snapshots/906bfd4b4dc7f14ee4320094d8b41684abff8539/config.json
Writes olmo_diff_arch.json beside this file. Fail loud: every pattern must match exactly once in its file.
"""
from __future__ import annotations

import json
import pathlib

TF = pathlib.Path("/Users/abaybektursun/projects/interp_research-neurons-harvest/.venv/lib/python3.12/site-packages/transformers/models")
FILES = {"olmo": TF / "olmo3/modeling_olmo3.py", "gemma": TF / "gemma3/modeling_gemma3.py", "qwen": TF / "qwen3/modeling_qwen3.py",
         "gemma_cfg": TF / "gemma3/configuration_gemma3.py", "qwen_cfg": TF / "qwen3/configuration_qwen3.py"}
OUT = pathlib.Path(__file__).with_name("olmo_diff_arch.json")

# entry -> model -> (file key, exact substring that must occur once)
PAT = {
    "attention input (pre-attn norm)": {
        "olmo": ("olmo", "        hidden_states, _ = self.self_attn(\n            hidden_states=hidden_states,\n            attention_mask=attention_mask,\n            position_ids=position_ids,\n            past_key_values=past_key_values,\n            use_cache=use_cache,"),
        "gemma": ("gemma", "hidden_states = self.input_layernorm(hidden_states)"),
        "qwen": ("qwen", "hidden_states = self.input_layernorm(hidden_states)")},
    "attention output (post-attn norm)": {
        "olmo": ("olmo", "hidden_states = self.post_attention_layernorm(hidden_states)"),
        "gemma": ("gemma", "hidden_states = self.post_attention_layernorm(hidden_states)\n        hidden_states = residual + hidden_states\n\n        residual"),
        "qwen": ("qwen", "            **kwargs,\n        )\n        hidden_states = residual + hidden_states")},
    "MLP input (pre-MLP norm)": {
        "olmo": ("olmo", "        residual = hidden_states\n        hidden_states = self.mlp(hidden_states)"),
        "gemma": ("gemma", "hidden_states = self.pre_feedforward_layernorm(hidden_states)"),
        "qwen": ("qwen", "hidden_states = self.post_attention_layernorm(hidden_states)\n        hidden_states = self.mlp(hidden_states)")},
    "MLP output (post-MLP norm)": {
        "olmo": ("olmo", "hidden_states = self.post_feedforward_layernorm(hidden_states)"),
        "gemma": ("gemma", "hidden_states = self.post_feedforward_layernorm(hidden_states)"),
        "qwen": ("qwen", "        hidden_states = self.mlp(hidden_states)\n        hidden_states = residual + hidden_states")},
    "norm type, learned scale": {
        "olmo": ("olmo", "return (self.weight * hidden_states).to(input_dtype)"),
        "gemma": ("gemma", "output = output * (1.0 + self.weight.float())"),
        "qwen": ("qwen", "return self.weight * hidden_states.to(input_dtype)")},
    "value projection input": {
        "olmo": ("olmo", "value_states = self.v_proj(hidden_states)"),
        "gemma": ("gemma", "value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)"),
        "qwen": ("qwen", "value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)")},
    "QK-norm": {
        "olmo": ("olmo", "self.q_norm = Olmo3RMSNorm(config.num_attention_heads * self.head_dim, config.rms_norm_eps)"),
        "gemma": ("gemma", "self.q_norm = Gemma3RMSNorm(dim=config.head_dim, eps=config.rms_norm_eps)"),
        "qwen": ("qwen", "self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)  # unlike olmo, only on the head dim!")},
    "MLP and activation": {
        "olmo": ("olmo", "down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))"),
        "gemma": ("gemma", "down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))"),
        "qwen": ("qwen", "down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))")},
    "gemma activation default": {"gemma": ("gemma_cfg", 'hidden_activation: str = "gelu_pytorch_tanh"')},
    "attention logit scale": {
        "olmo": ("olmo", "self.scaling = self.head_dim**-0.5"),
        "gemma": ("gemma", "self.scaling = config.query_pre_attn_scalar**-0.5"),
        "qwen": ("qwen", "self.scaling = self.head_dim**-0.5")},
    "sliding-window layers": {
        "olmo": ("olmo", 'self.sliding_window = config.sliding_window if self.attention_type == "sliding_attention" else None'),
        "gemma": ("gemma_cfg", '"sliding_attention" if bool((i + 1) % self._sliding_window_pattern) else "full_attention"'),
        "qwen": ("qwen_cfg", "self.sliding_window = self.sliding_window if self.use_sliding_window else None")},
    "embedding scaling": {
        "olmo": ("olmo", "self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)"),
        "gemma": ("gemma", "config.vocab_size, config.hidden_size, self.padding_idx, embed_scale=self.config.hidden_size**0.5"),
        "qwen": ("qwen", "self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)")},
    "logit soft-capping": {
        "gemma": ("gemma", "if self.config.final_logit_softcapping is not None:"),
        "gemma_default": ("gemma_cfg", "final_logit_softcapping: float | None = None")},
    "tied embeddings (class key)": {
        "olmo": ("olmo", '_tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}'),
        "gemma_default": ("gemma_cfg", "tie_word_embeddings: bool = True")},
    "gemma heads default": {"gemma": ("gemma_cfg", "num_attention_heads: int = 8"), "gemma_kv": ("gemma_cfg", "num_key_value_heads: int = 4"),
                            "gemma_hd": ("gemma_cfg", "head_dim: int = 256"), "gemma_qs": ("gemma_cfg", "query_pre_attn_scalar: int = 256")},
}

CONFIG = {
    "olmo": {"source": "HF raw config.json at 373bad25 (stage1-step1413814)", "hidden_size": 4096, "intermediate_size": 11008,
             "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 32, "hidden_act": "silu", "rms_norm_eps": 1e-06,
             "layer_types": "sliding x3, full x1, repeated (8 full: layers 3, 7, ..., 31)", "sliding_window": 4096, "rope_theta": 500000,
             "tie_word_embeddings": False, "vocab_size": 100278, "eos_token_id": 100257,
             "tokenizer": "bos_token = eos_token = '<|endoftext|>' (tokenizer_config.json); harvest manifest bos_id 100257"},
    "gemma": {"source": "S3 config.json at cc012e0a (text_config) + Gemma3TextConfig defaults", "hidden_size": 2560, "intermediate_size": 10240,
              "num_hidden_layers": 34, "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 256, "query_pre_attn_scalar": 256,
              "hidden_activation": "gelu_pytorch_tanh", "rms_norm_eps": 1e-06, "sliding_window": 1024, "sliding_window_pattern": 6,
              "rope_scaling": {"factor": 8.0, "rope_type": "linear"}, "final_logit_softcapping": None, "attn_logit_softcapping": None,
              "tie_word_embeddings": True, "bos_token_id": 2},
    "qwen": {"source": "S3 config.json at 906bfd4b", "hidden_size": 2560, "intermediate_size": 9728, "num_hidden_layers": 36,
             "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "hidden_act": "silu", "rms_norm_eps": 1e-06,
             "use_sliding_window": False, "sliding_window": None, "rope_theta": 1000000, "tie_word_embeddings": True,
             "bos_token_id": 151643, "harvest_bos_id": None},
}


def find(key: str, pat: str) -> dict:
    text = FILES[key].read_text()
    n = text.count(pat)
    assert n == 1, f"{FILES[key].name}: pattern found {n} times: {pat[:60]!r}"
    i = text.index(pat)
    line = text[:i].count("\n") + 1
    return {"file": str(FILES[key].relative_to(TF.parents[1])), "line": line, "code": pat.strip()}


def main():
    out = {"transformers": "5.20.2 (harvest venv; E1/E1b ran 5.9.0, whose olmo3/gemma3/qwen3 decoder layers our adapter asserts by module name)",
           "config": CONFIG, "entries": {e: {m: find(*v) for m, v in d.items()} for e, d in PAT.items()}}
    for m, c in CONFIG.items():
        c["mlp_ratio"] = round(c["intermediate_size"] / c["hidden_size"], 4)
    json.dump(out, open(OUT, "w"), indent=1)
    for e, d in out["entries"].items():
        print(e)
        for m, r in d.items():
            print(f"   {m:14s} {r['file'].split('/')[-1]}:{r['line']}  {r['code'].splitlines()[0][:110]}")
    print({m: (c["hidden_size"], c["intermediate_size"], c["mlp_ratio"], c["num_hidden_layers"]) for m, c in CONFIG.items()})


if __name__ == "__main__":
    main()
