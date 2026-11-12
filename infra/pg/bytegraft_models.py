"""BYTEGRAFT models and patches (studies/bytegraft/SPEC.md §3.1, §3.2, §3.5).

Pins, load, the state hash, the patch format, its validator, and the operations on whole states: apply, compose, dose,
twin (the shuffled patch), delta. Transformers is imported inside `load`, so the patch logic runs with torch, numpy and safetensors alone.

A state is a dict of tensor name to CPU tensor. A patch applies to S alone, with no donor present. Size N is the count of
F32 stored numbers: a small value costs the same as a large one, and indices do not count.
Fail loud: no try/except, no fallback.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
from dataclasses import dataclass, field

import numpy as np
import torch
from safetensors.numpy import load_file, save_file

PINS = {
    "stage1_1b": {"repo": "allenai/Bolmo-1B-Stage1", "revision": "c5ac3c1b61f925518a1e5dbb4ea4ee67f38f1050"},
    "final_1b": {"repo": "allenai/Bolmo-1B", "revision": "452690a8cfab1dd1ec27b74f2667632f17a21b46"},
    "token_1b": {"repo": "allenai/OLMo-2-0425-1B", "revision": "a1847dff35000b4271fa70afc5db10fd29fedbdf"},
}
ROOM_PINS = {"stage1_7b": {"repo": "allenai/Bolmo-7B-Stage1", "revision": "36da4529"}}     # `hnetroom` only, §3.1
# wire's first host of another family. Verified on the Hub's metadata endpoints on 2026-11-12 (no weights read): main at this commit,
# last modified 2023-07-09, public; model.safetensors 2,930,002,184 bytes (float16). Seeded to the S3 weight cache under tag pythia_1b4;
# not in the shared infra/pg/matrix_repo_facts.json. `load` checks the snapshot's config against PYTHIA_CONFIG.
# wire's Llama-type hosts (GRAFT step 38), kept unseen for the swarm. Their configs were read from the weight cache's config.json by the
# coordinator. dscoder's pin is the repository's refs/pr/3 snapshot (the conversion bot's model.safetensors): main (c919139c...) holds
# only a .bin, which the seeder skips.
HOST_PINS = {"pythia_1b4": {"repo": "EleutherAI/pythia-1.4b", "revision": "fedc38a16eea3bd36a96b906d78d11d2ce18ed79"},
             "smollm2": {"repo": "HuggingFaceTB/SmolLM2-1.7B", "revision": "effd688a12921b4cc83e3312b6feb579f70f9c71"},
             "dscoder": {"repo": "deepseek-ai/deepseek-coder-1.3b-base", "revision": "5c35001666790ef534566439e4976b0c275eeb48"}}
PYTHIA_CONFIG = {"architectures": ["GPTNeoXForCausalLM"], "model_type": "gpt_neox", "num_hidden_layers": 24, "num_attention_heads": 16,
                 "hidden_size": 2048, "intermediate_size": 8192, "rotary_pct": 0.25, "rotary_emb_base": 10000, "use_parallel_residual": True,
                 "vocab_size": 50304, "bos_token_id": 0, "eos_token_id": 0, "tie_word_embeddings": False, "layer_norm_eps": 1e-05}
LLAMA_FACTS = ("architectures", "model_type", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "hidden_size", "intermediate_size",
               "rms_norm_eps", "rope_theta", "rope_scaling", "tie_word_embeddings", "bos_token_id", "eos_token_id", "vocab_size")
HOST_CONFIGS = {   # per host, the verified config facts `load` compares, and the class it must load as (transformers' own)
    "pythia_1b4": (PYTHIA_CONFIG, "GPTNeoXForCausalLM"),
    "smollm2": (dict(zip(LLAMA_FACTS, (["LlamaForCausalLM"], "llama", 24, 32, 32, 2048, 8192, 1e-05, 130000.0, None, True, 0, 0, 49152)))
                | {"attention_bias": False}, "LlamaForCausalLM"),
    "dscoder": (dict(zip(LLAMA_FACTS, (["LlamaForCausalLM"], "llama", 24, 16, 16, 2048, 5504, 1e-06, 100000.0, {"type": "linear", "factor": 4.0},
                                        False, 32013, 32014, 32256))) | {"max_position_embeddings": 16384}, "LlamaForCausalLM"),
}


def config_facts(config, want: dict) -> dict:
    """The config's values for the keys of `want`; rope_scaling as {"type", "factor"} (transformers 4.57 adds rope_type beside type)."""
    got = {k: getattr(config, k) for k in want}
    if isinstance(got.get("rope_scaling"), dict):
        rs = got["rope_scaling"]
        got["rope_scaling"] = {"type": rs.get("rope_type", rs.get("type")), "factor": rs["factor"]}
    return got
TOKENIZER_PIN = {"repo": "allenai/dolma2-tokenizer", "revision": "5292e5d6c0f40b67cc765fe41bec991cf4345b5c"}
N_KEYS_BOLMO = 263
N_KEYS_BODY = 176
PARTS = ("body", "decoder", "encoder", "head_norm", "predictor")
LAYER_ORDER = "layer_order"  # state key that `repeat` adds; state_root covers it, load_state refuses it until J5a
SPARSE_BITS = 40             # LoTA: 32 for the value, 8 for delta-coded indices
VALUE_BITS = 32
NEURON_KEY = re.compile(r"^model\.layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$")
NEURON_SLICES = {"gate_row": "gate_proj", "up_row": "up_proj", "down_col": "down_proj"}   # row n of gate and up, column n of down
# Attention head h of a body layer, head dimension D: rows h*D to (h+1)*D of q_proj, k_proj and v_proj, the same columns of o_proj
# (`modeling_bolmo.py:240, :250-252, :282-283`; no GQA at 1B, `num_key_value_heads` equals `num_attention_heads` in config.json), and
# entries h*D to (h+1)*D of the q_norm and k_norm gains, which scale head h's coordinates alone after the shared RMS (`:86`, `:246-248`).
HEAD_SLICES = {"q_rows": "q_proj", "k_rows": "k_proj", "v_rows": "v_proj", "o_cols": "o_proj", "q_gain": "q_norm", "k_gain": "k_norm"}
BODY_KEY = re.compile(r"^model\.layers\.(\d+)\.")
ARRAY_FIELDS = {"sparse": ("idx", "values"), "lowrank": ("U", "V"), "repeat": ()}
OP_FIELDS = {"sparse": {"op", "tensor", "idx", "values"}, "lowrank": {"op", "tensor", "U", "V"}, "repeat": {"op", "i", "j"}}
META_FILE = "patch_meta.json"   # {"tools": [one tool class per op]}, beside the patch; the validator never reads it
UNLABELLED = "LLM-written"


# --------------------------------------------------------------------------------------------------- load
def snapshot_path(pin: dict) -> pathlib.Path:
    """The pinned snapshot in the local HF cache. A missing snapshot raises: no hub fallback."""
    hub = pathlib.Path(os.environ["HF_HUB_CACHE"])
    path = hub / f"models--{pin['repo'].replace('/', '--')}" / "snapshots" / pin["revision"]
    assert path.is_dir(), f"pinned snapshot missing: {path}"
    return path


def load(key: str, device: str = "cuda", dtype=torch.float32, revision: str | None = None):
    """The pinned model in eval(), `sdpa`. Bolmo's inner tokenizer reads the pinned local dolma2 snapshot. `revision` (a commit hash)
    loads that snapshot of the key's repo in place of the pin (dist_1: earlier checkpoints of the token model)."""
    from transformers import AutoConfig, AutoModelForCausalLM
    pin = {**PINS, **ROOM_PINS, **HOST_PINS}[key]
    path = snapshot_path(pin if revision is None else {**pin, "revision": revision})
    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    if key in HOST_PINS:
        want, cls = HOST_CONFIGS[key]
        got = config_facts(config, want)
        assert got == want, f"{key}: the snapshot's config differs from the verified one: {got}"
    elif key != "token_1b":
        config.tokenizer_config["original_identifier"] = str(snapshot_path(TOKENIZER_PIN))
    if key not in HOST_PINS:
        model = AutoModelForCausalLM.from_pretrained(path, config=config, dtype=dtype, attn_implementation="sdpa", trust_remote_code=True)
    else:                                            # a host: transformers' own class, and no weights the config leaves out
        import transformers
        model, info = AutoModelForCausalLM.from_pretrained(path, config=config, dtype=dtype, attn_implementation="sdpa", trust_remote_code=True,
                                                           output_loading_info=True)
        assert type(model) is getattr(transformers, cls), f"{key}: loaded as {type(model).__module__}.{type(model).__name__}, not transformers' own {cls}"
        assert not [k for k in info["unexpected_keys"] if k.endswith(".bias")], f"{key}: the checkpoint holds biases the config leaves out: {info['unexpected_keys']}"
        tied = {"lm_head.weight"} if want.get("tie_word_embeddings") else set()      # a tied output matrix is the embedding's own
        assert set(info["missing_keys"]) <= tied, f"{key}: weights missing from the checkpoint would load at random: {info['missing_keys']}"
        print(f"[models] {key}: loaded as transformers' {cls}; unexpected keys {info['unexpected_keys']}, missing keys {info['missing_keys']}", flush=True)
    return model.to(device).eval()


def tokenizer_for(key: str, model):
    """Bolmo's tokenizer is the model's own. O's, and a host of another family's, is its repo's."""
    if key not in ("token_1b",) + tuple(HOST_PINS):
        return model.model.tokenizer
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(snapshot_path({**PINS, **HOST_PINS}[key]))


def state_of(model) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def load_state(model, state: dict):
    """Writes a state into a model. Strict, so a `layer_order` key or a missing tensor raises."""
    model.load_state_dict(state, strict=True)


def keys_shapes(state: dict) -> dict:
    return {k: tuple(v.shape) for k, v in state.items()}


def tensor_sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().to(torch.float32).contiguous().numpy().tobytes()).hexdigest()


def state_root(state: dict) -> str:
    """sha256 over sorted (name, sha256 of bytes after the cast to F32)."""
    h = hashlib.sha256()
    for name in sorted(state):
        h.update(name.encode() + b"\0" + tensor_sha(state[name]).encode() + b"\0")
    return h.hexdigest()


def neuron_slice(state: dict, layer: int, n: int, key: str) -> torch.Tensor:
    """The gate row, up row or down column (`key` in NEURON_SLICES) of neuron n of body `layer` in a state, as a view."""
    t = state[f"model.layers.{int(layer)}.mlp.{NEURON_SLICES[key]}.weight"]
    return t[:, int(n)] if key == "down_col" else t[int(n)]


def head_slice(state: dict, layer: int, span, key: str) -> torch.Tensor:
    """The q, k or v rows, the o columns, or the q_norm or k_norm gain entries (`key` in HEAD_SLICES) of one attention head of body
    `layer` in a state, as a view; `span` is the head's [first, last + 1) row of q_proj, h*D to (h+1)*D."""
    a, b = int(span[0]), int(span[1])
    t = state[f"model.layers.{int(layer)}.self_attn.{HEAD_SLICES[key]}.weight"]
    return t[:, a:b] if key == "o_cols" else t[a:b]


# --------------------------------------------------------------------------------------------------- patch
class PatchError(ValueError):
    """A refused patch. `code` is fixed, so an editor reads the same error for the same fault."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}")
        self.code = code


@dataclass
class Patch:
    ops: list = field(default_factory=list)
    arrays: dict = field(default_factory=dict)
    tools: list = field(default_factory=list)   # tool class per op, in `patch_meta.json`; a missing label reads LLM-written

    def size(self) -> int:
        return sum(_op_size(op, self.arrays) for op in self.ops)

    def bits(self) -> int:
        """Bits with indices: 40 per sparse value, 32 per stored number otherwise."""
        total = 0
        for op in self.ops:
            total += _op_size(op, self.arrays) * (SPARSE_BITS if op["op"] == "sparse" else VALUE_BITS)
        return total

    def write(self, path):
        d = pathlib.Path(path)
        d.mkdir(parents=True, exist_ok=True)
        (d / "patch.json").write_text(json.dumps(self.ops, indent=1))
        save_file(self.arrays, str(d / "patch.safetensors"))
        if self.tools:
            (d / META_FILE).write_text(json.dumps({"tools": self.op_tools()}))

    @classmethod
    def read(cls, path) -> "Patch":
        d = pathlib.Path(path)
        meta = d / META_FILE
        tools = json.loads(meta.read_text())["tools"] if meta.is_file() else []
        return cls(json.loads((d / "patch.json").read_text()), load_file(str(d / "patch.safetensors")), tools)

    def op_tools(self) -> list:
        """Tool class per op. An op with no label reads LLM-written."""
        labels = list(self.tools) + [None] * (len(self.ops) - len(self.tools))
        return [t or UNLABELLED for t in labels[:len(self.ops)]]

    def select(self, keep: list) -> "Patch":
        """The patch of the ops at positions `keep`, with their arrays and labels."""
        ops = [self.ops[i] for i in keep]
        names = {op[f] for op in ops for f in ARRAY_FIELDS[op["op"]]}
        tools = self.op_tools()
        return Patch(ops, {k: v for k, v in self.arrays.items() if k in names}, [tools[i] for i in keep])


def _op_size(op: dict, arrays: dict) -> int:
    if op["op"] == "sparse":
        return int(arrays[op["values"]].size)
    if op["op"] == "lowrank":
        u, v = arrays[op["U"]], arrays[op["V"]]
        return (u.shape[0] + v.shape[0]) * u.shape[1]
    return 2


def _names_donor(op: dict) -> bool:
    text = json.dumps(op).lower()
    return "donor" in text or "final_1b" in text or PINS["final_1b"]["repo"].lower() in text


def _check_schema(op: dict):
    if _names_donor(op):
        raise PatchError("names_donor", json.dumps(op))
    kind = op.get("op")
    if kind not in OP_FIELDS:
        raise PatchError("unknown_op", str(kind))
    for name, value in op.items():
        if isinstance(value, (bool, int, float)) and not (kind == "repeat" and name in ("i", "j")):
            raise PatchError("number_in_json", f"{name}={value}")
    if set(op) != OP_FIELDS[kind]:
        raise PatchError("bad_fields", f"{kind}: {sorted(op)}")


def _check_keys(op: dict, arrays: dict, used: set):
    for f in ARRAY_FIELDS[op["op"]]:
        name = op[f]
        if name in used:
            raise PatchError("shared_key", name)
        used.add(name)
        if name not in arrays:
            raise PatchError("missing_array", name)


def _check_values(name: str, a: np.ndarray):
    if a.dtype != np.float32:
        raise PatchError("not_f32", f"{name}: {a.dtype}")
    if not np.isfinite(a).all():
        raise PatchError("not_finite", name)


def _check_sparse(op: dict, arrays: dict, shapes: dict):
    idx, values = arrays[op["idx"]], arrays[op["values"]]
    if op["tensor"] not in shapes:
        raise PatchError("unknown_tensor", op["tensor"])
    _check_values(op["values"], values)
    if idx.dtype.kind not in "iu" or idx.ndim != 1:
        raise PatchError("bad_index", f"{op['idx']}: {idx.dtype}, ndim {idx.ndim}")
    if values.ndim != 1 or len(values) != len(idx):
        raise PatchError("length_mismatch", f"{values.shape} against {idx.shape}")
    n = int(np.prod(shapes[op["tensor"]], dtype=np.int64))
    if len(idx) and (int(idx.min()) < 0 or int(idx.max()) >= n):
        raise PatchError("bad_index", f"{op['idx']} outside [0, {n})")
    if len(np.unique(idx)) != len(idx):
        raise PatchError("bad_index", f"{op['idx']} repeats an entry")


def _check_lowrank(op: dict, arrays: dict, shapes: dict):
    u, v = arrays[op["U"]], arrays[op["V"]]
    if op["tensor"] not in shapes:
        raise PatchError("unknown_tensor", op["tensor"])
    _check_values(op["U"], u)
    _check_values(op["V"], v)
    shape = shapes[op["tensor"]]
    if len(shape) != 2 or u.ndim != 2 or v.ndim != 2 or (u.shape[0], v.shape[0]) != shape or u.shape[1] != v.shape[1]:
        raise PatchError("bad_shape", f"{op['tensor']} {shape}: U {u.shape}, V {v.shape}")


def _n_layers(shapes: dict) -> int:
    return 1 + max(int(m.group(1)) for k in shapes if (m := BODY_KEY.match(k)))


def _check_repeat(op: dict, shapes: dict, accept_repeat: bool):
    if not accept_repeat:
        raise PatchError("repeat_not_accepted", "accepted after job J5a")
    n = _n_layers(shapes)
    for f in ("i", "j"):
        if not isinstance(op[f], int) or isinstance(op[f], bool) or not 0 <= op[f] < n:
            raise PatchError("bad_shape", f"repeat {f}={op[f]} outside [0, {n})")


def validate(patch: Patch, shapes: dict, cap: int, accept_repeat: bool = False) -> int:
    """Raises PatchError with a fixed code, or returns N. `shapes` maps S's tensor names to shapes."""
    used: set = set()
    for op in patch.ops:
        _check_schema(op)
        _check_keys(op, patch.arrays, used)
        if op["op"] == "sparse":
            _check_sparse(op, patch.arrays, shapes)
        elif op["op"] == "lowrank":
            _check_lowrank(op, patch.arrays, shapes)
        else:
            _check_repeat(op, shapes, accept_repeat)
    extra = set(patch.arrays) - used
    if extra:
        raise PatchError("unused_array", str(sorted(extra)))
    n = patch.size()
    if n > cap:
        raise PatchError("over_cap", f"{n} > {cap}")
    return n


def patch_from_support(support: dict, state: dict) -> Patch:
    """A sparse patch that writes `state`'s values at `support` (tensor name to flat indices)."""
    ops, arrays = [], {}
    for i, name in enumerate(sorted(support)):
        idx = torch.as_tensor(support[name], dtype=torch.long).cpu()
        if idx.numel() == 0:
            continue
        values = state[name].to(torch.float32).view(-1)[idx]
        arrays[f"a{i}.idx"] = idx.numpy().astype(np.int64)
        arrays[f"a{i}.values"] = values.numpy().copy()
        ops.append({"op": "sparse", "tensor": name, "idx": f"a{i}.idx", "values": f"a{i}.values"})
    return Patch(ops, arrays)


# --------------------------------------------------------------------------------------------------- apply
def _lowrank_add(t: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """S + U Vᵀ, summed one rank-1 term at a time in F64 and cast last. Elementwise IEEE operations in a fixed order
    use no BLAS, so the result does not depend on the instance type or the thread count."""
    out = t.double()
    for c in range(u.shape[1]):
        out = out + u[:, c:c + 1].double() * v[:, c:c + 1].double().T
    return out.float()


def _repeat_order(state: dict, op: dict) -> torch.Tensor:
    if LAYER_ORDER in state:
        order = state[LAYER_ORDER].tolist()
    else:
        order = list(range(_n_layers(state)))
    order.insert(order.index(op["j"]) + 1, op["i"])
    return torch.tensor(order, dtype=torch.long)


def apply(state: dict, patch: Patch) -> dict:
    """The one apply: CPU, 1 thread, F32 after the cast. Untouched tensors are shared with `state`, not copied."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    out, fresh = dict(state), set()
    for op in patch.ops:
        if op["op"] == "repeat":
            out[LAYER_ORDER] = _repeat_order(out, op)
            continue
        name = op["tensor"]
        assert out[name].device.type == "cpu", name
        t = out[name] if name in fresh else out[name].to(torch.float32).clone()
        fresh.add(name)
        if op["op"] == "sparse":
            idx = torch.tensor(patch.arrays[op["idx"]].astype(np.int64))
            t.view(-1)[idx] = torch.tensor(patch.arrays[op["values"]], dtype=torch.float32)
        else:
            t = _lowrank_add(t, torch.tensor(patch.arrays[op["U"]]), torch.tensor(patch.arrays[op["V"]]))
        out[name] = t
    torch.set_num_threads(threads)
    return out


def part_of(key: str) -> str:
    if key.startswith("model.layers."):
        return "body"
    if key.startswith("model.local_decoder."):
        return "decoder"
    if key.startswith("model.local_encoder.boundary_predictor_module."):
        return "predictor"
    if key.startswith("model.local_encoder."):
        return "encoder"
    if key in ("lm_head.weight", "model.norm.weight"):
        return "head_norm"
    raise KeyError(key)


def compose(a: dict, b: dict, parts) -> dict:
    """`a` with the named parts taken from `b`. An empty `parts` returns `a` by hash."""
    assert set(a) == set(b), "the two states have different keys"
    unknown = set(parts) - set(PARTS)
    assert not unknown, unknown
    return {k: (b[k] if part_of(k) in parts else a[k]) for k in a}


def with_override(state: dict, path: str) -> dict:
    """`state` replaced tensor by tensor from a safetensors file with the same keys and shapes: the control run R1's recipient,
    F with a planted defect, standing in for S."""
    from safetensors.torch import load_file
    over = load_file(path)
    assert set(over) == set(state), f"override keys differ: {sorted(set(over) ^ set(state))[:5]}"
    for k, v in over.items():
        assert v.shape == state[k].shape, k
    return {k: over[k].to(state[k].dtype) for k in state}


def graft_body(host: dict, donor: dict) -> dict:
    """`host` with every body tensor taken from `donor` by name: the token decoder O with F's body (W2, SPEC §11.1, preliminary measurement L8).
    The two models share the OLMo-2 body by name and shape; a shape mismatch raises."""
    out, n = dict(host), 0
    for k in host:
        if BODY_KEY.match(k):
            assert k in donor and donor[k].shape == host[k].shape, k
            out[k] = donor[k]
            n += 1
    assert n, "no body tensors in the host"
    return out


def dose(s_state: dict, p_state: dict, alpha: float) -> dict:
    """θ(α) = S + α(p − S) in F64, cast last. `layer_order` is structure, so it stays: dose scales numeric ops only."""
    if alpha == 1:
        return dict(p_state)
    out = {}
    for k, s in s_state.items():
        p = p_state[k]
        out[k] = s if torch.equal(s, p) else (s.double() + alpha * (p.double() - s.double())).float()
    if LAYER_ORDER in p_state:
        out[LAYER_ORDER] = p_state[LAYER_ORDER]
    return out


def delta(a: dict, b: dict) -> dict:
    """b − a per tensor, F32. delta(S, F) is the donor's Δ."""
    assert set(a) == set(b), "the two states have different keys"
    return {k: b[k].to(torch.float32) - a[k].to(torch.float32) for k in a}


def _shuffle_delta(s_state: dict, p_state: dict, gen: torch.Generator) -> dict:
    """The realized delta shuffled among its own changed entries, within each tensor. Same support, same norm."""
    out = dict(s_state)
    for name in sorted(s_state):
        s, p = s_state[name].double().view(-1), p_state[name].double().view(-1)
        d = p - s
        idx = d.nonzero().squeeze(1)
        if idx.numel() == 0:
            continue
        t = s.clone()
        t[idx] = t[idx] + d[idx[torch.randperm(idx.numel(), generator=gen)]]
        out[name] = t.view(s_state[name].shape).float()
        realized = (out[name].double() - s_state[name].double()).norm()
        assert abs(realized - d.norm()) <= 0.05 * d.norm(), f"{name}: the cast moved the shuffled patch's norm"
    return out


def _twin_rest(ops: list, arrays: dict, state: dict, gen: torch.Generator) -> Patch:
    """`lowrank`: U and V entries shuffled within each column. `repeat`: (i, j) drawn at random."""
    out_ops, out_arrays = [], {}
    n = _n_layers(state)
    for op in ops:
        if op["op"] == "repeat":
            i, j = torch.randint(n, (2,), generator=gen).tolist()
            out_ops.append({"op": "repeat", "i": i, "j": j})
            continue
        out_ops.append(op)
        for f in ("U", "V"):
            a = arrays[op[f]].copy()
            for c in range(a.shape[1]):
                a[:, c] = a[torch.randperm(a.shape[0], generator=gen).numpy(), c]
            out_arrays[op[f]] = a
    return Patch(out_ops, out_arrays)


def twin(s_state: dict, p_state: dict, seed: int, patch: Patch | None = None) -> dict:
    """§3.5. A patch with `lowrank` or `repeat` must be passed, since those shuffled patches are defined on its factors."""
    gen = torch.Generator().manual_seed(seed)
    sparse = [op for op in (patch.ops if patch else []) if op["op"] == "sparse"]
    rest = [op for op in (patch.ops if patch else []) if op["op"] != "sparse"]
    if not rest:
        return _shuffle_delta(s_state, p_state, gen)
    assert state_root(apply(s_state, patch)) == state_root(p_state), "`patch` did not produce `p_state`"
    base = _shuffle_delta(s_state, apply(s_state, Patch(sparse, patch.arrays)), gen)
    return apply(base, _twin_rest(rest, patch.arrays, s_state, gen))


def realized(s_state: dict, p_state: dict) -> dict:
    """Size audit after the cast: changed entries, Frobenius norm, tensors touched, body neurons touched."""
    changed, norm2, tensors, neurons = 0, 0.0, [], set()
    for k in sorted(s_state):
        s, p = s_state[k].to(torch.float32), p_state[k].to(torch.float32)
        moved = p != s
        n = int(moved.sum())
        if n == 0:
            continue
        changed += n
        tensors.append(k)
        norm2 += float(((p.double() - s.double()) ** 2).sum())
        m = NEURON_KEY.match(k)
        if m:
            axis = 0 if m.group(2) == "down_proj" else 1
            neurons |= {(int(m.group(1)), int(i)) for i in moved.any(axis).nonzero().squeeze(1).tolist()}
    return {"changed_entries": changed, "frobenius": norm2 ** 0.5, "tensors_touched": tensors, "neurons_touched": len(neurons)}
