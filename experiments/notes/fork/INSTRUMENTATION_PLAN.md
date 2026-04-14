# Instrumentation buildout plan

**Focus trigger**: after A4 v2 + A3 v2 complete (~55 min from ~16:20 UTC, i.e. ~17:15 UTC).

## MVP (ship first, smoke on a short training run)

- [x] `src/instrument.py` drafted — per-module grad norm, weight norm, drift, finite grad check, spike dumps, canary, best-so-far, in/OOD split. Smoke tests module groups against A0/A1/A5 model configs.
- [ ] `src/train.py` patch — wire `Instrumenter` into the loop. Estimated ~15 lines added, 0 removed.
- [ ] `src/model.py` patch — add optional `collect_traces=False` kwarg to `forward`. If True, return `ntm_trace` in the metrics dict.
- [ ] `src/ntm.py` patch — add optional `return_internals=False` to `ReadHead.forward`, `WriteHead.forward`, `NTMController.step`. If True, return the per-step `(k, beta, g, s, gamma, w)` tuple.
- [ ] `src/backbone.py` patch — add `GemmaSlice.forward_with_attention(x)` method that runs the slice in **eager** attention mode (not sdpa) and returns `{layer_idx: attn_weights}`. Used only by `Instrumenter._attention_entropy_from_canary`.

## Config knob

Add to yamls under a new `instrument:` section. Default off.

```yaml
instrument:
  enabled: true
  spike_gnorm_threshold: 5.0
  canary_length: 20
  canary_seed: 999999
```

Train.py reads `cfg.get("instrument", {}).get("enabled", False)`. If false, `Instrumenter` is never constructed. Primary's existing runs unaffected.

## Hook placement in train.py

```python
# Top of train():
if cfg.get("instrument", {}).get("enabled", False):
    from .instrument import Instrumenter
    inst = Instrumenter(model, out_dir, cfg, device, task)
else:
    inst = None

# In the training loop:
for step in range(total_steps):
    ...
    loss, m = model(batch)
    # existing fail-loud stays
    if not torch.isfinite(loss).all():
        raise RuntimeError(f"non-finite loss at step {step}: {m['loss']}")
    opt.zero_grad()
    loss.backward()
    if inst is not None:
        skip = inst.on_backward(model, batch, step, m["loss"])
        if skip:
            continue
    gnorm = nn.utils.clip_grad_norm_(...)
    opt.step()
    if inst is not None:
        inst.on_step(step)
    ...
    # inside the eval branch:
    if ... eval ...:
        eval_out = evaluate(...)
        if inst is not None:
            inst.on_eval(model, step, eval_out)
        ...

# At end:
if inst is not None:
    inst.on_end()
```

## Hook placement in model.py

Signature change:

```python
def forward(
    self, batch: TaskBatch, *, collect_traces: bool = False,
) -> tuple[Tensor, dict[str, Any]]:
    ...
    # Stepwise NTM + adapter + decoder loop
    ntm_trace = None
    if collect_traces:
        w_read_list, w_write_list = [], []
        shift_read_list, shift_write_list = [], []
        gamma_read_list, gamma_write_list = [], []

    ntm_state = self.ntm.init_state(B, device)
    logits_list = []
    for t in range(T):
        h = h_seq[:, t]
        if self.adapter is not None:
            h = self.adapter(h, ntm_state.r_prev)
        if collect_traces:
            r, ntm_state, internals = self.ntm.step(
                h, ntm_state, return_internals=True
            )
            w_read_list.append(internals["w_read"])
            w_write_list.append(internals["w_write"])
            shift_read_list.append(internals["shift_read"])
            shift_write_list.append(internals["shift_write"])
            gamma_read_list.append(internals["gamma_read"])
            gamma_write_list.append(internals["gamma_write"])
        else:
            r, ntm_state = self.ntm.step(h, ntm_state)
        logits_list.append(self.decoder(torch.cat([h, r], dim=-1)))
    ...
    metrics = {"loss": loss.item(), "bit_err": bit_err.item()}
    if collect_traces:
        from .instrument import NTMTrace
        metrics["ntm_trace"] = NTMTrace(
            w_read=torch.stack(w_read_list, dim=1),
            w_write=torch.stack(w_write_list, dim=1),
            shift_read=torch.stack(shift_read_list, dim=1),
            shift_write=torch.stack(shift_write_list, dim=1),
            gamma_read=torch.stack(gamma_read_list, dim=1),
            gamma_write=torch.stack(gamma_write_list, dim=1),
        )
    return loss, metrics
```

## Hook placement in ntm.py

`NTMController.step` and both heads get an optional `return_internals` flag.

```python
class ReadHead(nn.Module):
    def forward(
        self, h, w_prev, memory, *, return_internals: bool = False,
    ):
        ... (existing)
        r = (w.unsqueeze(-1) * memory).sum(dim=1)
        if return_internals:
            return r, w, {"k": k, "beta": beta, "g": g, "s": s, "gamma": gamma}
        return r, w

class WriteHead(nn.Module):
    def forward(
        self, h, w_prev, memory, *, return_internals: bool = False,
    ):
        ... (existing)
        if return_internals:
            return memory_new, w, {"k": k, "beta": beta, "g": g, "s": s, "gamma": gamma, "e": e, "a": a}
        return memory_new, w

class NTMController(nn.Module):
    def step(
        self, h_t, state, *, return_internals: bool = False,
    ):
        if return_internals:
            memory_w, w_write, wr_internals = self.write_head(
                h_t, state.w_write, state.memory, return_internals=True
            )
            r, w_read, rd_internals = self.read_head(
                h_t, state.w_read, memory_w, return_internals=True
            )
            new_state = NTMState(memory=memory_w, w_read=w_read, w_write=w_write, r_prev=r)
            return r, new_state, {
                "w_read": w_read, "w_write": w_write,
                "shift_read": rd_internals["s"], "shift_write": wr_internals["s"],
                "gamma_read": rd_internals["gamma"], "gamma_write": wr_internals["gamma"],
            }
        ...existing path...
```

## Hook placement in backbone.py

`GemmaSlice.forward_with_attention(x)` — new method, eager mode, returns dict.

```python
def forward_with_attention(self, x: Tensor) -> dict[int, Tensor]:
    """Eval-only diagnostic path. Runs the slice with eager attention so
    attention weights can be returned. Much slower than the default sdpa
    path. Call from Instrumenter only on a fixed canary batch per eval.
    """
    B, T, H = x.shape
    # Rebuild a fresh eager-attention config for this forward
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4TextDecoderLayer, Gemma4TextRotaryEmbedding,
    )
    cfg = copy.deepcopy(self.cfg)
    cfg._attn_implementation = "eager"
    # Re-instantiate layers temporarily with eager attention — or cache.
    # Actually easier: monkey-patch self.cfg._attn_implementation and
    # swap self.layers into eager mode via attribute flipping.
    saved = self.cfg._attn_implementation
    self.cfg._attn_implementation = "eager"
    for layer in self.layers:
        layer.self_attn.config._attn_implementation = "eager"
    ...
```

Actually the simplest reliable method: call each layer with `output_attentions=True` if transformers 5.5.4 supports it on `Gemma4TextDecoderLayer`. Check during build.

Fallback: manually compute attention weights post-hoc by re-running Q @ K^T inside a monkey-patched attention forward. About 20 LOC.

**Decision**: implement the monkey-patch approach (takes ~30 LOC, self-contained) because it doesn't depend on HF's output_attentions flag surface.

## Smoke test plan (before launching real runs)

1. `python -m src.instrument` — unit test (already done, module groups cover all variants).
2. `python -m src.train --config configs/A0.yaml --dry-run` — verify no instrumentation path breaks A0 (no stats matcher, no adapter).
3. Add `instrument: { enabled: true }` to `configs/A5_instr.yaml`, dry-run on GH200.
4. Inspect `instr.jsonl` — check for reasonable per-module grad norms and a valid first `eval` entry.
5. Launch A5/42 v3 with full instrumentation. Monitor `instr.jsonl` for the step-40k transient and capture a spike if it fires.

## Config files to write

- `configs/A5_instr.yaml` — A5 with `instrument.enabled: true`
- `configs/A4_L54stats_instr.yaml` — A4 rerun with instrumentation + L54 stats
- `configs/A3_L0stats_instr.yaml` — A3 rerun with instrumentation + L0 stats

## Deliverables

- `src/instrument.py` (drafted ✓)
- Patches to `src/{train,model,ntm,backbone}.py` — minimal, gated
- Instrumented re-launch of A5/42 to investigate step-40k transient and capture frozen-layer attention entropy
- `scripts/analyze_instr.py` — read `instr.jsonl` files, produce per-module grad heatmaps and in/OOD curves (text output)
- `experiments/EXP-008-A5-instrumented.md` — dedicated experiment log
