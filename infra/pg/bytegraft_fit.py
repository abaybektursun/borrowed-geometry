"""BYTEGRAFT gradient path and the default coherence step (SPEC.md §7 G-GRAD, T10; RESEARCH_methods.md "Default coherence step").

`grad_pass` is the only gradient path. In `eval()` the last S mod 16 positions run a forward-only kernel step with no autograd, and
in `train()` the kernel asserts S % 64 == 0. So every gradient read pads right to a multiple of 64 and runs in `train()`.

Gradients and teachers run under BF16 autocast by default (cfg "amp"; False runs every forward of the step in F32), as Stage 2 trained: 20 KB/s against 8.7 KB/s in F32 on an L40S, with cosine 0.998 to the
F32 gradient on the whole body (`results/bytegraft/smoke/rate/`). Weights stay F32, and every score reads F32.

A batch of more than one row shifts patches unless all rows hold the same patch count (`RESEARCH_bolmo.md` Q5). Each row keeps its
own parse on its real bytes, and pad positions take the extra boundaries that bring every row to the same count. Later patches
cannot reach earlier ones, so the real bytes do not see them.

`fit` moves values on a fixed support and nothing else. Gain repair adds stored numbers off the support, so it is a chain step of
its own (`gains` in the helper library), not part of `fit`. Fail loud: no try/except, no fallback.
"""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from infra.pg import bytegraft_models as M
from infra.pg import bytegraft_score as Z

CHUNK = 64
PAD_ID = 0
TOP_K = 32
BYTES_PER_TOKEN = 6   # RESEARCH_methods.md cost basis: 166.2K bytes/s is 99.7M tokens per GPU-h
LR_GRID = (1e-6, 1e-5, 1e-4)
DEFAULTS = {
    "lr": 1e-5, "betas": (0.9, 0.95), "clip": 0.5, "warmup": 0.1, "steps": 2000, "max_tokens": 5_000_000,
    "w_kl": 1.0, "w_anchor": 0.2, "w_ce": 0.5, "batch_c": 32, "batch_o": 8, "seed": 0,
    "read_dev": None,     # callable(model) -> float, read at 25%, 50%, 100%
    "kl_line": None,      # pre-registered line on KL(S ‖ θ)
    "flat": 0.0,          # two reads closer than this are flat
    "noise": 0.0,         # A10: Gaussian noise on the support at gradient time, this share of each tensor's value rms, never stored
    "amp": True,          # BF16 autocast on CUDA for the step's forwards, model and teachers; False: F32 (review of 2026-11-10, C7)
}
READ_POINTS = (0.25, 0.5, 1.0)


def next_multiple(n: int) -> int:
    return (n + CHUNK - 1) // CHUNK * CHUNK


def equal_patches(mask: torch.Tensor, lengths: list):
    """Clears pad positions, then gives each row the boundaries it needs to reach the largest count. None if a row has no room."""
    m = mask.clone()
    for i, n in enumerate(lengths):
        m[i, n:] = False
    target = int(m.sum(1).max())
    for i, n in enumerate(lengths):
        need = target - int(m[i].sum())
        if need > m.shape[1] - n:
            return None
        m[i, n:n + need] = True
    return m


def pad_rows(model, rows: list) -> tuple:
    """(ids, mask), right-padded with id 0 to a multiple of 64, with at least one pad byte after each row for lookahead."""
    lengths = [len(r) for r in rows]
    total = next_multiple(max(lengths) + 1)
    while True:
        ids = torch.full((len(rows), total), PAD_ID, dtype=torch.long, device=model.device)
        for i, r in enumerate(rows):
            ids[i, :len(r)] = torch.tensor(r, dtype=torch.long, device=model.device)
        mask = equal_patches(Z.predictor_mask(model, ids), lengths)
        if mask is not None:
            return ids, mask
        total += CHUNK


def forward(model, rows: list, amp: bool = True) -> tuple:
    """Logits on padded rows, in the model's current mode, plus the ids and mask they were run on. BF16 autocast on CUDA unless `amp`
    is False."""
    ids, mask = pad_rows(model, rows)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda and amp):
        return model(ids, boundary_mask=mask, use_cache=False).logits, ids, mask


def grad_pass(model, batch: dict, loss_fn, names=None, amp: bool = True) -> dict:
    """The only gradient path. `batch["rows"]` is a list of id lists. `loss_fn(logits, ids, mask)` returns a scalar and must read
    real positions only. Returns name -> gradient for the parameters that got one, on `names` if given, which saves memory.
    The model's mode and requires_grad flags are restored."""
    was_training = model.training
    params = dict(model.named_parameters())
    wanted = set(params) if names is None else set(names)
    flags = {n: p.requires_grad for n, p in params.items()}
    for n, p in params.items():
        p.requires_grad_(n in wanted)
    model.zero_grad(set_to_none=True)
    model.train()
    logits, ids, mask = forward(model, batch["rows"], amp)
    assert ids.shape[1] % CHUNK == 0, ids.shape
    loss = loss_fn(logits, ids, mask)
    if loss.requires_grad:  # False when no wanted tensor reaches the loss, as with predictor weights behind the hard threshold
        loss.backward()
    grads = {n: params[n].grad.detach().clone() for n in wanted if params[n].grad is not None}
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    for n, p in params.items():
        p.requires_grad_(flags[n])
    return grads


# ------------------------------------------------------------------------------------------------ data and losses
def cute_style_row(rid: str, text: str) -> dict:
    """A D_c document, `Question: ...\\nAnswer: " ... ".`, as BOS plus byte ids. `answer` spans the bytes after the opening quote."""
    marker = "Answer: \""
    cut = text.rindex(marker) + len(marker)
    ids = [Z.BOS] + [b + Z.OFFSET for b in text.encode("utf-8")]
    start = len(text[:cut].encode("utf-8")) + 1
    return {"id": rid, "ids": ids, "answer": (start, len(ids))}


def ordinary_row(rid: str, text: str) -> dict:
    ids = [Z.BOS] + [b + Z.OFFSET for b in text.encode("utf-8")]
    return {"id": rid, "ids": ids, "answer": (1, len(ids))}


def positions(rows: list) -> tuple:
    """Row and time indices of logits that predict an answer byte: logits[t] predicts id t + 1."""
    b, t = [], []
    for i, r in enumerate(rows):
        start, end = r["answer"]
        b += [i] * (end - start)
        t += list(range(start - 1, end - 1))
    return torch.tensor(b), torch.tensor(t)


def targets(ids: torch.Tensor, mask: torch.Tensor, b: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Fused class x_{t+1} + 260·z_{t+1} on this model's own parse."""
    return ids[b, t + 1] + Z.BOUNDARY * mask[b, t + 1].long()


def kl_top(teacher_logits: torch.Tensor, logits: torch.Tensor, k: int = TOP_K) -> torch.Tensor:
    """KL(teacher ‖ θ) summed over the teacher's top-k classes, not renormalized, mean over positions."""
    logp, logq = F.log_softmax(teacher_logits.float(), -1), F.log_softmax(logits.float(), -1)
    top = logp.topk(k, dim=-1).indices
    p_top = logp.gather(-1, top)
    return (p_top.exp() * (p_top - logq.gather(-1, top))).sum(-1).mean()


def kl_full(teacher_logits: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    logp, logq = F.log_softmax(teacher_logits.float(), -1), F.log_softmax(logits.float(), -1)
    return (logp.exp() * (logp - logq)).sum(-1).mean()


@torch.no_grad()
def teacher_logits(teacher, rows: list, b: torch.Tensor, t: torch.Tensor, amp: bool = True) -> torch.Tensor:
    logits, _, _ = forward(teacher, [r["ids"] for r in rows], amp)
    return logits[b, t]


def skill_loss(rows: list, teacher, cfg: dict, terms: dict):
    """w_kl·KL(F ‖ θ) on answer positions, top-32 classes, plus w_ce·CE on gold, both on D_c. Each model reads its own parse."""
    b, t = positions(rows)
    target_f = teacher_logits(teacher, rows, b, t, cfg.get("amp", True)) if cfg["w_kl"] else None

    def loss(logits, ids, mask):
        at = logits[b.to(logits.device), t.to(logits.device)]
        ce = F.cross_entropy(at.float(), targets(ids, mask, b.to(ids.device), t.to(ids.device)))
        kl = kl_top(target_f, at) if cfg["w_kl"] else ce * 0
        terms["ce"], terms["kl"] = float(ce.detach()), float(kl.detach())
        return cfg["w_kl"] * kl + cfg["w_ce"] * ce
    return loss


def anchor_loss(rows: list, anchor, cfg: dict, terms: dict):
    """w_anchor·KL(S ‖ θ) on D_o, all real positions, all classes."""
    b, t = positions(rows)
    target_s = teacher_logits(anchor, rows, b, t, cfg.get("amp", True))

    def loss(logits, ids, mask):
        kl = kl_full(target_s, logits[b.to(logits.device), t.to(logits.device)])
        terms["anchor"] = float(kl.detach())
        return cfg["w_anchor"] * kl
    return loss


# ------------------------------------------------------------------------------------------------ the masked fit
def check_support(support: dict, params: dict):
    for name, idx in support.items():
        assert name in params, f"support names {name}, not a parameter"
        i = torch.as_tensor(idx, dtype=torch.long)
        n = params[name].numel()
        assert i.numel() == 0 or (int(i.min()) >= 0 and int(i.max()) < n), f"{name}: index outside the tensor"
        assert len(torch.unique(i)) == i.numel(), f"{name}: repeated index"


def schedule(step: int, steps: int, lr: float, warmup: float) -> float:
    """Linear warmup over 10% of the steps, then linear to 0."""
    w = max(1, int(warmup * steps))
    return lr * (step + 1) / w if step < w else lr * (steps - step - 1) / max(1, steps - w)


def next_rows(data: list, order: torch.Tensor, cursor: int, n: int) -> list:
    return [data[int(order[(cursor + j) % len(data)])] for j in range(n)]


def no_gradient(reached, names) -> list:
    """SPEC C63: the tensors among `names` the loss sent no gradient (`reached` holds every name a gradient pass returned). On Bolmo these
    are the boundary predictor's two tensors: its output is a hard boundary decision (`modeling_bolmo.py:401`), the fit passes its own
    mask, which overwrites it (:759), and the model discards the predictor's log probabilities (:1050). Every gradient fit takes this one
    rule: such a tensor's entries keep their start values, and the record lists them."""
    return sorted(set(names) - set(reached))


UNREACHED_PARTS = ("predictor",)   # SPEC C63: the parts of `M.PARTS` whose tensors the fits' loss never reaches (the boundary predictor)


def unreached(names) -> list:
    """The names among `names` in UNREACHED_PARTS: what a gradient-fitted arm's candidates leave out before any fit (sixth review, U1), so
    the arm spends its whole size on entries it can train. `no_gradient` checks the same set after the fit."""
    return sorted(n for n in names if M.part_of(n) in UNREACHED_PARTS)


def untrained(names: list, support: dict, reached, values: dict, s_params: dict) -> tuple:
    """For the support entries of tensors the loss never reached: (the support without the entries that hold S's value, the record).
    An entry that cannot train keeps its start value; where that is S's value (every reset, and any fit from S) the patch drops it and
    the stored-number count N does not count it; where it is a written patch's value the patch keeps it and N counts it, untrained.
    With no S given (`s_params` None, a fit with no teacher) nothing can be compared, so every such entry is kept and the record says so."""
    out, rec = dict(support), {}
    for n in no_gradient(reached, names):
        idx = support[n]
        if s_params is None:
            same = torch.zeros(idx.numel(), dtype=torch.bool, device=idx.device)
        else:
            same = values[n].detach().view(-1)[idx] == s_params[n].detach().to(values[n].device).view(-1)[idx]
        out[n] = idx[~same]
        rec[n] = {"support_entries": int(idx.numel()), "dropped_at_S_value": None if s_params is None else int(same.sum()),
                  "kept_untrained": int((~same).sum())}
    return out, rec


def step_grads(model, names: list, rows_c: list, rows_o: list, teacher: dict, cfg: dict) -> tuple:
    """Gradients of the three terms, summed. Returns (grads, terms)."""
    terms: dict = {}
    batch = {"rows": [r["ids"] for r in rows_c]}
    grads = grad_pass(model, batch, skill_loss(rows_c, teacher.get("F"), cfg, terms), names, cfg["amp"])
    if cfg["w_anchor"]:
        extra = grad_pass(model, {"rows": [r["ids"] for r in rows_o]}, anchor_loss(rows_o, teacher["S"], cfg, terms), names, cfg["amp"])
        grads = {n: grads[n] + extra[n] for n in grads}
    return grads, terms


def step_bytes(rows_c: list, rows_o: list, cfg: dict) -> int:
    n = len(rows_c) * next_multiple(max(len(r["ids"]) for r in rows_c) + 1)
    if cfg["w_anchor"]:
        n += len(rows_o) * next_multiple(max(len(r["ids"]) for r in rows_o) + 1)
    return n


def read_stop(reads: list, cfg: dict, kl_mean: float):
    """The stop rule: dev flat for two reads, or KL(S ‖ θ) above its pre-registered line."""
    if cfg["kl_line"] is not None and kl_mean > cfg["kl_line"]:
        return "kl_line"
    if len(reads) >= 2 and abs(reads[-1]["dev"] - reads[-2]["dev"]) <= cfg["flat"]:
        return "dev_flat"
    return None


def shake(params: dict, values: dict, support: dict, names: list, sigma: float, gen: torch.Generator):
    """The support at values + noise, for one gradient. `move_values` writes the real values back, so nothing noisy is stored."""
    with torch.no_grad():
        for n in names:
            v = values[n].detach()
            noise = torch.randn(v.shape, generator=gen).to(v.device)
            params[n].view(-1)[support[n]] = v + sigma * v.pow(2).mean().sqrt() * noise


def move_values(params: dict, values: dict, support: dict, optim, grads: dict, names: list, lr: float, clip: float) -> dict:
    """One clipped optimizer step on the support values, written back into the model. A tensor the loss sent no gradient keeps its values
    (its parameter has no gradient, so the optimizer skips it; SPEC C63), and writing it back removes any noise `shake` put there. Returns
    its norms."""
    old = {n: v.detach().clone() for n, v in values.items()}
    for n in names:
        values[n].grad = grads[n].view(-1)[support[n]] if n in grads else None
    grad_norm = float(torch.nn.utils.clip_grad_norm_(list(values.values()), clip))
    for group in optim.param_groups:
        group["lr"] = lr
    optim.step()
    with torch.no_grad():
        for n in names:
            params[n].view(-1)[support[n]] = values[n]
    update = sum(float(((values[n].detach() - old[n]).double() ** 2).sum()) for n in names) ** 0.5
    return {"grad_norm": grad_norm, "update_norm": update, "grad_norm_tensor": {n: float(grads[n].norm()) for n in names if n in grads}}


def fit(model, support: dict, teacher: dict, d_c: list, d_o: list, cfg: dict) -> dict:
    """The default coherence step on `support` (tensor name to flat indices). `teacher` holds {"F": donor, "S": anchor}. The
    model starts at S + P and ends at the fitted values. Returns the record for `fit.parquet` and the patch. Support entries in tensors
    the loss never reaches keep their start values (SPEC C63, `untrained`): `no_gradient_tensors` in the record."""
    cfg = {**DEFAULTS, **cfg}
    params = dict(model.named_parameters())
    check_support(support, params)
    support = {n: torch.as_tensor(i, dtype=torch.long, device=model.device) for n, i in support.items()}
    size = sum(i.numel() for i in support.values())
    record = {"mask_size": size, "rows": [], "reads": [], "data_ids": [], "bytes": 0, "stopped": None, "seconds": 0.0,
              "changed_entries": 0, "cfg": {k: v for k, v in cfg.items() if not callable(v)}, "optimizer": None}
    if size == 0:
        record["patch"] = M.Patch()
        return record
    names = sorted(n for n in support if support[n].numel())
    before = {n: params[n].detach().clone() for n in names}
    values = {n: torch.nn.Parameter(params[n].detach().view(-1)[support[n]].clone()) for n in names}
    optim = torch.optim.AdamW(list(values.values()), lr=cfg["lr"], betas=cfg["betas"], weight_decay=0.0)
    record["optimizer"] = {k: optim.param_groups[0][k] for k in ("weight_decay", "betas", "eps")}
    gen = torch.Generator().manual_seed(cfg["seed"])
    order_c, order_o = torch.randperm(len(d_c), generator=gen), torch.randperm(len(d_o), generator=gen) if d_o else None
    points = {max(1, round(p * cfg["steps"])) for p in READ_POINTS}
    t0, anchors, reached = time.time(), [], set()
    for step in range(cfg["steps"]):
        rows_c = next_rows(d_c, order_c, step * cfg["batch_c"], cfg["batch_c"])
        rows_o = next_rows(d_o, order_o, step * cfg["batch_o"], cfg["batch_o"]) if cfg["w_anchor"] else []
        if cfg["noise"]:
            shake(params, values, support, names, cfg["noise"], gen)
        grads, terms = step_grads(model, names, rows_c, rows_o, teacher, cfg)
        reached |= set(grads)
        lr = schedule(step, cfg["steps"], cfg["lr"], cfg["warmup"])
        row = move_values(params, values, support, optim, grads, names, lr, cfg["clip"])
        ids = [r["id"] for r in rows_c + rows_o]
        record["data_ids"] += ids
        record["bytes"] += step_bytes(rows_c, rows_o, cfg)
        record["rows"].append({"step": step, "lr": lr, **terms, **row, "data_ids": ids})
        anchors.append(terms.get("anchor", 0.0))
        if step + 1 in points and cfg["read_dev"] is not None:
            record["reads"].append({"step": step + 1, "dev": cfg["read_dev"](model), "kl_s": sum(anchors) / len(anchors)})
            anchors, record["stopped"] = [], read_stop(record["reads"], cfg, record["reads"][-1]["kl_s"])
        if record["stopped"] is None and record["bytes"] >= cfg["max_tokens"] * BYTES_PER_TOKEN:
            record["stopped"] = "max_tokens"
        if record["stopped"]:
            break
    s_ref = dict(teacher["S"].named_parameters()) if "S" in teacher else None
    kept, record["no_gradient_tensors"] = untrained(names, support, reached, params, s_ref)
    return finish(record, model, params, names, support, before, t0, kept)


def finish(record: dict, model, params: dict, names: list, support: dict, before: dict, t0: float, kept=None) -> dict:
    """Audits the realized change: nothing moved off the support, and it counts entries that moved after the cast. The patch holds
    `kept` (default the support): the support less the untrained entries at S's value (SPEC C63)."""
    changed = 0
    for n in names:
        moved = params[n].detach() != before[n]
        on = torch.zeros(moved.numel(), dtype=torch.bool, device=moved.device)
        on[support[n]] = True
        assert not (moved.view(-1) & ~on).any(), f"{n}: entries moved off the support"
        changed += int(moved.sum())
    record["changed_entries"] = changed
    record["seconds"] = time.time() - t0
    kept = support if kept is None else kept
    record["patch"] = M.patch_from_support({n: kept[n].cpu() for n in names if kept[n].numel()}, {n: params[n].detach().cpu() for n in names})
    record["patch"].tools = ["gradient"] * len(record["patch"].ops)
    return record


def scale_fit(model, columns: dict, teacher: dict, d_c: list, d_o: list, cfg: dict) -> dict:
    """One learned multiplier per down-projection column (stage A of round 1, adoption A4): W[:, n] = m_n · W_0[:, n] for the columns
    `columns` {down_proj tensor name: column indices}, fit on the default coherence step's losses and data with every other weight
    held fixed. Multipliers start at 1 and may take either sign. A multiplier's step size is cfg["lr"] over the rms of the chosen
    columns' entries, so one step moves an entry about as far as `fit` moves one at the same lr. The gradient of a multiplier is
    the column's gradient dotted with its starting values. Returns `fit`'s record plus "multipliers" {name: [m per column]},
    "columns" and "lr_multiplier"; the patch holds the whole columns, H numbers each."""
    cfg = {**DEFAULTS, **cfg}
    params = dict(model.named_parameters())
    names = sorted(columns)
    if not names or any(not n.endswith("mlp.down_proj.weight") for n in names):
        raise ValueError(f"scale_fit takes down-projection columns, got {names[:3]}")
    cols = {n: torch.as_tensor(columns[n], dtype=torch.long, device=model.device) for n in names}
    height = {n: params[n].shape[0] for n in names}
    width = {n: params[n].shape[1] for n in names}
    support = {n: (torch.arange(height[n], device=model.device)[:, None] * width[n] + cols[n][None]).reshape(-1) for n in names}
    check_support(support, params)
    before = {n: params[n].detach().clone() for n in names}
    start = {n: before[n][:, cols[n]].float() for n in names}
    rms = float(torch.cat([s.reshape(-1) for s in start.values()]).pow(2).mean().sqrt())
    if rms == 0:
        raise ValueError("the chosen columns are zero, so their multipliers have no gradient")
    mult = {n: torch.nn.Parameter(torch.ones(len(cols[n]), device=model.device)) for n in names}
    optim = torch.optim.AdamW(list(mult.values()), lr=cfg["lr"] / rms, betas=cfg["betas"], weight_decay=0.0)
    gen = torch.Generator().manual_seed(cfg["seed"])
    order_c, order_o = torch.randperm(len(d_c), generator=gen), torch.randperm(len(d_o), generator=gen) if d_o else None
    points = {max(1, round(p * cfg["steps"])) for p in READ_POINTS}
    record = {"mask_size": sum(int(s.numel()) for s in support.values()), "rows": [], "reads": [], "data_ids": [], "bytes": 0, "stopped": None,
              "seconds": 0.0, "changed_entries": 0, "cfg": {k: v for k, v in cfg.items() if not callable(v)}, "lr_multiplier": cfg["lr"] / rms,
              "columns": {n: cols[n].tolist() for n in names}}
    t0, anchors = time.time(), []
    for step in range(cfg["steps"]):
        rows_c = next_rows(d_c, order_c, step * cfg["batch_c"], cfg["batch_c"])
        rows_o = next_rows(d_o, order_o, step * cfg["batch_o"], cfg["batch_o"]) if cfg["w_anchor"] else []
        grads, terms = step_grads(model, names, rows_c, rows_o, teacher, cfg)
        missing = set(names) - set(grads)
        assert not missing, f"no gradient reaches {sorted(missing)}: a fit there would do nothing"
        for n in names:
            mult[n].grad = (grads[n][:, cols[n]].float() * start[n]).sum(0)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(list(mult.values()), cfg["clip"]))
        lr = schedule(step, cfg["steps"], cfg["lr"], cfg["warmup"]) / rms
        for group in optim.param_groups:
            group["lr"] = lr
        optim.step()
        with torch.no_grad():
            for n in names:
                params[n][:, cols[n]] = (start[n] * mult[n][None]).to(params[n].dtype)
        ids = [r["id"] for r in rows_c + rows_o]
        record["data_ids"] += ids
        record["bytes"] += step_bytes(rows_c, rows_o, cfg)
        record["rows"].append({"step": step, "lr": lr, **terms, "grad_norm": grad_norm, "data_ids": ids,
                               "mult_mean": float(torch.cat([mult[n].detach() for n in names]).mean())})
        anchors.append(terms.get("anchor", 0.0))
        if step + 1 in points and cfg["read_dev"] is not None:
            record["reads"].append({"step": step + 1, "dev": cfg["read_dev"](model), "kl_s": sum(anchors) / len(anchors)})
            anchors, record["stopped"] = [], read_stop(record["reads"], cfg, record["reads"][-1]["kl_s"])
        if record["stopped"] is None and record["bytes"] >= cfg["max_tokens"] * BYTES_PER_TOKEN:
            record["stopped"] = "max_tokens"
        if record["stopped"]:
            break
    record["multipliers"] = {n: mult[n].detach().cpu().tolist() for n in names}
    return finish(record, model, params, names, support, before, t0)
