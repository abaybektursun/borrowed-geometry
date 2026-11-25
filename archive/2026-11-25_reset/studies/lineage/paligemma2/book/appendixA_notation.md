# Appendix A — Notation & the SVD cheat-sheet

> *One page to keep open while reading. Everything here is defined in the chapters; this is the anchor,
> not the teaching.*

---

## Symbols

| Symbol | Meaning | First built |
|--------|---------|-------------|
| `x` | input vector to a layer (previous layer's activation) | Ch 1 |
| `W`, `b` | a layer's weight matrix and bias (the **does** side) | Ch 1 |
| `φ` | a fixed entry-wise nonlinearity | Ch 1 |
| `h = φ(Wx+b)` | **activation** — the vector a layer makes (the **holds** side) | Ch 1 |
| `d`, `dᵢ` | a **direction**; a **feature** direction (decoder) | Ch 2, Ch 6 |
| `eᵢ` | a feature's **encoder** direction (detector) | Ch 6 |
| `⟨h, d⟩` | dot product = projection of `h` onto `d` = "how much of `d` is present" | Ch 2 |
| `h = ⟨h,d⟩d + h_⊥` | projection split: part along `d`, part orthogonal | Ch 2 |
| `aᵢ = ReLU(⟨h, eᵢ⟩ + bᵢ)` | feature `i`'s **strength** (≥ 0) | Ch 6 |
| `h ≈ Σᵢ aᵢ dᵢ` | activation as a sparse sum of features | Ch 6 |
| `W = UΣVᵀ` | **SVD** — rotate, stretch, rotate | Ch 3 |
| `σᵢ` | singular values (stretch amounts), `σ₁ ≥ σ₂ ≥ …` | Ch 3 |
| `Wvᵢ = σᵢuᵢ` | input direction `vᵢ` → output direction `uᵢ`, scaled by `σᵢ` | Ch 3 |
| rank / eff-rank | number of non-(near)-zero `σᵢ` = number of ellipse axes | Ch 3 |
| energy `‖W‖² = Σσᵢ²` | total squared stretch | Ch 3 |
| `out = Σⱼ softmax(q·kⱼ)vⱼ` | **attention** = content-addressable lookup | Ch 4 |
| residual stream | shared running vector layers *add* to | Ch 4 |
| `L`, `η` | loss; learning-rate (step size) | Ch 5 |
| `δ = ∂L/∂y` | error signal arriving at a layer's output | Ch 5 |
| `ΔW = −η δxᵀ` | the weight edit — an **outer product** (per step); `Σ_t` over the run | Ch 5, Ch 16 |
| `M = UᵀΔWV` | the change in the base model's SVD basis | Ch 15 |
| gain / routing | diagonal of `M` (rescale same pairing) / off-diagonal (new pairing) | Ch 15 |
| out-of-span | part of `ΔW` outside the truncated basis (truncation-relative) | Ch 3, Ch 15 |
| CKA / mutual-kNN | rotation-blind geometry similarity instruments | Ch 7 |
| KL | output-distribution divergence | Ch 7 |
| decodability | how well a simple probe recovers a property (**encoded**) | Ch 9 |
| causal-use | behavioral change when a property's carrier is ablated (**used**) | Ch 9 |
| width(C) | `1 − mean_{decodability ≥ τ} causal-use` — fault-line width (**ours**) | Ch 9 |
| `S_A`, `S_B` | preservation of the vision / language tower | Ch 11 |

---

## The SVD, in six lines (Ch 3)

1. **Every** matrix sends the unit circle to an ellipse. Always.
2. So every matrix is **rotate → stretch-along-axes → rotate**: `W = UΣVᵀ`.
3. `U`, `V` are rotations (orthonormal, length-preserving); `Σ` is the only scaling (diagonal, ≥ 0).
4. One direction at a time: `Wvᵢ = σᵢuᵢ` — that single equation *is* the SVD.
5. **Rank** = how many axes the ellipse has; **energy** `Σσᵢ²` = total squared stretch.
6. **Full** basis = exact, nothing "outside." **Truncated** (top-`r`) basis = a choice, and only then
   does "out-of-span" mean anything. *Always say which basis.* (The buried body that returns in Ch 15.)

---

## The spine, in one line

> A model **holds** vectors (`h`, read above the fault line by probes/geometry/KL) and **does** maps
> (`W`, read below it by causal swap/patch and behavioral eval). They move independently. **The measure
> is not the mechanism.**

## The gradient, in one line

> `ΔW = −η δxᵀ`: reads in-span (`x`, the held activations) → no new features; writes possibly out-of-span
> (`δ`); sum of many → full-rank; off-diagonal → routing. *Lazy in features, rich in coupling.* (Ch 16.)
