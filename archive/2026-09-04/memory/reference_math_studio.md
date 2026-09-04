---
name: reference-math-studio
description: "The user's Astro/KaTeX Transformer field guide (math-studio) — where it lives, its notation and evidence-tier conventions, verify scripts, and the stale bits to expect"
metadata: 
  node_type: memory
  type: reference
  originSessionId: c756912a-bc86-44f3-9111-8cbe92da0729
  modified: 2026-08-27T18:13:16.549Z
---

**Where:** `/Users/abaybektursun/projects/linear-algebra/math-studio` (own git repo, separate from
ntm-frozen-gemma). Lessons in `src/content/lessons/0N-*.mdx`; `README.md` + `docs/quality.md` are the
product contract; `npm run build` = `astro check && astro build` (fast, safe locally); `npm run audit`
runs a heavy headless-browser gate.

**Conventions that must be kept when adding a lesson:**
- Exact notation of lessons 1–4: tokens $t_1..t_T$, $x_i^{(l)}$ with coordinate $c$, $u_i=\operatorname{Norm}_1(x_i^{(l)})$,
  $r_i$, $o_i$, $m_i$, $x_i'$; attention $s_{ij}, M_{ij}, a_{ij}, z_i, Q,K,V,S,A,Z$, $W_O$, $z_i^{\mathrm{cat}}$;
  lesson 4: $\Delta W$, consensus Gram $G$ over $F$ fine-tunes, $n=d_{\mathrm{model}}$, $\lambda_c,e_c$, $k$, frame $U$,
  Adam $m_t,v_t,\hat m_t,\hat v_t,\beta_1,\beta_2,\eta,\epsilon,D_t$, $\mu,\sigma,r$, $\nabla_WL=\delta x^{\mathsf T}$,
  $\Gamma=\sum_p\delta_px_p^{\mathsf T}$, $\mathrm{mag}_j,\mathrm{cons}_j$, gain $\gamma_j$ (lesson 1 wrote it $g$), loss $L$.
  Known pre-existing collisions: $L$ (loss vs layer count), $R$ (rotation vs RoPE), $\epsilon$ (RMS vs Adam).
- Evidence-tier marks `<p className="tier" data-tier="A|B|C|D|E">` (A proved · B assumed · C approximated ·
  D measured · E reported-from-paper; E added 2026-08-27 in `src/styles/pages/lesson.css`).
- Every proved spine ships a mechanical check: `scripts/verify_gradient_sink_math.py` (lesson 4, A1–A19),
  `scripts/sinkform/run_all.py` (B1–B12, with mutants), `scripts/verify_three_sinks_math.py` (lesson 5, S1–S13).
- KaTeX runs `strict: 'error'`: line breaks only inside environments, no unicode in math; `\{ \}` inside
  `<td>` inline math survives MDX. Use `ResponsiveMath` with `wide`/`compact` for anything wide.

**Stale bits (as of 2026-08-27):** `scripts/audit.mjs` hard-codes a 3-lesson runway (`Lesson 0X / 03`) —
already broken by lesson 4; the homepage hero card still says `01 / 03`. Neither Playwright nor the Chrome
extension MCP was connected in this environment, so visual checks fall back to build + HTML greps.

**Why:** the user wants new sections to reuse the existing symbols exactly; deviating silently is the failure
mode. **How to apply:** read lessons 1–4 before writing; reuse tier marks; add a verify script for new tier-A
claims; run `npm run build` then `npm run clean`.

Related: [[project-programs]] (the gradient-sink program the lessons document), [[feedback-provenance-discipline]].
