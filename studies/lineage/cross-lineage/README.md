# Cross-lineage studies

This directory holds studies whose scientific unit is the relationship between the two firewalled
PaliGemma lineages. Direct language-weight or hidden-vector comparisons across Gemma generations are
not permitted. Cross-lineage results compare normalized quantities, causal verdicts, and effect
sizes, except where an explicit coordinate-compatibility gate authorizes a shared vision-tower
analysis.

Current design:

- [`research/2026-07-15_parallax_spec.md`](research/2026-07-15_parallax_spec.md) — paired two-parent
  fusion, controlled fine-tuning, susceptibility, dynamics, causal adaptation, and access/recovery.
- [`research/2026-07-15_parallax_design_audit.md`](research/2026-07-15_parallax_design_audit.md) —
  adversarial audit, corrected confounds, 72-hour truth sprint, and big-run launch standard.
- [`config/parallax_matrix.yaml`](config/parallax_matrix.yaml) — machine-readable execution matrix
  for the one-H100 Vast.ai run.
- [`config/parallax_launch_packet.template.yaml`](config/parallax_launch_packet.template.yaml) —
  mandatory evidence packet for any stage above the big-run threshold; defaults to `NO_GO`.
- [`research/figs/parallax_lineage_gate.svg`](research/figs/parallax_lineage_gate.svg) — visual
  genealogy/firewall checkpoint: both fusion shells are config-compatible, while exact ancestry and
  forward parity remain unproven until the gated H100 preflight.

The PARALLAX design is frozen as `parallax-design-v1`. It runs only in its dedicated
`science/parallax` worktree and may not read STENCIL confirmation outputs while choosing tasks or
thresholds. H100 science remains separately gated by the runtime smoke and launch packets.
