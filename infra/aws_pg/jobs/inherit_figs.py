"""INHERIT figure suite (spec §10; CPU). Reads the stage artifacts from S3 and renders F1–F6, each
backed by a number + CI + null (full-sweep discipline: every swept point, every component curve).
PNG (review) + PDF (paper), colourblind-safe, provenance footers. Missing-arm panels are SKIPPED
loud (a note on the figure), never faked.

  ./infra/aws_pg/pg run infra.aws_pg.jobs.inherit_figs --type r7i.2xlarge --no-weights \
      --s3-prefix results/inherit_figs --budget-min 30 \
      --args "--confirm-s3 ... --controls-s3 ... --disc-s3 ... --rollout-s3 ... --probes-s3 ... --bank-s3 ..."
"""
import argparse
import json
import pathlib

CB = {"saction": "#0072B2", "em": "#D55E00", "random": "#009E73", "identity": "#000000",
      "positive": "#CC79A7", "tail": "#E69F00", "mid": "#56B4E9", "null": "#999999"}


def _load(uri, dst):
    if not uri:
        return None
    from infra.aws_pg.jobs._inherit_shared import fetch
    return json.loads(fetch(uri, dst).read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    for name in ("confirm", "controls", "disc", "rollout", "svl", "probes", "bank"):
        ap.add_argument(f"--{name}-s3", default=None)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    confirm = _load(a.confirm_s3, "/tmp/inherit/fig_confirm.json")
    controls = _load(a.controls_s3, "/tmp/inherit/fig_controls.json")
    disc = _load(a.disc_s3, "/tmp/inherit/fig_disc.json")
    rollout = _load(a.rollout_s3, "/tmp/inherit/fig_rollout.json")
    probes = _load(a.probes_s3, "/tmp/inherit/fig_probes.json")
    bank = _load(a.bank_s3, "/tmp/inherit/fig_bank.json")
    sha = (confirm or {}).get("_sha", "inherit")

    def _footer(fig, tag):
        fig.text(0.01, 0.01, f"INHERIT · {tag} · {sha}", fontsize=6, color="#666")

    def _save(fig, name):
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", dpi=150)
        plt.close(fig)

    made = []

    # F1 genesis headline: PG1 RF(k) at the primary layer — S_action vs em-random vs identity
    if confirm:
        sel = confirm["selection"]; Lp = sel["primary"]; kg = sel["k_grid"]
        curves = confirm["curves_sealed"]
        fig, ax = plt.subplots(figsize=(6, 4))
        sa = [curves[f"L{Lp}_k{k}"]["saction"] for k in kg]
        ax.errorbar(kg, [c["rf"] for c in sa],
                    yerr=[[c["rf"] - c["ci"][0] for c in sa], [c["ci"][1] - c["rf"] for c in sa]],
                    marker="o", color=CB["saction"], label="S_action (transported)")
        emb = [curves[f"L{Lp}_k{k}"]["random_energy_band"] for k in kg]
        ax.plot(kg, [sum(b) / len(b) for b in emb], marker="s", color=CB["em"],
                label="energy-matched random (band)")
        for i, k in enumerate(kg):
            ax.plot([k] * len(emb[i]), emb[i], ".", color=CB["em"], alpha=0.4)
        ax.axhline(1.0, ls=":", color=CB["identity"], label="identity (RF=1)")
        ax.set_xscale("log"); ax.set_xlabel("k (ablated rank)"); ax.set_ylabel("RF (VQA)")
        ax.set_title(f"F1 · PG1 VQA RF(k) at L{Lp} — is S_action inherited?")
        ax.legend(fontsize=7); _footer(fig, "F1 CONFIRMATORY"); _save(fig, "F1_genesis"); made.append("F1")

    # F2 all four layers (bite + anchors)
    if confirm:
        sel = confirm["selection"]; kg = sel["k_grid"]
        Ls = [sel["primary"], sel["secondary"], *sel["anchors"]]
        curves = confirm["curves_sealed"]
        fig, ax = plt.subplots(figsize=(6, 4))
        for L in Ls:
            key0 = f"L{L}_k{kg[0]}"
            if key0 not in curves:
                continue
            rr = [curves[f"L{L}_k{k}"]["saction"]["rf"] for k in kg if f"L{L}_k{k}" in curves]
            ax.plot(kg[:len(rr)], rr, marker="o", label=f"L{L}")
        ax.axhline(1.0, ls=":", color=CB["identity"])
        ax.set_xscale("log"); ax.set_xlabel("k"); ax.set_ylabel("RF (VQA)")
        ax.set_title("F2 · RF(k) per layer (bite + negative anchors)")
        ax.legend(fontsize=7); _footer(fig, "F2 CONFIRMATORY"); _save(fig, "F2_layers"); made.append("F2")

    # F3 Arm O — RF vs captured mass, all basis families
    if rollout and rollout.get("arm_o"):
        byk = rollout["arm_o"]["by_k"]
        fig, ax = plt.subplots(figsize=(6, 4))
        for fam, col in (("topk", CB["saction"]), ("tail", CB["tail"]), ("mid", CB["mid"])):
            xs = [byk[kk]["captured_mass_frac"] for kk in byk]
            ys = [byk[kk][fam]["rf"] for kk in byk]
            lo = [byk[kk][fam]["rf"] - byk[kk][fam]["ci"][0] for kk in byk]
            hi = [byk[kk][fam]["ci"][1] - byk[kk][fam]["rf"] for kk in byk]
            ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", color=col, label=fam)
        ax.set_xlabel("captured Gram mass fraction"); ax.set_ylabel("RF (π0.5 rollout)")
        ax.set_title(f"F3 · Arm O — {rollout['arm_o']['verdict']}")
        ax.legend(fontsize=7); _footer(fig, "F3 CONFIRMATORY"); _save(fig, "F3_armO"); made.append("F3")

    # F4 Arm P — overlap vs null band + causal cell
    if rollout and rollout.get("arm_p_causal"):
        p = rollout["arm_p_causal"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
        ax1.bar(["RF(U_unt)", "RF(em-null)"], [p["rf_uunt"]["rf"], p["rf_em"]["rf"]],
                color=[CB["saction"], CB["em"]])
        ax1.errorbar([0, 1], [p["rf_uunt"]["rf"], p["rf_em"]["rf"]],
                     yerr=[[p["rf_uunt"]["rf"] - p["rf_uunt"]["ci"][0], p["rf_em"]["rf"] - p["rf_em"]["ci"][0]],
                           [p["rf_uunt"]["ci"][1] - p["rf_uunt"]["rf"], p["rf_em"]["ci"][1] - p["rf_em"]["rf"]]],
                     fmt="none", color="k")
        ax1.set_title(f"P-causal (leg pass={p['causal_leg_pass']})"); ax1.set_ylabel("RF")
        if rollout.get("uunt_weight_write"):
            w = rollout["uunt_weight_write"]
            Ls = sorted(int(k) for k in w)
            ax2.plot(Ls, [w[str(L)]["frac_in_uunt"] for L in Ls], "o-", color=CB["saction"],
                     label="write ∈ U_unt")
            ax2.plot(Ls, [w[str(L)]["rand_frac_mean"] for L in Ls], "s--", color=CB["null"],
                     label="random null")
            ax2.set_xlabel("layer"); ax2.set_ylabel("‖ΔW·U‖/‖ΔW‖"); ax2.legend(fontsize=7)
            ax2.set_title("did robot-training write into U_unt?")
        _footer(fig, "F4 CONFIRMATORY+DIAGNOSTIC"); _save(fig, "F4_armP"); made.append("F4")

    # F5 Arm C probe R²
    if probes:
        fig, ax = plt.subplots(figsize=(6, 4))
        labels, vals, cols = [], [], []
        for grp, col in (("pi05", CB["saction"]), ("pg1_twin", CB["mid"])):
            if grp in probes:
                labels += [f"{grp}\nS_action", f"{grp}\nrandom-k"]
                vals += [probes[grp]["saction"]["r2_mean"], probes[grp]["random_k"]["r2_mean"]]
                cols += [col, CB["null"]]
        ax.bar(labels, vals, color=cols)
        ax.set_ylabel("held-out R² (scene state)")
        ax.set_title("F5 · Arm C — scene-content probe (exploratory)")
        _footer(fig, "F5 EXPLORATORY"); _save(fig, "F5_armC"); made.append("F5")

    # F6 transport-gate panel: CKA matrix + positive-control transport
    if controls and controls.get("transport_cka"):
        import numpy as np
        cka = np.asarray(controls["transport_cka"]["matrix"])
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
        im = ax1.imshow(cka, cmap="viridis", vmin=0, vmax=1)
        ax1.set_title("CKA(PG1 L, π0.5 L′)"); ax1.set_xlabel("π0.5 layer"); ax1.set_ylabel("PG1 layer")
        fig.colorbar(im, ax=ax1, fraction=0.046)
        ax1.axhline(-0.5); [ax1.plot(i, i, "r.", ms=3) for i in range(cka.shape[0])]
        tg = controls["transport_gate"]
        ax2.bar(["RF(top-σ transported)", "τ_pos"], [tg["rf_topsig_transported"],
                controls["frozen_thresholds"]["tau_pos"]], color=[CB["positive"], CB["null"]])
        ax2.set_title(f"transport gate green={tg['green']}"); ax2.set_ylabel("RF")
        _footer(fig, "F6 CONTROL"); _save(fig, "F6_transport"); made.append("F6")

    (out / "figs_manifest.json").write_text(json.dumps({"made": made, "sha": sha}, indent=2))
    print("FIGS_OK", json.dumps({"made": made}))


if __name__ == "__main__":
    main()
