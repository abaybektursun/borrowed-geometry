"""The component map of the LoRA patch m1m_lora_lr1e-4_1 commit 1 (P0), as tables, from components_1's components.json (JOURNAL.md
2026-11-10).

    python components_1.py <components.json> > components_1.txt

components.json is a local copy of s3://pg-lineage-769063704696/results/bytegraft/explore/components_1/out/components.json. Readout:
the folded gold log-odds at S's first wrong byte, under S's parse, on the dev items S gets wrong and F gets right (`states.<name>.mean`).
The loss of a state is P0's mean minus the state's mean; its share is that loss over P0's gain over S. Accuracy points are C on the
480-item dev subset (`curve`, `refit`, `subset`). Nothing is recomputed from the model; every number is a key of the file.
"""
import json
import sys


def main() -> None:
    d = json.load(open(sys.argv[1]))
    st, terms = d["states"], d["terms"]
    s, p0 = st["S"]["mean"], st["P0"]["mean"]
    gain = p0 - s

    def loss(name: str) -> float:
        return p0 - st[name]["mean"]

    r, c = d["reproduce"], d["checks"]
    print("== checks (review G1)")
    print(f"reproduce: {r['items_equal']} of {r['items']} subset items equal the commit's dev rows; C here {r['C_here']:.2f}, "
          f"commit rows {r['C_commit_rows']:.2f}")
    print(f"identity_max_abs {c['identity_max_abs']}; S_own_mean {c['S_own_mean']:.3f}; F_under_S_parse_mean "
          f"{c['F_under_S_parse_mean']:.3f}")
    rank_ids, sub_ids = {x["id"] for x in d["items"]}, set(d["subset"]["ids"])
    print(f"items: {len(rank_ids)} ranking items (S wrong, F right); subset {len(sub_ids)}; in both {len(rank_ids & sub_ids)}")

    print("\n== readout (states.S, states.P0)")
    print(f"S {s:.3f}  P0 {p0:.3f}  gain {gain:.3f}  top byte is gold: S {st['S']['top_is_gold']:.3f}, P0 {st['P0']['top_is_gold']:.3f}")

    print("\n== groups removed: loss, share of the gain, top byte is gold (states.drop_group:*)")
    for g in ("mlp", "attention", "kind:gate", "kind:up", "kind:down", "kind:q", "kind:k", "kind:v", "kind:o"):
        k = f"drop_group:{g}"
        print(f"{g:10s} {len(st[k]['removed']):3d} terms  loss {loss(k):.3f}  share {100 * loss(k) / gain:5.1f}%  "
              f"top gold {st[k]['top_is_gold']:.3f}")

    print("\n== by layer, loss when the layer's attention terms (4) or MLP terms (3) are removed")
    print("layer     " + " ".join(f"{L:5d}" for L in range(16)))
    for part in ("attention", "mlp"):
        print(f"{part:9s} " + " ".join(f"{loss(f'drop_group:{part}[{L}]'):5.2f}" for L in range(16)))

    ranks = d["ranks"]
    drops = [x["drop"] for x in ranks]
    print("\n== single terms (ranks: drop = P0's mean minus the mean with that one term removed)")
    for x in ranks[:10]:
        print(f"rank {x['rank']:3d}  layer {x['layer']:2d} {x['kind']:5s} drop {x['drop']:.3f}")
    print("smallest:", ", ".join(f"layer {x['layer']} {x['kind']} {x['drop']:.3f}" for x in ranks[-5:]))
    print(f"{len(drops)} single drops sum to {sum(drops):.3f} against the gain {gain:.3f}; {sum(v < 0 for v in drops)} negative")

    sub = d["subset"]
    print(f"\n== accuracy against terms kept, {len(sub['ids'])} dev items ({sub['per_task']} per task, seed {sub['seed']}): "
          f"S {sub['S']['C']:.2f}, F {sub['F']['C']:.2f}")
    for p in d["curve"] + d["refit"]:
        n_att = sum(terms[o]["kind"] in ("q", "k", "v", "o") for o in p["ops"])
        fit = f"refit {p['fit']['max_tokens']:,} tokens, alpha {p['fit']['alpha']}, rate {p['fit']['lr']}, seed {p['fit']['seed']}" \
            if p["refit"] else "no refit"
        print(f"{p['label']:15s} k {p['k']:3d} ({n_att:2d} attention, {p['k'] - n_att:2d} MLP)  N {p['N']:7,d}  C {p['C']:.2f}  {fit}")
    print("committed:", d["committed"])

    print("\n== guards (guard_proxy)")
    for name, gd in d["guards"].items():
        print(f"{name:12s} C {gd['C']:.2f} on {gd['n']} items  {gd['tasks']}")
    print("\nseconds:", {k: round(v) for k, v in d["seconds"].items()})


if __name__ == "__main__":
    main()
