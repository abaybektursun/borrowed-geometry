"""The frozen price rule of SPEC4 §9 on raw vast offers. Pure Python; no vast call.

    vastai search offers "<query>" --raw > offers_raw.json        (the coordinator, before the rent)
    python3 studies/reuse/scripts/offers_birth.py --offers offers_raw.json --manifest infra/vast/manifests/reuse_birth.json --out studies/reuse/results/birth/<n>

Requirements (§9), applied to every raw offer: verification "verified", rentable, reliability2 > 0.98, inet_down >= 800 Mb/s, inet_down_cost and
inet_up_cost <= 0.0001 $/GB, storage_cost <= 0.30 $/GB-month, gpu_ram >= 32 GB, cpu_ram >= 32 GB, disk_space >= the manifest's disk, one GPU,
compute_cap >= 800, cuda_max_good >= 13.0, no "CMP" in gpu_name, the machine not in controller.wedged_machines() and the offer not in
infra/vast/HOSTS.json known_bad. Units of the raw JSON: gpu_ram and cpu_ram are in MB. gpu_ram is compared with 32,000 MB, vast's own GB in the query
(an RTX 5090 reports 32,607 MB and §9's table counts it as 32 GB); cpu_ram with 32 x 1,024 MB, as the coordinator set on 2026-11-02 (stricter than the
query's cpu_ram>=32 for hosts between 32,000 and 32,767 MB).
Price, for each offer:
    estimated minutes = 10 x (14.9 x 8,000 Mb / min(inet_down, 1,500 Mb/s)) / 60 + 28 x max(0.5, 93.6 / dlperf) + 10
    estimated cost    = (dph_total + storage_cost x disk / 730) x minutes / 60
The passing offer with the smallest estimated cost is chosen; within $0.10 of it, the higher reliability2, then the shorter estimated time. No offer
under $2.00: none is chosen and §9's fallback applies (exit 1). Writes <out>/offers.json with every offer, both columns, its exclusion reasons and the
chosen id, and prints the table.
"""
import argparse
import hashlib
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from infra.vast.controller import wedged_machines  # noqa: E402

GB_DOWNLOAD, N_LOADS, HUB_CAP = 14.9, 10, 1500
COMPUTE_MIN, L40S_DLPERF, MAX_SPEEDUP_FRAC, OVERHEAD_MIN = 28, 93.6, 0.5, 10
TIE = 0.10
COST_CAP = 2.00
GPU_RAM_MB, CPU_RAM_MB = 32_000, 32 * 1024


def minutes(o: dict) -> float:
    return N_LOADS * (GB_DOWNLOAD * 8000 / min(float(o["inet_down"]), HUB_CAP)) / 60 + COMPUTE_MIN * max(MAX_SPEEDUP_FRAC, L40S_DLPERF / float(o["dlperf"])) + OVERHEAD_MIN


def cost(o: dict, disk: float) -> float:
    return (float(o["dph_total"]) + float(o["storage_cost"]) * disk / 730) * minutes(o) / 60


def why_excluded(o: dict, disk: float, bad_machines: set, bad_offers: set) -> list:
    checks = [("not verified", o.get("verification") != "verified"), ("not rentable", o.get("rentable") is not True),
              ("reliability2 <= 0.98", not float(o["reliability2"]) > 0.98), ("inet_down < 800", float(o["inet_down"]) < 800),
              ("download billed", float(o["inet_down_cost"]) > 0.0001), ("upload billed", float(o["inet_up_cost"]) > 0.0001),
              ("storage_cost > 0.30", float(o["storage_cost"]) > 0.30), ("gpu_ram < 32 GB", float(o["gpu_ram"]) < GPU_RAM_MB),
              ("cpu_ram < 32 GB", float(o["cpu_ram"]) < CPU_RAM_MB), (f"disk_space < {disk:g}", float(o["disk_space"]) < disk),
              ("not one GPU", int(o["num_gpus"]) != 1), ("compute_cap < 800", int(o["compute_cap"]) < 800),
              ("cuda_max_good < 13.0", float(o["cuda_max_good"]) < 13.0), ("CMP card", "CMP" in str(o["gpu_name"])),
              ("machine wedged before (controller ledger)", o.get("machine_id") in bad_machines), ("offer in HOSTS.json known_bad", o["id"] in bad_offers)]
    return [w for w, bad in checks if bad]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offers", required=True, help="raw offers: the JSON list `vastai search offers ... --raw` prints")
    ap.add_argument("--manifest", default=str(REPO / "infra/vast/manifests/reuse_birth.json"))
    ap.add_argument("--out", required=True, help="directory for offers.json")
    a = ap.parse_args()
    raw = pathlib.Path(a.offers).read_bytes()
    offers = json.loads(raw)
    assert isinstance(offers, list) and offers, "the offers file is not a non-empty JSON list"
    man = json.loads(pathlib.Path(a.manifest).read_text())
    disk = float(man["disk"])
    bad_machines = wedged_machines()
    hosts = json.loads((REPO / "infra/vast/HOSTS.json").read_text())
    bad_offers = {e["offer_seen"] for e in hosts["known_bad"]["entries"] if isinstance(e.get("offer_seen"), int)}
    rows = []
    for o in offers:
        w = why_excluded(o, disk, bad_machines, bad_offers)
        rows.append({"id": o["id"], "machine_id": o.get("machine_id"), "gpu_name": o["gpu_name"], "gpu_ram_mb": o["gpu_ram"], "cpu_ram_mb": o["cpu_ram"],
                     "dph_total": float(o["dph_total"]), "storage_cost": float(o["storage_cost"]), "inet_down": float(o["inet_down"]), "reliability2": float(o["reliability2"]),
                     "dlperf": float(o["dlperf"]), "geolocation": o.get("geolocation"), "est_minutes": minutes(o), "est_cost": cost(o, disk), "pass": not w, "excluded_by": w})
    rows.sort(key=lambda r: (r["est_cost"], r["id"]))
    ok = [r for r in rows if r["pass"]]
    chosen, why = None, "no offer passes the requirements"
    if ok:
        best = ok[0]["est_cost"]
        tied = [r for r in ok if r["est_cost"] <= best + TIE]
        pick = min(tied, key=lambda r: (-r["reliability2"], r["est_minutes"], r["id"]))
        if pick["est_cost"] <= COST_CAP:
            chosen = pick["id"]
            why = (f"smallest estimated cost ${best:.3f}; {len(tied)} offers within ${TIE:.2f}, chosen by higher reliability2 then shorter time" if len(tied) > 1
                   else f"smallest estimated cost ${best:.3f}, no other offer within ${TIE:.2f}")
        else:
            why = f"the cheapest passing offer costs ${pick['est_cost']:.3f}, over ${COST_CAP:.2f}: §9's fallback applies"
    res = {"rule": "SPEC4 §9 price rule; see studies/reuse/scripts/offers_birth.py", "offers_file": str(pathlib.Path(a.offers).resolve()),
           "offers_sha256": hashlib.sha256(raw).hexdigest(), "manifest": str(pathlib.Path(a.manifest).resolve()), "disk_gb": disk,
           "n_offers": len(rows), "n_pass": len(ok), "chosen": chosen, "why": why, "excluded_machines": sorted(m for m in bad_machines if m is not None),
           "excluded_offers": sorted(bad_offers), "offers": rows}
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "offers.json").write_text(json.dumps(res, indent=1))
    print(f"{'offer':>10} {'gpu':<20} {'GB':>4} {'$/h':>6} {'down':>7} {'rel2':>6} {'dlperf':>6} {'min':>5} {'$':>6}  pass / excluded by")
    for r in rows:
        print(f"{r['id']:>10} {r['gpu_name']:<20} {r['gpu_ram_mb'] / 1000:>4.0f} {r['dph_total']:>6.3f} {r['inet_down']:>7.0f} {r['reliability2']:>6.4f} {r['dlperf']:>6.1f} "
              f"{r['est_minutes']:>5.1f} {r['est_cost']:>6.3f}  {'CHOSEN' if r['id'] == chosen else 'pass' if r['pass'] else ', '.join(r['excluded_by'])}")
    print(f"{len(ok)} of {len(rows)} offers pass; {why}")
    if chosen is None:
        print("NO_OFFER_CHOSEN")
        sys.exit(1)
    print("OFFER_CHOSEN", chosen, str(out / "offers.json"))


if __name__ == "__main__":
    main()
