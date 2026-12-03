"""Read-only bridge from `/Users/abaybektursun/projects/fitness` into CellGemma Mode A & Mode B manifests.

NEVER writes to `/Users/abaybektursun/projects/fitness`. Parses timestamps timezone-aware via
`datetime.fromisoformat`, uses word-boundary matching (preventing chemical substring collisions),
maps Mode A ligands to exact `kg_sentences.json` HGNC symbols, and provides verified Tahoe-100M
small-molecule SMILES alongside explicit OOD peptide abstentions.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import pathlib
import re
from typing import Any

from studies.cellgemma_workspace.schema import (
    SCHEMA_VERSION,
    CompoundDomainEntry,
    PersonalProfileManifest,
    read_jsonl_strict,
    utc_iso,
)

DEFAULT_FITNESS_REPO = pathlib.Path("/Users/abaybektursun/projects/fitness")

# Verified against BGI-Hangzhou-OmicsAI/Parse10M Donor1 tree & google/cellgemma-e4b kg_sentences.json
# Note: VEGFA exists in kg_sentences.json with 0 STRING edges ("VEGFA").
MODE_A_PARSE_LIGANDS: dict[str, str] = {
    "Leptin": "LEP",
    "IGF-1": "IGF1",
    "IL-6": "IL6",  # Shared zero-shot held-out anchor across Parse 10M & Dong PBMC
    "IL-15": "IL15",
    "Decorin": "DCN",
    "LIF": "LIF",
    "OSM": "OSM",
    "HGF": "HGF",
    "VEGF": "VEGFA",
    "TGF-beta1": "TGFB1",
    "TNF-alpha": "TNF",
    "IL-10": "IL10",
    "IL-4": "IL4",
    "IFN-lambda1": "IFNL1",
    "IFN-lambda2": "IFNL2",
    "IFN-lambda3": "IFNL3",
    "IFN-beta": "IFNB1",
    "IFN-gamma": "IFNG",
}

# Verified Tahoe-100M drugs (for exact Stage-0 Tahoe A549 assay-matched shortcut testing)
TAHOE_VERIFIED_DRUGS: tuple[dict[str, str], ...] = (
    # Official google/cellgemma Space engine.py presets
    {"canonical": "Panobinostat", "smiles": "Cc1c(CCNCc2ccc(/C=C/C(=O)NO)cc2)c2ccccc2[nH]1", "dataset": "tahoe"},
    {"canonical": "Dasatinib", "smiles": "Cc1nc(Nc2ncc(C(=O)Nc3c(C)cccc3Cl)s2)cc(N2CCN(CCO)CC2)n1", "dataset": "tahoe"},
    {"canonical": "Trametinib", "smiles": "CC(=O)Nc1cccc(-n2c(=O)n(C3CC3)c(=O)c3c(Nc4ccc(I)cc4F)n(C)c(=O)c(C)c32)c1", "dataset": "tahoe"},
    # Verified Tahoe-100M longevity / metabolic / vascular / immune small molecules
    {"canonical": "Rapamycin", "smiles": "CO[C@@H]1C[C@H](C[C@@H](C)[C@@H]2CC(=O)[C@H](C)/C=C(\\C)[C@@H](O)[C@@H](OC)C(=O)[C@H](C)C[C@H](C)/C=C/C=C/C=C(\\C)[C@@H](C)C[C@@H]3CC[C@@H](C)[C@@](O)(O3)C(=O)C(=O)N4CCCC[C@H]4C(=O)O2)CC[C@H]1O", "dataset": "tahoe"},
    {"canonical": "Everolimus", "smiles": "CO[C@@H]1C[C@H](C[C@@H](C)[C@@H]2CC(=O)[C@H](C)/C=C(\\C)[C@@H](O)[C@@H](OC)C(=O)[C@H](C)C[C@H](C)/C=C/C=C/C=C(\\C)[C@@H](C)C[C@@H]3CC[C@@H](C)[C@@](O)(O3)C(=O)C(=O)N4CCCC[C@H]4C(=O)O2)CC[C@H]1OCCO", "dataset": "tahoe"},
    {"canonical": "Berberine", "smiles": "COc1ccc2cc3[n+](cc2c1OC)CCc1cc2c(cc1-3)OCO2", "dataset": "tahoe"},
    {"canonical": "Canagliflozin", "smiles": "Cc1ccc(C2=CC=C(S2)c2ccc(F)cc2)cc1[C@@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O", "dataset": "tahoe"},
    {"canonical": "Dapagliflozin", "smiles": "CCOc1ccc(Cc2cc([C@@H]3O[C@H](CO)[C@@H](O)[C@H](O)[C@H]3O)ccc2Cl)cc1", "dataset": "tahoe"},
    {"canonical": "Pioglitazone", "smiles": "CCc1ccc(CCOc2ccc(CC3SC(=O)NC3=O)cc2)nc1", "dataset": "tahoe"},
    {"canonical": "Fenofibrate", "smiles": "CC(C)OC(=O)C(C)(C)Oc1ccc(C(=O)c2ccc(Cl)cc2)cc1", "dataset": "tahoe"},
    {"canonical": "Resveratrol", "smiles": "Oc1ccc(/C=C/c2cc(O)cc(O)c2)cc1", "dataset": "tahoe"},
    {"canonical": "Dexamethasone", "smiles": "C[C@@H]1C[C@H]2[C@@H]3CCC4=CC(=O)C=C[C@]4(C)[C@@]3(F)[C@@H](O)C[C@]2(C)[C@@]1(O)C(=O)CO", "dataset": "tahoe"},
    {"canonical": "Tadalafil", "smiles": "CN1CC(=O)N2[C@@H](c3ccc4c(c3)OCO4)c3[nH]c4ccccc4c3C[C@@H]2C1=O", "dataset": "tahoe"},
    {"canonical": "Sildenafil", "smiles": "CCCc1nn(C)c2c(=O)[nH]c(-c3cc(S(=O)(=O)N4CCN(C)CC4)ccc3OCC)nc12", "dataset": "tahoe"},
    {"canonical": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "dataset": "tahoe"},
    {"canonical": "Naproxen", "smiles": "COc1ccc2cc([C@H](C)C(=O)O)ccc2c1", "dataset": "tahoe"},
    {"canonical": "Celecoxib", "smiles": "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1", "dataset": "tahoe"},
    {"canonical": "Roxadustat", "smiles": "Cc1c(O)c2ccc(Oc3ccccc3)cc2nc1C(=O)NCC(=O)O", "dataset": "tahoe"},
)

# Verified in-domain small molecules across Tahoe-100M, SciPlex 3, and LINCS L1000
IN_DOMAIN_SMALL_MOLECULES: dict[str, dict[str, Any]] = {
    "rapamycin": {
        "canonical": "Rapamycin",
        "aliases": ("rapamycin", "sirolimus"),
        "datasets": ["tahoe", "l1000"],
        "smiles": TAHOE_VERIFIED_DRUGS[3]["smiles"],
        "rationale": "mTORC1 longevity benchmark; Tahoe-100M and L1000",
    },
    "metformin": {
        "canonical": "Metformin",
        "aliases": ("metformin",),
        "datasets": ["l1000"],
        "smiles": "CN(C)C(=N)NC(=N)N",
        "rationale": "AMPK/mitochondrial complex I metabolic benchmark (L1000)",
    },
    "berberine": {
        "canonical": "Berberine",
        "aliases": ("berberine",),
        "datasets": ["tahoe", "l1000"],
        "smiles": TAHOE_VERIFIED_DRUGS[5]["smiles"],
        "rationale": "AMPK/PCSK9 metabolic compound in Tahoe-100M and L1000",
    },
    "canagliflozin": {
        "canonical": "Canagliflozin",
        "aliases": ("canagliflozin",),
        "datasets": ["tahoe", "l1000"],
        "smiles": TAHOE_VERIFIED_DRUGS[6]["smiles"],
        "rationale": "SGLT2i lifespan benchmark in Tahoe-100M and L1000",
    },
    "resveratrol": {
        "canonical": "Resveratrol",
        "aliases": ("resveratrol",),
        "datasets": ["tahoe", "sciplex", "l1000"],
        "smiles": TAHOE_VERIFIED_DRUGS[10]["smiles"],
        "rationale": "Polyphenol/PAINS positive control across Tahoe, SciPlex 3, and L1000",
    },
    "quercetin": {
        "canonical": "Quercetin",
        "aliases": ("quercetin",),
        "datasets": ["sciplex", "l1000"],
        "smiles": "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
        "rationale": "Senolytic flavonoid / PAINS audit target in SciPlex 3 and L1000",
    },
    "fisetin": {
        "canonical": "Fisetin",
        "aliases": ("fisetin",),
        "datasets": ["l1000"],
        "smiles": "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)ccc12",
        "rationale": "Senolytic flavonoid benchmark in L1000",
    },
    "spermidine": {
        "canonical": "Spermidine",
        "aliases": ("spermidine",),
        "datasets": ["l1000"],
        "smiles": "NCCCCNCCCN",
        "rationale": "Autophagy polyamine in L1000",
    },
    "nicotinamide": {
        "canonical": "Nicotinamide",
        "aliases": ("nicotinamide", "nad+"),
        "datasets": ["l1000"],
        "smiles": "NC(=O)c1cccnc1",
        "rationale": "NAD+ precursor benchmark in L1000 (logged NAD+ mapped to Nicotinamide)",
    },
    "ibuprofen": {
        "canonical": "Ibuprofen",
        "aliases": ("ibuprofen",),
        "datasets": ["l1000"],
        "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "rationale": "Logged NSAID; COX/NF-kB benchmark in L1000",
    },
    "dexamethasone": {
        "canonical": "Dexamethasone",
        "aliases": ("dexamethasone",),
        "datasets": ["tahoe", "l1000"],
        "smiles": TAHOE_VERIFIED_DRUGS[11]["smiles"],
        "rationale": "Glucocorticoid positive control in Tahoe-100M and L1000",
    },
    "modafinil": {
        "canonical": "Modafinil",
        "aliases": ("modafinil", "modaxl", "moda xl"),
        "datasets": ["l1000"],
        "smiles": "NC(=O)CS(=O)C(c1ccccc1)c1ccccc1",
        "rationale": "Logged wakefulness agent (incl. ModaXL) in L1000",
    },
    "dexmethylphenidate": {
        "canonical": "Dexmethylphenidate",
        "aliases": ("dexmethylphenidate",),
        "datasets": ["l1000"],
        "smiles": "COC(=O)[C@H](c1ccccc1)[C@H]1CCCCN1",
        "rationale": "Logged catecholamine stimulant (methylphenidate class in L1000)",
    },
    "ketamine": {
        "canonical": "Ketamine",
        "aliases": ("ketamine",),
        "datasets": ["l1000"],
        "smiles": "CNC1(c2ccccc2Cl)CCCCC1=O",
        "rationale": "Logged NMDA antagonist (Norketamine/Ketamine in L1000)",
    },
    "nicotine": {
        "canonical": "Nicotine",
        "aliases": ("nicotine",),
        "datasets": ["l1000"],
        "smiles": "CN1CCC[C@H]1c1cccnc1",
        "rationale": "Logged cholinergic agonist in L1000",
    },
    "caffeine": {
        "canonical": "Caffeine",
        "aliases": ("caffeine",),
        "datasets": ["l1000"],
        "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "rationale": "Adenosine antagonist in L1000",
    },
    "melatonin": {
        "canonical": "Melatonin",
        "aliases": ("melatonin",),
        "datasets": ["l1000"],
        "smiles": "COc1ccc2[nH]cc(CCNC(C)=O)c2c1",
        "rationale": "Circadian hormone in L1000",
    },
    "lithium": {
        "canonical": "Lithium",
        "aliases": ("lithium",),
        "datasets": ["l1000"],
        "smiles": "[Li+]",
        "rationale": "GSK3B/autophagy benchmark in L1000",
    },
    "tadalafil": {
        "canonical": "Tadalafil",
        "aliases": ("tadalafil",),
        "datasets": ["tahoe", "l1000"],
        "smiles": TAHOE_VERIFIED_DRUGS[12]["smiles"],
        "rationale": "PDE5i in Tahoe-100M and L1000 (closest training neighbor to Mirodenafil)",
    },
    "oxytocin": {
        "canonical": "Oxytocin",
        "aliases": ("oxytocin",),
        "datasets": ["l1000"],
        "smiles": None,
        "rationale": "Logged cyclic nonapeptide present in L1000 (BRD-K25243230)",
    },
}

ZEROSHOT_SMILES_CANDIDATES: dict[str, dict[str, Any]] = {
    "mirodenafil": {
        "canonical": "Mirodenafil",
        "aliases": ("mirodenafil",),
        "smiles": "CCCc1nc(C)c2c(=O)[nH]c(-c3cc(S(=O)(=O)N4CCN(CCO)CC4)ccc3OCC)nc2n1",
        "rationale": "Logged PDE5i; zero-shot SMILES query benchmarked against in-domain Tadalafil/Sildenafil",
    },
    "bromantane": {
        "canonical": "Bromantane",
        "aliases": ("bromantane",),
        "smiles": "Brc1ccc(NC2C3CC4CC(C3)CC2C4)cc1",
        "rationale": "Logged adamantane actoprotector; zero-shot SMILES query requiring OOD gate check",
    },
    "urolithin a": {
        "canonical": "Urolithin A",
        "aliases": ("urolithin a",),
        "smiles": "O=c1oc2cc(O)ccc2c2ccc(O)cc12",
        "rationale": "Mitophagy benchmark; zero-shot SMILES query requiring OOD gate check",
    },
    "acd856": {
        "canonical": "ACD856",
        "aliases": ("acd856",),
        "smiles": "Cc1cc(C)c(NC(=O)c2ccc(C(F)(F)F)cc2)cc1",
        "rationale": "Logged Trk PAM; zero-shot SMILES query requiring strict OOD gate check",
    },
}

# Canonicalized OOD peptide / bioregulator / next-gen incretin aliases
OOD_PEPTIDE_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("BPC-157", ("bpc-157", "bpc157")),
    ("TB-500", ("tb-500", "tb500")),
    ("Ipamorelin / CJC-1295", ("ipamorelin", "cjc-1295", "cjc1295")),
    ("Epitalon", ("epitalon", "epithalon")),
    ("Pinealon", ("pinealon",)),
    ("Thymagen", ("thymagen", "thymogen")),
    ("Vesugen", ("vesugen",)),
    ("Selank", ("selank",)),
    ("NA-Semax", ("semax",)),
    ("DSIP", ("dsip",)),
    ("GHK-Cu", ("ghk-cu", "ghk")),
    ("Tirzepatide", ("tirzepatide",)),
    ("Retatrutide", ("retatrutide",)),
    ("Semaglutide", ("semaglutide",)),
    ("MOTS-c", ("mots-c",)),
    ("SS-31", ("ss-31",)),
)

KEY_LAB_MARKERS: tuple[str, ...] = (
    "Leptin",
    "IGF-1",
    "Total T",
    "Free T",
    "Bioavailable T",
    "Cortisol",
    "SHBG",
    "hsCRP",
    "Neut/Lymph ratio",
    "Ferritin",
    "Iron",
    "% sat",
    "HOMA-IR",
)


def _parse_iso_ts(ts: str | None) -> dt.datetime:
    """Parse timezone-aware ISO-8601 timestamps cleanly across mixed UTC offsets."""
    if not ts:
        return dt.datetime.min.replace(tzinfo=dt.timezone.utc)
    parsed = dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def _alias_matches(text_lower: str, alias: str) -> bool:
    """Word-boundary alias match avoiding chemical substring collisions (e.g. dihydroberberine)."""
    pat = r"(?<![a-z0-9])" + re.escape(alias.lower()) + r"(?![a-z0-9])"
    return re.search(pat, text_lower) is not None


def classify_compound_name(raw_name: str) -> tuple[str, str, list[str], str | None, str]:
    """Classify a logged compound string into its honest CellGemma training-domain bucket."""
    norm = raw_name.strip().lower()
    for canon, aliases in OOD_PEPTIDE_ALIASES:
        if any(_alias_matches(norm, al) for al in aliases):
            return (
                canon,
                "ood_peptide_abstain",
                [],
                None,
                "Short peptide/bioregulator/incretin outside Tahoe, SciPlex, and L1000 domains; OOD gate abstains.",
            )
    for info in IN_DOMAIN_SMALL_MOLECULES.values():
        if any(_alias_matches(norm, al) for al in info["aliases"]):
            # Guard against prodrugs/derivatives like "nicotinamide riboside"
            if info["canonical"] == "Nicotinamide" and "riboside" in norm:
                continue
            return (
                str(info["canonical"]),
                "small_molecule_in_domain",
                list(info["datasets"]),
                info["smiles"],
                str(info["rationale"]),
            )
    for info in ZEROSHOT_SMILES_CANDIDATES.values():
        if any(_alias_matches(norm, al) for al in info["aliases"]):
            return (
                str(info["canonical"]),
                "zeroshot_smiles_candidate",
                [],
                str(info["smiles"]),
                str(info["rationale"]),
            )
    return (
        raw_name.strip(),
        "unclassified_other",
        [],
        None,
        "Mixture, OTC combo, or herbal extract without single-SMILES training coverage; OOD gate abstains.",
    )


def build_personal_profile_manifest(
    fitness_repo: str | pathlib.Path = DEFAULT_FITNESS_REPO,
) -> PersonalProfileManifest:
    """Read-only loader building the Mode A & Mode B manifest from local fitness records."""
    repo = pathlib.Path(fitness_repo)
    variants_path = repo / "studies" / "cold_flu_resilience" / "data" / "immune_variants.json"
    labs_path = repo / "facts" / "labs.jsonl"
    doses_path = repo / "facts" / "doses.jsonl"

    immune_variants: list[dict[str, str]] = []
    if variants_path.exists():
        raw_v = json.loads(variants_path.read_text(encoding="utf-8"))
        for v in raw_v.get("variants", []):
            immune_variants.append(
                {
                    "rsid": str(v.get("rsid", "")),
                    "gene": str(v.get("gene", "")),
                    "axis": str(v.get("axis", "")),
                    "genotype": str(v.get("genotype", "")),
                    "read": str(v.get("read", "")),
                }
            )

    latest_labs: dict[str, dict[str, Any]] = {}
    if labs_path.exists():
        for row in read_jsonl_strict(labs_path):
            marker = str(row.get("marker", ""))
            if not marker:
                continue
            at = str(row.get("at", ""))
            prev = latest_labs.get(marker)
            if prev is None or _parse_iso_ts(at) >= _parse_iso_ts(str(prev.get("at", ""))):
                latest_labs[marker] = {
                    "value": row.get("value"),
                    "at": at,
                    "source": row.get("source"),
                }

    key_labs = {m: latest_labs[m] for m in KEY_LAB_MARKERS if m in latest_labs}

    dose_counts: dict[str, int] = {}
    dose_latest: dict[str, str] = {}
    if doses_path.exists():
        for row in read_jsonl_strict(doses_path):
            comp = str(row.get("compound", "")).strip()
            if not comp:
                continue
            dose_counts[comp] = dose_counts.get(comp, 0) + 1
            at = str(row.get("at", ""))
            if comp not in dose_latest or _parse_iso_ts(at) >= _parse_iso_ts(dose_latest[comp]):
                dose_latest[comp] = at

    in_domain: dict[str, CompoundDomainEntry] = {}
    zeroshot: dict[str, CompoundDomainEntry] = {}
    ood_peptides: dict[str, CompoundDomainEntry] = {}
    unclassified: dict[str, CompoundDomainEntry] = {}

    for info in IN_DOMAIN_SMALL_MOLECULES.values():
        canon = str(info["canonical"])
        in_domain[canon] = CompoundDomainEntry(
            name=canon,
            category="small_molecule_in_domain",
            datasets=list(info["datasets"]),
            smiles=info["smiles"],
            n_logged_doses=0,
            latest_at=None,
            rationale=str(info["rationale"]),
        )

    for raw_comp, count in sorted(dose_counts.items()):
        canon, cat, datasets, smiles, rationale = classify_compound_name(raw_comp)
        latest = dose_latest.get(raw_comp)
        target_map = {
            "small_molecule_in_domain": in_domain,
            "zeroshot_smiles_candidate": zeroshot,
            "ood_peptide_abstain": ood_peptides,
            "unclassified_other": unclassified,
        }[cat]
        prev = target_map.get(canon)
        if prev is None:
            target_map[canon] = CompoundDomainEntry(
                name=canon,
                category=cat,
                datasets=datasets,
                smiles=smiles,
                n_logged_doses=count,
                latest_at=latest,
                rationale=rationale,
            )
        else:
            cands = [t for t in (prev.latest_at, latest) if t]
            best_latest = max(cands, key=_parse_iso_ts) if cands else None
            target_map[canon] = dataclasses.replace(
                prev,
                n_logged_doses=prev.n_logged_doses + count,
                latest_at=best_latest,
            )

    return PersonalProfileManifest(
        schema_version=SCHEMA_VERSION,
        generated_utc=utc_iso(),
        fitness_repo_path=str(repo),
        immune_variants=immune_variants,
        latest_key_labs=key_labs,
        mode_a_parse_ligands=dict(MODE_A_PARSE_LIGANDS),
        mode_b_in_domain_compounds=sorted(in_domain.values(), key=lambda x: (-x.n_logged_doses, x.name)),
        mode_b_zeroshot_smiles=sorted(zeroshot.values(), key=lambda x: (-x.n_logged_doses, x.name)),
        mode_b_ood_abstentions=sorted(ood_peptides.values(), key=lambda x: (-x.n_logged_doses, x.name)),
        unclassified_logged_compounds=sorted(unclassified.values(), key=lambda x: (-x.n_logged_doses, x.name)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect read-only personal biohacking manifest for CW1.")
    parser.add_argument("--fitness-repo", type=pathlib.Path, default=DEFAULT_FITNESS_REPO)
    parser.add_argument("--summary", action="store_true", help="Print compact human summary")
    parser.add_argument("--json-out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    manifest = build_personal_profile_manifest(args.fitness_repo)
    if args.json_out is not None:
        from studies.cellgemma_workspace.schema import atomic_write_json

        atomic_write_json(args.json_out, manifest)

    if args.summary or args.json_out is None:
        print(f"CW1 Personal Profile Manifest ({manifest.generated_utc})")
        print(f"  Immune variants loaded:          {len(manifest.immune_variants)}")
        print(f"  Key latest blood labs loaded:    {len(manifest.latest_key_labs)}")
        for k in ("Leptin", "IGF-1", "Total T", "Free T", "hsCRP"):
            if k in manifest.latest_key_labs:
                v = manifest.latest_key_labs[k]
                print(f"    - {k}: {v['value']} (at {v['at']})")
        print(f"  Mode A Parse-10M ligands:        {len(manifest.mode_a_parse_ligands)}")
        print(f"  Mode B in-domain small mols:     {len(manifest.mode_b_in_domain_compounds)} "
              f"(logged: {sum(1 for c in manifest.mode_b_in_domain_compounds if c.n_logged_doses > 0)})")
        for c in manifest.mode_b_in_domain_compounds:
            if c.n_logged_doses > 0:
                print(f"    - [IN-DOMAIN] {c.name} ({c.n_logged_doses} doses, {c.datasets})")
        print(f"  Mode B zero-shot SMILES cands:   {len(manifest.mode_b_zeroshot_smiles)}")
        print(f"  Mode B explicit OOD peptides:    {len(manifest.mode_b_ood_abstentions)} canonicalized")
        for c in manifest.mode_b_ood_abstentions[:8]:
            print(f"    - [ABSTAIN] {c.name} ({c.n_logged_doses} logged doses)")
        print(f"  Unclassified mixtures/OTC:       {len(manifest.unclassified_logged_compounds)}")


if __name__ == "__main__":
    main()
