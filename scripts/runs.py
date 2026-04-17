"""Load and query the experiment catalog.

Usage:
    from scripts.runs import load_catalog, load_metrics, query

    catalog = load_catalog()
    ca_runs = query(catalog, task="ca_rule90")
    m = load_metrics("CA_A5_r90/42")
"""
import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent / "results"


def load_catalog(root: Path = _ROOT) -> list[dict]:
    """Load catalog.jsonl as a list of dicts."""
    cat_path = root / "catalog.jsonl"
    entries = []
    with open(cat_path) as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def query(catalog: list[dict], **filters) -> list[dict]:
    """Filter catalog entries by field values.

    Scalar value: exact match.
    List value: match any (OR).

    Examples:
        query(catalog, task="copy", ablation="A5")
        query(catalog, task="ca_rule90", ablation=["CA_A0_r90", "CA_A5_r90"])
        query(catalog, backbone="gemma", seed=42)
    """
    out = []
    for entry in catalog:
        match = True
        for k, v in filters.items():
            val = entry.get(k)
            if isinstance(v, list):
                if val not in v:
                    match = False
                    break
            else:
                if val != v:
                    match = False
                    break
        if match:
            out.append(entry)
    return out


def load_metrics(run_dir: str, root: Path = _ROOT) -> dict:
    """Load full metrics.json for a run."""
    p = root / run_dir / "metrics.json"
    return json.loads(p.read_text())
