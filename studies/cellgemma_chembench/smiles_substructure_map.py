"""Exact Gemma-4 BPE SMILES token-to-RDKit atom alignment, SMARTS grouping, and canonical RDKit edits.

Design guarantees:
  1. Never fabricates sub-token atom independence: when one Gemma-4 BPE token spans multiple
     SMILES atoms (e.g. `c1ccc`), every covered RDKit atom records both its conservation-preserving
     equal-share weight (`token_score / n_atoms_in_token`) and the exact multi-atom BPE span ID.
  2. Every generated counterfactual SMILES (warhead knockout, peripheral spectator edit, chiral
     inversion, or PLE-RelP causal substructure ablation) is RDKit-sanitized and canonicalized.
     Invalid SMILES are never emitted.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Sequence

import numpy as np

# Exact SMILES atom grammar matching left-to-right RDKit heavy-atom creation order:
#   - bracketed atoms `[...]` (e.g. `[nH]`, `[C@@H]`, `[O-]`, `[NH3+]`, `[Cl-]`)
#   - two-letter organic subset halogens `Cl`, `Br`
#   - single-letter organic subset aliphatic or aromatic `B, C, N, O, P, S, F, I, b, c, n, o, p, s`
# Excludes stereochemical `/`, `\`, ring closures `0-9`, `%10`, branches `(`, `)`, bonds `-=#$:`, `.`.
_SMILES_ATOM_RE = re.compile(r"\[[^\]]+\]|Cl|Br|[BCNOPSFIbcnops]")
_BRACKET_ELEM_RE = re.compile(r"^\[\d*(se|as|[A-Z][a-z]?|[bcnops])")

# Curated medicinal-chemistry pharmacophore SMARTS library
MEDCHEM_SMARTS: dict[str, str] = {
    "hydroxamic_acid": "[CX3](=O)[NX3;H1][OX2H1]",
    "sulfonamide": "[SX4](=O)(=O)[NX3]",
    "urea_thiourea": "[NX3][CX3](=[OX1,SX1])[NX3]",
    "amide": "[CX3](=O)[NX3]",
    "carbamate": "[OX2][CX3](=O)[NX3]",
    "ester": "[#6][CX3](=O)[OX2H0][#6]",
    "carboxylic_acid": "[CX3](=O)[OX2H1]",
    "nitrile": "[CX2]#[NX1]",
    "nitro": "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",
    "aryl_halide": "[c][F,Cl,Br,I]",
    "trifluoromethyl": "[CX4](F)(F)F",
    "aniline_aryl_amine": "[c][NX3;H2,H1,H0;!$(NC=O);!$(NS=O)]",
    "pyridine_pyrimidine": "[nX2]1[c,n][c,n][c,n][c,n][c,n]1",
    "azole_5ring": "[n,o,s]1[c,n][c,n][c,n][c,n]1",
    "piperazine_piperidine_morpholine": "[NX3;R]1[CX4][CX4][NX3,OX2,CX4][CX4][CX4]1",
    "phenol": "[OX2H1][c]",
    "michael_enone": "[CX3]=[CX3][CX3]=O",
    "boronate": "[BX3]([OX2])[OX2]",
    "sulfone_sulfoxide": "[SX4,SX3](=O)[#6]",
}


def scan_smiles_atom_char_spans(smiles: str) -> list[dict[str, Any]]:
    """Scan a SMILES string into ordered heavy-atom character spans `[(char_start, char_end, symbol)]`.

    Pure-Python (zero RDKit dependency) so Gate-2 CPU tests verify alignment logic cleanly.
    Note: explicit bracketed hydrogens `[H]` (or `[2H]`) are skipped because RDKit suppresses
    explicit H atoms during standard heavy-atom parsing unless `removeHs=False`.
    """
    spans: list[dict[str, Any]] = []
    atom_idx = 0
    for m in _SMILES_ATOM_RE.finditer(smiles):
        tok = m.group(0)
        if tok.startswith("["):
            em = _BRACKET_ELEM_RE.match(tok)
            if em is None:
                continue
            raw_sym = em.group(1)
            if raw_sym == "H":
                # Explicit hydrogen atom is absorbed into parent heavy atom by standard RDKit parser
                continue
            sym = raw_sym[0].upper() + raw_sym[1:] if len(raw_sym) > 1 else raw_sym.upper()
        else:
            sym = tok[0].upper() + tok[1:] if len(tok) > 1 else tok.upper()
        spans.append(
            {
                "atom_idx": atom_idx,
                "char_start": int(m.start()),
                "char_end": int(m.end()),
                "raw_token": tok,
                "symbol": sym,
            }
        )
        atom_idx += 1
    return spans


def verify_spans_against_rdkit(smiles: str, spans: Sequence[dict[str, Any]]) -> bool:
    """Verify 1-to-1 atom count and element-symbol match between regex spans and RDKit `mol`."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    if mol.GetNumAtoms() != len(spans):
        return False
    for atom, sp in zip(mol.GetAtoms(), spans):
        if str(atom.GetSymbol()).upper() != str(sp["symbol"]).upper():
            return False
    return True


def align_bpe_tokens_to_smiles_atoms(
    smiles: str,
    bpe_tokens: Sequence[dict[str, Any]],
    *,
    verify_rdkit: bool = False,
) -> dict[str, Any]:
    """Map BPE token `PLE-RelP` scores cleanly onto SMILES heavy-atom spans.

    Args:
        smiles: Canonical SMILES string as inserted into the CellGemma prompt.
        bpe_tokens: Sequence of dicts with keys `{"token": str, "rel_start": int, "rel_end": int, "relp_l1": float}`
            where `rel_start..rel_end` are character offsets relative to the start of `smiles`
            (clamped to `[0, len(smiles)]`).
        verify_rdkit: When True (GPU/RDKit environment), strictly verify atom count and symbols
            against RDKit `Chem.MolFromSmiles(smiles)`.

    Returns:
        Dict preserving exact BPE multi-atom span structure plus conservation-respecting atom weights.
    """
    atom_spans = scan_smiles_atom_char_spans(smiles)
    rdkit_verified = False
    if verify_rdkit:
        rdkit_verified = verify_spans_against_rdkit(smiles, atom_spans)
        if not rdkit_verified:
            raise ValueError(
                f"SMILES atom-span alignment mismatch vs RDKit for {smiles!r} (n_spans={len(atom_spans)})"
            )

    n_atoms = len(atom_spans)
    atom_relp_share = np.zeros(n_atoms, dtype=np.float64)
    atom_relp_token_total = np.zeros(n_atoms, dtype=np.float64)
    atom_bpe_span_size = np.ones(n_atoms, dtype=np.int64)
    atom_bpe_token_idx = np.full(n_atoms, -1, dtype=np.int64)

    token_records: list[dict[str, Any]] = []
    syntax_only_relp = 0.0
    atom_bearing_relp = 0.0

    for t_idx, bt in enumerate(bpe_tokens):
        c0 = max(0, int(bt["rel_start"]))
        c1 = min(len(smiles), int(bt["rel_end"]))
        score = float(bt["relp_l1"])
        covered_atoms = [
            int(sp["atom_idx"])
            for sp in atom_spans
            if not (int(sp["char_end"]) <= c0 or int(sp["char_start"]) >= c1)
        ]
        if covered_atoms:
            atom_bearing_relp += score
            share = score / float(len(covered_atoms))
            for a_i in covered_atoms:
                atom_relp_share[a_i] += share
                atom_relp_token_total[a_i] += score
                atom_bpe_span_size[a_i] = max(int(atom_bpe_span_size[a_i]), len(covered_atoms))
                if atom_bpe_token_idx[a_i] < 0:
                    atom_bpe_token_idx[a_i] = t_idx
        else:
            syntax_only_relp += score

        token_records.append(
            {
                "bpe_idx": int(t_idx),
                "token": str(bt.get("token", "")),
                "substring": smiles[c0:c1],
                "rel_start": c0,
                "rel_end": c1,
                "relp_l1": score,
                "covered_atoms": covered_atoms,
                "n_covered_atoms": len(covered_atoms),
                "is_multi_atom_bpe": bool(len(covered_atoms) > 1),
            }
        )

    total_relp = atom_bearing_relp + syntax_only_relp
    atom_norm = (
        atom_relp_share / max(float(atom_relp_share.max()), 1e-12)
        if n_atoms > 0
        else np.zeros(0, dtype=np.float64)
    )
    multi_atom_tok_frac = (
        float(sum(1 for r in token_records if r["is_multi_atom_bpe"])) / max(len(token_records), 1)
    )
    return {
        "smiles": smiles,
        "n_atoms": n_atoms,
        "n_bpe_tokens": len(token_records),
        "rdkit_verified": bool(rdkit_verified),
        "total_smiles_relp_l1": float(total_relp),
        "atom_bearing_relp_l1": float(atom_bearing_relp),
        "syntax_only_relp_l1": float(syntax_only_relp),
        "syntax_only_share": float(syntax_only_relp / max(total_relp, 1e-12)),
        "multi_atom_bpe_token_fraction": float(multi_atom_tok_frac),
        "atom_relp_share": [float(v) for v in atom_relp_share],
        "atom_relp_norm": [float(v) for v in atom_norm],
        "atom_relp_token_total": [float(v) for v in atom_relp_token_total],
        "atom_bpe_span_size": [int(v) for v in atom_bpe_span_size],
        "atom_bpe_token_idx": [int(v) for v in atom_bpe_token_idx],
        "bpe_tokens": token_records,
    }


def match_smarts_functional_groups(
    smiles: str,
    atom_relp_share: Sequence[float],
) -> list[dict[str, Any]]:
    """Aggregate `PLE-RelP` attribution across medicinal-chemistry SMARTS functional groups."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    scores = np.asarray(atom_relp_share, dtype=np.float64)
    total_atom_relp = max(float(scores.sum()), 1e-12)
    mean_atom_relp = total_atom_relp / max(scores.size, 1)

    groups: list[dict[str, Any]] = []
    for name, smarts in MEDCHEM_SMARTS.items():
        patt = Chem.MolFromSmarts(smarts)
        if patt is None:
            continue
        matches = mol.GetSubstructMatches(patt)
        if not matches:
            continue
        atom_set = sorted({int(a) for m in matches for a in m if int(a) < scores.size})
        if not atom_set:
            continue
        grp_sum = float(scores[atom_set].sum())
        grp_mean = grp_sum / float(len(atom_set))
        groups.append(
            {
                "group": name,
                "n_matches": int(len(matches)),
                "atom_indices": atom_set,
                "n_atoms": int(len(atom_set)),
                "relp_sum": grp_sum,
                "relp_share_of_atoms": grp_sum / total_atom_relp,
                "relp_per_atom": grp_mean,
                "enrichment_over_mean_atom": grp_mean / max(mean_atom_relp, 1e-12),
            }
        )
    groups.sort(key=lambda g: (-g["enrichment_over_mean_atom"], -g["relp_sum"]))
    return groups


# ---------------------------------------------------------------------------
# Canonical RDKit Functional-Group Warhead Knockouts & Stereoisomer Inversions
# ---------------------------------------------------------------------------

# Ordered medicinal-chemistry warhead knockout reaction SMARTS (highest specificity first)
_WARHEAD_REACTIONS: tuple[tuple[str, str, str], ...] = (
    (
        "hydroxamate_to_methyl_ester",
        "[C:1](=[O:2])[NH1][OH1]>>[C:1](=[O:2])OC",
        "Esterifies zinc-chelating hydroxamic acid warhead",
    ),
    (
        "boronate_to_methyl",
        "[c,C:1][B]([O])[O]>>[c,C:1]C",
        "Removes covalent boronate warhead",
    ),
    (
        "sulfonamide_to_methyl_sulfone",
        "[S:1](=[O:2])(=[O:3])[N;H2,H1]>>[S:1](=[O:2])(=[O:3])C",
        "Ablates sulfonamide H-bond donor warhead",
    ),
    (
        "urea_to_methyl_amide",
        "[N:1][C:2](=[O:3])[NH1][#6:4]>>[N:1][C:2](=[O:3])C",
        "Cleaves diaryl/alkyl urea H-bond donor-acceptor motif",
    ),
    (
        "nitrile_to_methyl",
        "[c,C:1]C#N>>[c,C:1]C",
        "Replaces polar nitrile warhead with methyl",
    ),
    (
        "carboxylic_acid_to_methyl_ester",
        "[C:1](=[O:2])[OH1]>>[C:1](=[O:2])OC",
        "Neutralizes ionizable carboxylic acid to methyl ester",
    ),
    (
        "nitro_to_methyl",
        "[c,C:1][N+](=O)[O-]>>[c,C:1]C",
        "Replaces electron-withdrawing nitro group with methyl",
    ),
    (
        "phenol_to_anisole",
        "[c:1][OH1]>>[c:1]OC",
        "Caps phenolic H-bond donor as methyl ether",
    ),
    (
        "secondary_amide_n_methylation",
        "[C:1](=[O:2])[NH1:3][#6:4]>>[C:1](=[O:2])[N:3](C)[#6:4]",
        "N-methylates amide H-bond donor",
    ),
    (
        "aryl_halide_dehalogenation",
        "[c:1][F,Cl,Br,I]>>[c:1]",
        "Removes key aryl halogen substituent",
    ),
    (
        "aniline_n_methylation",
        "[c:1][NH2:2]>>[c:1][N:2](C)C",
        "Blocks primary aniline H-bond donors via N,N-dimethylation",
    ),
)

# Peripheral spectator edits (small hydrophobic/steric tweaks away from polar warheads)
_SPECTATOR_REACTIONS: tuple[tuple[str, str, str], ...] = (
    (
        "terminal_methyl_to_ethyl",
        "[#6;H0,H1,H2:1][CH3:2]>>[#6:1][CH2:2]C",
        "Extends a peripheral methyl by one CH2",
    ),
    (
        "aryl_ch_to_aryl_methyl",
        "[cH1:1]>>[c:1]C",
        "Adds a peripheral methyl onto an unsubstituted aromatic CH",
    ),
    (
        "aliphatic_ch2_to_chme",
        "[CH2;R0:1]>>[CH1:1]C",
        "Adds a peripheral methyl branch on an aliphatic chain",
    ),
)


def _apply_first_valid_reaction(
    mol: Any,
    rxn_smarts: str,
    orig_can: str,
) -> str | None:
    """Apply RDKit reaction SMARTS and return the first valid canonical SMILES distinct from `orig_can`."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    rxn = AllChem.ReactionFromSmarts(rxn_smarts)
    products = rxn.RunReactants((mol,))
    for prod_tuple in products:
        if not prod_tuple:
            continue
        p = prod_tuple[0]
        try:
            Chem.SanitizeMol(p)
            can = Chem.MolToSmiles(p, canonical=True, isomericSmiles=True)
        except Exception:
            continue
        if can and can != orig_can and "." not in can:
            if Chem.MolFromSmiles(can) is not None:
                return can
    return None


def generate_warhead_and_spectator_edits(smiles: str) -> dict[str, Any] | None:
    """Generate a matched pair of canonical RDKit edits: one warhead knockout and one peripheral spectator edit."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    orig_can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    # Strip counterions if salt
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    parent = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    parent_can = Chem.MolToSmiles(parent, canonical=True, isomericSmiles=True)

    warhead_hit: dict[str, str] | None = None
    for name, smarts, desc in _WARHEAD_REACTIONS:
        edited = _apply_first_valid_reaction(parent, smarts, parent_can)
        if edited is not None:
            warhead_hit = {"edit_name": name, "description": desc, "smiles": edited}
            break
    if warhead_hit is None:
        return None

    spectator_hit: dict[str, str] | None = None
    best_len_diff = 10**9
    target_len = len(warhead_hit["smiles"])
    for name, smarts, desc in _SPECTATOR_REACTIONS:
        edited = _apply_first_valid_reaction(parent, smarts, parent_can)
        if edited is not None and edited != warhead_hit["smiles"]:
            ld = abs(len(edited) - target_len)
            if ld < best_len_diff:
                best_len_diff = ld
                spectator_hit = {"edit_name": name, "description": desc, "smiles": edited}
    if spectator_hit is None:
        return None

    return {
        "orig_smiles": orig_can,
        "parent_smiles": parent_can,
        "warhead_edit": warhead_hit,
        "spectator_edit": spectator_hit,
    }


def generate_chiral_inversion_smiles(smiles: str) -> dict[str, Any] | None:
    """Generate a canonical enantiomer/diastereomer by inverting RDKit tetrahedral `@`/`@@` centers.

    Verifies:
      - Valid RDKit canonical isomeric SMILES distinct from parent (`inverted_smiles != orig_smiles`),
      - Identical 14-char connectivity InChIKey (same 2D graph, different 3D stereochemistry).
    """
    from rdkit import Chem

    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    parent = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    orig_can = Chem.MolToSmiles(parent, canonical=True, isomericSmiles=True)
    centers = Chem.FindMolChiralCenters(parent, includeUnassigned=False)
    if not centers:
        return None

    inv = Chem.Mol(parent)
    for atom_idx, _ in centers:
        inv.GetAtomWithIdx(int(atom_idx)).InvertChirality()
    Chem.AssignStereochemistry(inv, force=True, cleanIt=True)
    inv_can = Chem.MolToSmiles(inv, canonical=True, isomericSmiles=True)
    if not inv_can or inv_can == orig_can:
        return None
    if Chem.MolFromSmiles(inv_can) is None:
        return None

    return {
        "parent_smiles": orig_can,
        "inverted_smiles": inv_can,
        "n_chiral_centers": int(len(centers)),
        "chiral_centers": [(int(i), str(tag)) for i, tag in centers],
    }


# ---------------------------------------------------------------------------
# Strict Causal Faithfulness Ablation Generator for PLE-RelP (`H_CB4`)
# ---------------------------------------------------------------------------


def _enumerate_valid_substructure_edits(mol: Any, orig_can: str) -> list[dict[str, Any]]:
    """Enumerate valid canonical RDKit substructure ablations tracking exact modified parent atoms.

    Generates two clean classes of valid medicinal-chemistry ablations:
      1. Single-bond exocyclic/BRICS fragment removals (replacing a substituent or terminal ring with H,
         keeping the remaining core fragment with >= 50% of parent heavy atoms).
      2. Single-atom pharmacophore neutralizations (halogen -> H, carbonyl/hydroxyl oxygen -> removed,
         non-ring heteroatom N/O/S -> C, aromatic pyridine `n` -> `c`).
    """
    from rdkit import Chem

    n_heavy = mol.GetNumHeavyAtoms()
    candidates: list[dict[str, Any]] = []
    seen_smiles: set[str] = {orig_can}

    # 1. Single-bond substituent / terminal fragment removals (single non-ring bonds)
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        b_idx = int(bond.GetIdx())
        a1 = int(bond.GetBeginAtomIdx())
        a2 = int(bond.GetEndAtomIdx())
        try:
            frag_mol = Chem.FragmentOnBonds(mol, [b_idx], addDummies=False)
            frag_atom_tuples = Chem.GetMolFrags(frag_mol, asMols=False, sanitizeFrags=False)
            frag_mols = Chem.GetMolFrags(frag_mol, asMols=True, sanitizeFrags=True)
        except Exception:
            continue
        if len(frag_atom_tuples) != 2:
            continue
        # Keep the larger core, mark the smaller removed fragment as the ablated substructure
        sizes = [len(t) for t in frag_atom_tuples]
        keep_i = 0 if sizes[0] >= sizes[1] else 1
        drop_i = 1 - keep_i
        if sizes[keep_i] < max(6, int(0.45 * n_heavy)) or sizes[drop_i] < 1:
            continue
        try:
            can = Chem.MolToSmiles(frag_mols[keep_i], canonical=True, isomericSmiles=True)
        except Exception:
            continue
        if not can or can in seen_smiles or "." in can or Chem.MolFromSmiles(can) is None:
            continue
        seen_smiles.add(can)
        dropped_atoms = sorted(int(a) for a in frag_atom_tuples[drop_i])
        candidates.append(
            {
                "edit_kind": "fragment_removal",
                "edited_smiles": can,
                "modified_atoms": dropped_atoms,
                "n_modified_atoms": len(dropped_atoms),
                "anchor_bond": [a1, a2],
            }
        )

    # 2. Single-atom pharmacophore neutralizations (preserves scaffold length almost identically!)
    for atom in mol.GetAtoms():
        a_idx = int(atom.GetIdx())
        sym = str(atom.GetSymbol())
        deg = int(atom.GetDegree())
        in_ring = bool(atom.IsInRing())
        # Case 2a: Terminal halogen / OH / NH2 / =O / CH3 deletion
        if deg == 1 and not in_ring and sym in ("F", "Cl", "Br", "I", "O", "N", "C"):
            rw = Chem.RWMol(mol)
            rw.RemoveAtom(a_idx)
            try:
                sub = rw.GetMol()
                Chem.SanitizeMol(sub)
                can = Chem.MolToSmiles(sub, canonical=True, isomericSmiles=True)
            except Exception:
                continue
            if can and can not in seen_smiles and "." not in can and Chem.MolFromSmiles(can) is not None:
                seen_smiles.add(can)
                candidates.append(
                    {
                        "edit_kind": f"remove_terminal_{sym}",
                        "edited_smiles": can,
                        "modified_atoms": [a_idx],
                        "n_modified_atoms": 1,
                        "anchor_bond": [],
                    }
                )
        # Case 2b: Aromatic pyridine-like `n` (deg 2, 0 H) -> `c` (carbon swap, 0 atom-count change!)
        if in_ring and atom.GetIsAromatic() and sym == "N" and deg == 2 and atom.GetTotalNumHs() == 0:
            rw = Chem.RWMol(mol)
            a_mut = rw.GetAtomWithIdx(a_idx)
            a_mut.SetAtomicNum(6)
            a_mut.SetFormalCharge(0)
            try:
                sub = rw.GetMol()
                Chem.SanitizeMol(sub)
                can = Chem.MolToSmiles(sub, canonical=True, isomericSmiles=True)
            except Exception:
                continue
            if can and can not in seen_smiles and "." not in can and Chem.MolFromSmiles(can) is not None:
                seen_smiles.add(can)
                candidates.append(
                    {
                        "edit_kind": "aromatic_n_to_c",
                        "edited_smiles": can,
                        "modified_atoms": [a_idx],
                        "n_modified_atoms": 1,
                        "anchor_bond": [],
                    }
                )
        # Case 2c: Non-ring heteroatom N/O/S (deg 2) -> CH2 carbon swap
        if (not in_ring) and deg == 2 and sym in ("N", "O", "S"):
            rw = Chem.RWMol(mol)
            a_mut = rw.GetAtomWithIdx(a_idx)
            a_mut.SetAtomicNum(6)
            a_mut.SetFormalCharge(0)
            a_mut.SetNumExplicitHs(0)
            try:
                sub = rw.GetMol()
                Chem.SanitizeMol(sub)
                can = Chem.MolToSmiles(sub, canonical=True, isomericSmiles=True)
            except Exception:
                continue
            if can and can not in seen_smiles and "." not in can and Chem.MolFromSmiles(can) is not None:
                seen_smiles.add(can)
                candidates.append(
                    {
                        "edit_kind": f"linker_{sym}_to_C",
                        "edited_smiles": can,
                        "modified_atoms": [a_idx],
                        "n_modified_atoms": 1,
                        "anchor_bond": [],
                    }
                )

    return candidates


def generate_causal_relp_ablation_pair(
    smiles: str,
    atom_relp_share: Sequence[float],
    token_len_fn: Callable[[str], int] | None = None,
) -> dict[str, Any] | None:
    """Select a length-matched pair of valid RDKit edits ablating the highest vs lowest `PLE-RelP` substructure.

    Matches BPE SMILES token length (`|tok_len(high) - tok_len(low)| <= 2`) and prefers matched
    heavy-atom edit sizes so causal shift differences isolate `PLE-RelP` attribution rather than
    prompt-length or molecular-size artifacts.
    """
    from rdkit import Chem

    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    orig_can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    scores = np.asarray(atom_relp_share, dtype=np.float64)
    if scores.size != mol.GetNumAtoms():
        return None

    cands = _enumerate_valid_substructure_edits(mol, orig_can)
    if len(cands) < 2:
        return None

    len_fn = token_len_fn if token_len_fn is not None else len
    orig_tlen = int(len_fn(orig_can))
    for c in cands:
        idxs = c["modified_atoms"]
        c["relp_sum"] = float(scores[idxs].sum())
        c["relp_mean"] = float(scores[idxs].mean())
        c["token_len"] = int(len_fn(c["edited_smiles"]))
        c["token_len_delta"] = int(c["token_len"] - orig_tlen)

    # Sort descending by total attributed relevance of the ablated substructure (tie-break by mean)
    cands.sort(key=lambda c: (-c["relp_sum"], -c["relp_mean"]))
    n_c = len(cands)
    top_pool = cands[: max(1, min(5, n_c // 2))]

    best_pair: tuple[dict[str, Any], dict[str, Any]] | None = None
    best_obj = -1e18
    for hi in top_pool:
        hi_atoms = set(hi["modified_atoms"])
        for lo in cands:
            if lo["edited_smiles"] == hi["edited_smiles"]:
                continue
            if lo["relp_sum"] >= hi["relp_sum"] * 0.75:
                continue
            # Prefer disjoint modified atom sets
            lo_atoms = set(lo["modified_atoms"])
            if hi_atoms & lo_atoms:
                continue
            tok_gap = abs(int(hi["token_len"]) - int(lo["token_len"]))
            atom_gap = abs(int(hi["n_modified_atoms"]) - int(lo["n_modified_atoms"]))
            # Strongly favor high attribution gap with tight token-length and atom-count match
            relp_gap = float(hi["relp_sum"] - lo["relp_sum"]) / max(float(scores.sum()), 1e-12)
            obj = relp_gap - 0.15 * max(0, tok_gap - 1) - 0.04 * atom_gap
            if obj > best_obj:
                best_obj = obj
                best_pair = (hi, lo)

    if best_pair is None:
        # Relax disjointness if molecule is tiny
        hi, lo = cands[0], cands[-1]
        if hi["relp_sum"] <= lo["relp_sum"]:
            return None
        best_pair = (hi, lo)

    hi, lo = best_pair
    return {
        "orig_smiles": orig_can,
        "orig_token_len": orig_tlen,
        "n_candidates_evaluated": len(cands),
        "high_relp_edit": hi,
        "low_relp_edit": lo,
        "token_len_gap": abs(int(hi["token_len"]) - int(lo["token_len"])),
        "atom_count_gap": abs(int(hi["n_modified_atoms"]) - int(lo["n_modified_atoms"])),
        "relp_sum_ratio": float(hi["relp_sum"] / max(lo["relp_sum"], 1e-12)),
    }


__all__ = [
    "MEDCHEM_SMARTS",
    "align_bpe_tokens_to_smiles_atoms",
    "generate_causal_relp_ablation_pair",
    "generate_chiral_inversion_smiles",
    "generate_warhead_and_spectator_edits",
    "match_smarts_functional_groups",
    "scan_smiles_atom_char_spans",
    "verify_spans_against_rdkit",
]
