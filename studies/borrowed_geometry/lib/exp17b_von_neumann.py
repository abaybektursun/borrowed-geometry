"""Experiment 17B: The Working von Neumann Language Machine (CPU x ROM Compositional Hot-Swapping).

Implements the complete Phase V Exp 17B library:
  1. Zero-Copy Streaming Carved CausalLM Loader (``load_carved_causal_lm_streaming``):
     - Builds ``AutoModelForCausalLM`` on ``meta`` device, streams one layer at a time via
       ``_SafetensorsCheckpoint`` + ``_load_single_layer(..., zero_mlp=(li in strip_set))``.
     - Explicitly requests ``needed_prefixes=["lm_head.", "embed_out."]`` so untied
       ``lm_head.weight`` shards (e.g. ``Qwen3-30B-A3B``) are always included.
     - Forces ``output_router_logits = False`` (preventing ``load_balancing_loss_func`` crashes
       on stripped MoE layers) and pins ``_experts_implementation = "grouped_mm"`` on CUDA.
     - Reconstructs ``rotary_emb`` freshly outside ``meta`` strictly in ``fp32``.
  2. Task-Agnostic Distillation Calibration (``Stage 0B``):
     - Pre-caches Intact teacher targets once on 256 WikiText-2 passages (``id 0..255``):
       ``topk_ids`` strictly in ``int32`` (``V=151,936 > 65,535``), ``topk_logprobs`` & exact
       ``tail_prob`` in ``fp16`` (~50 MB) + lazy per-``K`` exit hidden states.
     - Composite ``fp32`` loss ``L_KL_top128 + 0.2 * L_CE_WT2 + 1.0 * L_hid(L_end)`` with
       bottom-shell ``no_grad`` boundary, upper-shell ``use_reentrant=False`` gradient
       checkpointing, chunked ``lm_head`` projection, ``fp32`` master AdamW copies for ``bf16``
       RMSNorms, ``_param_sha256`` frozen-core lock, and ``RowShuffle(Attn)`` kill-switch.
  3. Trap-Audited Stage-0B Benchmark Suite:
     - Consistent BOS handling (prepend BOS iff ``tokenizer.bos_token_id is not None``;
       always ``>= 1`` prefix token before subject when ``bos=None``).
     - 5-way BPE-clean entity partition (``cal, eval, world_E1, world_E2, world_E3``) verifying
       BOTH left boundaries AND right/newline boundaries.
     - ``CURATED_ROM_TRIVIA_100`` with full multi-token teacher-forced grading (eliminating
       first-token collisions like ``" Hg" == " H"``) + ``STEM_MCQ_60`` (scoring ``' A'..' D'``
       and ``'A'..'D'``) + held-out WikiText-2 PPL (``id 256..319``).
     - Demo-disjoint context pools in ``two_hop_syllogism``, ``hybrid_*``, and
       ``cross_cartridge_2hop`` (demos strictly from ``cal_pool``), plus ``mquake_context_2hop``,
       ``babilong_2hop`` (held-out WikiText-2 haystack), and optional ``hotpotqa_context``.
  4. Compositional Dual-Cartridge von Neumann Machine & Rule-3 Baselines:
     - ``SparseGatedRomCartridge`` (zero-init ``down_proj``, scalar trigger gate ``bias=-3.0``)
       inside ``MultiCartridgeSlot`` with bit-exact ``unplug_all()`` (``max_abs_logit_diff==0.0``).
     - Strictly isolated dual-cartridge training (``logits_to_keep=1`` + 2-pass background
       silence KL/gate/delta regularizer), full 2x2+shuffled plug controls
       (``none, a_only, b_only, ab, ab_shuffled``), logit-lens intermediate ``E2`` rank,
       and matched-VRAM ``Dense + LoRA`` and ``In-Context RAG`` baselines.
"""
from __future__ import annotations

import contextlib
import copy
import gc
import inspect
import json
import math
import os
import statistics
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as _torch_ckpt
from torch import Tensor

from .backbones import (
    RMSNorm,
    _SafetensorsCheckpoint,
    _ZeroMLP,
    _assert_no_meta_tensors,
    _get_base_backbone,
    _get_decoder_layers,
    _get_layer_mlp_attr,
    _get_layers_from_base,
    _get_rotary_emb,
    _layer_mlp_expects_tuple,
    _load_embed_tokens,
    _load_single_layer,
    _replace_layer_mlp_with_zero,
)
from .exp14_periodic_splitbrain import (
    CURATED_ROM_TRIVIA_50,
    _FALLBACK_WIKITEXT_SNIPPETS,
    _compute_lm_ppl,
)
from .exp15c_language_vonneumann import (
    BenchmarkItem,
    ResidualBiasMLP,
    StrictlyLinearBridgeMLP,
    _decode_single,
    _encode_no_special,
    _get_attention_submodule,
    _get_final_norm,
    _get_hidden_size,
    _get_layer_residual_norms,
    _get_lm_head,
    _get_vocab_size,
    _param_sha256,
    _rand_int,
    _temporary_row_shuffle_attention,
)
from .exp17_schema import (
    CarvingCurveRow,
    CartridgeEvalResult,
    atomic_write_json,
)

__all__ = [
    "CURATED_ROM_TRIVIA_100",
    "STEM_MCQ_60",
    "MultiTokenBenchmarkItem",
    "MCQItem",
    "DryCausalLM",
    "SparseGatedRomCartridge",
    "MultiCartridgeSlot",
    "load_carved_causal_lm_streaming",
    "load_wikitext_passages",
    "make_wikitext_token_chunks",
    "cache_intact_teacher_targets",
    "sparse_topk_kl_loss",
    "calibrate_carved_cpu_task_agnostic",
    "apply_calibration_state",
    "extract_5way_bpe_clean_pools",
    "build_stage0b_benchmark_suite",
    "evaluate_stage0b_suite",
    "build_carving_curve_row",
    "check_stage0b_void_gate",
    "evaluate_gate_0b1_qwen25",
    "evaluate_gate_0b2_qwen3",
    "probe_model_induction_depths",
    "build_dual_world_datasets",
    "install_cartridge_slots",
    "train_isolated_rom_cartridge",
    "evaluate_dual_cartridge_von_neumann",
    "run_dense_lora_baseline",
    "run_in_context_rag_baseline",
]


# ---------------------------------------------------------------------------
# Extended Parametric ROM Benchmarks: CURATED_ROM_TRIVIA_100 & STEM_MCQ_60
# ---------------------------------------------------------------------------

_EXTRA_ROM_TRIVIA_50: tuple[tuple[str, str], ...] = (
    # World Capitals & Geography (15)
    ("The capital of Finland is", " Helsinki"),
    ("The capital of Denmark is", " Copenhagen"),
    ("The capital of Switzerland is", " Bern"),
    ("The capital of Turkey is", " Ankara"),
    ("The capital of Thailand is", " Bangkok"),
    ("The capital of Vietnam is", " Hanoi"),
    ("The capital of Peru is", " Lima"),
    ("The capital of Chile is", " Santiago"),
    ("The capital of Kenya is", " Nairobi"),
    ("The capital of Morocco is", " Rabat"),
    ("The longest river in South America is the", " Amazon"),
    ("The largest desert in Africa is the", " Sahara"),
    ("Mount Everest is located in the", " Himalayas"),
    ("The largest ocean on Earth is the", " Pacific"),
    ("The country famous for the Eiffel Tower is", " France"),
    # Chemistry & Elements (10)
    ("The chemical symbol for helium is", " He"),
    ("The chemical symbol for aluminum is", " Al"),
    ("The chemical symbol for chlorine is", " Cl"),
    ("The chemical symbol for magnesium is", " Mg"),
    ("The chemical symbol for zinc is", " Zn"),
    ("The chemical symbol for tin is", " Sn"),
    ("The chemical symbol for tungsten is", " W"),
    ("The chemical symbol for platinum is", " Pt"),
    ("The chemical symbol for phosphorus is", " P"),
    ("The chemical symbol for sulfur is", " S"),
    # History, Literature & Arts (10)
    ("The author of Pride and Prejudice is Jane", " Austen"),
    ("The author of the Odyssey is", " Homer"),
    ("The first president of the United States was George", " Washington"),
    ("The ancient Roman amphitheater in Rome is the", " Colosseum"),
    ("The composer of the Ninth Symphony was Ludwig van", " Beethoven"),
    ("The painter of The Starry Night was Vincent van", " Gogh"),
    ("The currency of the United Kingdom is the", " pound"),
    ("The ancient empire ruled by Julius Caesar was", " Rome"),
    ("The playwright who wrote Hamlet was William", " Shakespeare"),
    ("The Italian astronomer who improved the telescope was", " Galileo"),
    # Biology, Physics & Astronomy (15)
    ("The red planet in our solar system is", " Mars"),
    ("The planet famous for its prominent ring system is", " Saturn"),
    ("The star at the center of our solar system is the", " Sun"),
    ("The gas plants absorb during photosynthesis is carbon", " dioxide"),
    ("The organ that pumps blood through the human body is the", " heart"),
    ("The molecule that carries genetic information in cells is", " DNA"),
    ("The SI unit of electrical resistance is the", " ohm"),
    ("The SI unit of force is the", " newton"),
    ("The SI unit of energy is the", " joule"),
    ("The SI unit of frequency is the", " hertz"),
    ("The study of living organisms is called", " biology"),
    ("The subatomic particle with a negative electric charge is the", " electron"),
    ("The subatomic particle with a positive electric charge is the", " proton"),
    ("The process by which liquid water turns into vapor is", " evaporation"),
    ("The natural satellite orbiting Earth is the", " Moon"),
)

# Replace duplicate helium entry cleanly so all 100 prompts are strictly unique
_EXTRA_ROM_TRIVIA_50_UNIQUE: tuple[tuple[str, str], ...] = tuple(
    ("The chemical symbol for nickel is", " Ni")
    if prompt == "The chemical symbol for helium is"
    else (prompt, ans)
    for prompt, ans in _EXTRA_ROM_TRIVIA_50
)

CURATED_ROM_TRIVIA_100: tuple[tuple[str, str], ...] = (
    CURATED_ROM_TRIVIA_50 + _EXTRA_ROM_TRIVIA_50_UNIQUE
)

# 60 non-hazardous college-level STEM textbook MCQs (15 Bio, 15 Chem, 15 Physics, 15 CS),
# strictly balanced: 15 each for A, B, C, D.
STEM_MCQ_60: tuple[dict[str, Any], ...] = (
    # --- Biology (15) ---
    {"domain": "biology", "question": "Which organelle is primarily responsible for ATP synthesis via oxidative phosphorylation in eukaryotes?", "choices": {"A": "Mitochondrion", "B": "Golgi apparatus", "C": "Lysosome", "D": "Peroxisome"}, "answer": "A"},
    {"domain": "biology", "question": "During DNA replication, which enzyme synthesizes the new complementary DNA strand in the 5' to 3' direction?", "choices": {"A": "RNA primase", "B": "DNA polymerase", "C": "DNA helicase", "D": "Topoisomerase"}, "answer": "B"},
    {"domain": "biology", "question": "In eukaryotic cells, where does transcription of nuclear genes take place?", "choices": {"A": "Cytoplasm", "B": "Ribosome", "C": "Nucleus", "D": "Endoplasmic reticulum"}, "answer": "C"},
    {"domain": "biology", "question": "Which nitrogenous base is found in RNA but not in DNA?", "choices": {"A": "Adenine", "B": "Guanine", "C": "Cytosine", "D": "Uracil"}, "answer": "D"},
    {"domain": "biology", "question": "What is the primary pigment that absorbs light energy during photosynthesis in green plants?", "choices": {"A": "Chlorophyll", "B": "Hemoglobin", "C": "Melanin", "D": "Rhodopsin"}, "answer": "A"},
    {"domain": "biology", "question": "Which phase of mitosis is characterized by chromosomes aligning along the metaphase plate?", "choices": {"A": "Prophase", "B": "Metaphase", "C": "Anaphase", "D": "Telophase"}, "answer": "B"},
    {"domain": "biology", "question": "Which macromolecule is composed of amino acid monomers linked by peptide bonds?", "choices": {"A": "Polysaccharide", "B": "Triglyceride", "C": "Protein", "D": "Nucleic acid"}, "answer": "C"},
    {"domain": "biology", "question": "In Mendelian genetics, what phenotypic ratio appears in the F2 generation of a monohybrid cross between two heterozygotes with complete dominance?", "choices": {"A": "1:1", "B": "2:1", "C": "1:2:1", "D": "3:1"}, "answer": "D"},
    {"domain": "biology", "question": "Which blood vessel type carries oxygen-rich blood away from the heart to systemic tissues?", "choices": {"A": "Arteries", "B": "Veins", "C": "Venules", "D": "Lymphatics"}, "answer": "A"},
    {"domain": "biology", "question": "What type of cellular transport moves solutes against their concentration gradient using ATP?", "choices": {"A": "Simple diffusion", "B": "Active transport", "C": "Osmosis", "D": "Facilitated diffusion"}, "answer": "B"},
    {"domain": "biology", "question": "Which part of the human brain is primarily responsible for coordinating voluntary movement and balance?", "choices": {"A": "Medulla oblongata", "B": "Hippocampus", "C": "Cerebellum", "D": "Hypothalamus"}, "answer": "C"},
    {"domain": "biology", "question": "Which RNA molecule carries specific amino acids to the ribosome during translation?", "choices": {"A": "mRNA", "B": "rRNA", "C": "snRNA", "D": "tRNA"}, "answer": "D"},
    {"domain": "biology", "question": "What is the basic structural and functional filtering unit of the vertebrate kidney?", "choices": {"A": "Nephron", "B": "Alveolus", "C": "Neuron", "D": "Sarcomere"}, "answer": "A"},
    {"domain": "biology", "question": "Which process produces four genetically distinct haploid gametes from one diploid germ cell?", "choices": {"A": "Mitosis", "B": "Meiosis", "C": "Binary fission", "D": "Budding"}, "answer": "B"},
    {"domain": "biology", "question": "Which organelle modifies, sorts, and packages secreted proteins into vesicles?", "choices": {"A": "Centrosome", "B": "Vacuole", "C": "Golgi apparatus", "D": "Nucleolus"}, "answer": "C"},
    # --- Chemistry (15) ---
    {"domain": "chemistry", "question": "What is the atomic number of carbon?", "choices": {"A": "4", "B": "8", "C": "12", "D": "6"}, "answer": "D"},
    {"domain": "chemistry", "question": "Which bond forms through the sharing of electron pairs between two nonmetal atoms?", "choices": {"A": "Covalent bond", "B": "Ionic bond", "C": "Metallic bond", "D": "Hydrogen bond"}, "answer": "A"},
    {"domain": "chemistry", "question": "At 25 degrees Celsius, what is the pH of a neutral aqueous solution?", "choices": {"A": "0", "B": "7", "C": "10", "D": "14"}, "answer": "B"},
    {"domain": "chemistry", "question": "Which group of the periodic table contains the noble gases?", "choices": {"A": "Group 1", "B": "Group 2", "C": "Group 18", "D": "Group 17"}, "answer": "C"},
    {"domain": "chemistry", "question": "What is the approximate value of Avogadro's constant in particles per mole?", "choices": {"A": "3.00 x 10^8", "B": "1.38 x 10^-23", "C": "6.63 x 10^-34", "D": "6.02 x 10^23"}, "answer": "D"},
    {"domain": "chemistry", "question": "Which law states that at constant temperature, the pressure of an ideal gas is inversely proportional to its volume?", "choices": {"A": "Boyle's law", "B": "Charles's law", "C": "Avogadro's law", "D": "Dalton's law"}, "answer": "A"},
    {"domain": "chemistry", "question": "In a redox reaction, what happens to the species that undergoes oxidation?", "choices": {"A": "It gains electrons", "B": "It loses electrons", "C": "It gains protons", "D": "It loses neutrons"}, "answer": "B"},
    {"domain": "chemistry", "question": "What is the molecular geometry of methane (CH4) according to VSEPR theory?", "choices": {"A": "Linear", "B": "Trigonal planar", "C": "Tetrahedral", "D": "Octahedral"}, "answer": "C"},
    {"domain": "chemistry", "question": "Which element has the highest electronegativity on the Pauling scale?", "choices": {"A": "Oxygen", "B": "Chlorine", "C": "Nitrogen", "D": "Fluorine"}, "answer": "D"},
    {"domain": "chemistry", "question": "What is the effect of a catalyst on a chemical reaction?", "choices": {"A": "It lowers the activation energy", "B": "It increases the equilibrium constant", "C": "It raises the enthalpy change", "D": "It is consumed stoichiometrically"}, "answer": "A"},
    {"domain": "chemistry", "question": "Which state of matter has a definite volume but takes the shape of its container?", "choices": {"A": "Solid", "B": "Liquid", "C": "Gas", "D": "Plasma"}, "answer": "B"},
    {"domain": "chemistry", "question": "What is the hybridization of the carbon atoms in ethene (C2H4)?", "choices": {"A": "sp", "B": "sp3", "C": "sp2", "D": "sp3d"}, "answer": "C"},
    {"domain": "chemistry", "question": "Which subshell has an angular momentum quantum number l equal to 2?", "choices": {"A": "s subshell", "B": "p subshell", "C": "f subshell", "D": "d subshell"}, "answer": "D"},
    {"domain": "chemistry", "question": "What is the chemical formula of table salt (sodium chloride)?", "choices": {"A": "NaCl", "B": "KCl", "C": "NaOH", "D": "CaCl2"}, "answer": "A"},
    {"domain": "chemistry", "question": "Which thermodynamic quantity equals H - T*S and predicts spontaneity at constant temperature and pressure?", "choices": {"A": "Internal energy", "B": "Gibbs free energy", "C": "Enthalpy", "D": "Heat capacity"}, "answer": "B"},
    # --- Physics (15) ---
    {"domain": "physics", "question": "According to Newton's second law of motion, net force equals mass multiplied by what quantity?", "choices": {"A": "Velocity", "B": "Momentum", "C": "Acceleration", "D": "Displacement"}, "answer": "C"},
    {"domain": "physics", "question": "What is the SI unit of electric charge?", "choices": {"A": "Ampere", "B": "Volt", "C": "Watt", "D": "Coulomb"}, "answer": "D"},
    {"domain": "physics", "question": "Which law of thermodynamics states that the total entropy of an isolated system cannot decrease over time?", "choices": {"A": "Second law", "B": "Zeroth law", "C": "First law", "D": "Third law"}, "answer": "A"},
    {"domain": "physics", "question": "In a vacuum, what is the approximate speed of electromagnetic waves?", "choices": {"A": "3.0 x 10^6 m/s", "B": "3.0 x 10^8 m/s", "C": "3.0 x 10^10 m/s", "D": "3.0 x 10^5 m/s"}, "answer": "B"},
    {"domain": "physics", "question": "What is the kinetic energy of a mass m moving at non-relativistic speed v?", "choices": {"A": "m * v", "B": "m * v^2", "C": "0.5 * m * v^2", "D": "2 * m * v^2"}, "answer": "C"},
    {"domain": "physics", "question": "Which phenomenon explains the bending of light when passing from air into glass?", "choices": {"A": "Diffraction", "B": "Polarization", "C": "Dispersion", "D": "Refraction"}, "answer": "D"},
    {"domain": "physics", "question": "For a resistor obeying Ohm's law, how is voltage V related to current I and resistance R?", "choices": {"A": "V = I * R", "B": "V = I / R", "C": "V = R / I", "D": "V = I^2 * R"}, "answer": "A"},
    {"domain": "physics", "question": "Which fundamental force governs planetary orbits on astronomical scales?", "choices": {"A": "Strong nuclear force", "B": "Gravity", "C": "Weak nuclear force", "D": "Electromagnetism"}, "answer": "B"},
    {"domain": "physics", "question": "What is the relationship between wave speed v, frequency f, and wavelength lambda?", "choices": {"A": "v = f / lambda", "B": "v = lambda / f", "C": "v = f * lambda", "D": "v = f + lambda"}, "answer": "C"},
    {"domain": "physics", "question": "Which conservation law follows from time-translation symmetry by Noether's theorem?", "choices": {"A": "Conservation of charge", "B": "Conservation of linear momentum", "C": "Conservation of angular momentum", "D": "Conservation of energy"}, "answer": "D"},
    {"domain": "physics", "question": "What is the SI unit of magnetic flux density (magnetic field B)?", "choices": {"A": "Tesla", "B": "Weber", "C": "Henry", "D": "Farad"}, "answer": "A"},
    {"domain": "physics", "question": "In simple harmonic motion of a mass-spring system, the restoring force is proportional to what?", "choices": {"A": "Velocity", "B": "Displacement", "C": "Kinetic energy", "D": "Time"}, "answer": "B"},
    {"domain": "physics", "question": "What does the photoelectric effect demonstrate about electromagnetic radiation?", "choices": {"A": "It requires a luminiferous ether", "B": "It is purely longitudinal", "C": "It is quantized in photons", "D": "It has rest mass"}, "answer": "C"},
    {"domain": "physics", "question": "Two identical resistors of resistance R connected in parallel have what equivalent resistance?", "choices": {"A": "2R", "B": "R", "C": "R/4", "D": "R/2"}, "answer": "D"},
    {"domain": "physics", "question": "What is the SI unit of power?", "choices": {"A": "Watt", "B": "Joule", "C": "Pascal", "D": "Newton"}, "answer": "A"},
    # --- Computer Science (15) ---
    {"domain": "cs", "question": "What is the worst-case time complexity of binary search on a sorted array of n elements?", "choices": {"A": "O(n)", "B": "O(log n)", "C": "O(n log n)", "D": "O(1)"}, "answer": "B"},
    {"domain": "cs", "question": "Which data structure operates strictly on a Last-In, First-Out (LIFO) discipline?", "choices": {"A": "Queue", "B": "Hash table", "C": "Stack", "D": "Binary heap"}, "answer": "C"},
    {"domain": "cs", "question": "Which algorithm computes single-source shortest paths in a graph with non-negative edge weights?", "choices": {"A": "Kruskal's algorithm", "B": "Prim's algorithm", "C": "Floyd-Warshall", "D": "Dijkstra's algorithm"}, "answer": "D"},
    {"domain": "cs", "question": "What is the worst-case time complexity of merge sort on an array of n elements?", "choices": {"A": "O(n log n)", "B": "O(n^2)", "C": "O(n)", "D": "O(log n)"}, "answer": "A"},
    {"domain": "cs", "question": "Which graph traversal algorithm uses a FIFO queue to explore vertices level by level?", "choices": {"A": "Depth-first search", "B": "Breadth-first search", "C": "Topological sort", "D": "Tarjan's algorithm"}, "answer": "B"},
    {"domain": "cs", "question": "In relational databases, which SQL clause is used to filter rows returned by a SELECT query?", "choices": {"A": "ORDER BY", "B": "GROUP BY", "C": "WHERE", "D": "JOIN"}, "answer": "C"},
    {"domain": "cs", "question": "Which transport-layer Internet protocol provides reliable, ordered, connection-oriented byte streams?", "choices": {"A": "UDP", "B": "ICMP", "C": "ARP", "D": "TCP"}, "answer": "D"},
    {"domain": "cs", "question": "How many distinct values can be represented by an unsigned 8-bit integer?", "choices": {"A": "256", "B": "128", "C": "64", "D": "512"}, "answer": "A"},
    {"domain": "cs", "question": "In an operating system, what condition occurs when two or more processes wait indefinitely for resources held by each other?", "choices": {"A": "Thrashing", "B": "Deadlock", "C": "Paging", "D": "Spooling"}, "answer": "B"},
    {"domain": "cs", "question": "Which tree traversal visits the left subtree, then the root node, then the right subtree?", "choices": {"A": "Preorder", "B": "Postorder", "C": "Inorder", "D": "Level-order"}, "answer": "C"},
    {"domain": "cs", "question": "In asymptotic complexity theory, which class consists of decision problems verifiable in polynomial time?", "choices": {"A": "P", "B": "PSPACE", "C": "EXP", "D": "NP"}, "answer": "D"},
    {"domain": "cs", "question": "What is the expected average-case lookup time complexity of a well-sized hash table?", "choices": {"A": "O(1)", "B": "O(log n)", "C": "O(n)", "D": "O(n log n)"}, "answer": "A"},
    {"domain": "cs", "question": "Which hardware component stores recently accessed memory lines closest to the CPU core for low-latency retrieval?", "choices": {"A": "Solid-state drive", "B": "L1 cache", "C": "Main DRAM", "D": "PCIe bus"}, "answer": "B"},
    {"domain": "cs", "question": "Which Boolean operation outputs true if and only if both of its inputs differ?", "choices": {"A": "AND", "B": "OR", "C": "XOR", "D": "NAND"}, "answer": "C"},
    {"domain": "cs", "question": "What is the minimum number of edges in a connected undirected graph with n vertices?", "choices": {"A": "n", "B": "n + 1", "C": "2n", "D": "n - 1"}, "answer": "D"},
)

assert len(CURATED_ROM_TRIVIA_100) == 100
assert len(STEM_MCQ_60) == 60


# ---------------------------------------------------------------------------
# Data Structures & Low-Level Helpers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MultiTokenBenchmarkItem:
    """Teacher-forced single- or multi-token benchmark item (eliminates first-token collisions)."""

    prefix_ids: Tensor  # 1D int64 [T]
    target_ids: tuple[int, ...]  # 1+ exact target token IDs
    candidate_sequences: tuple[tuple[int, ...], ...] = ()
    prompt_text: str = ""
    target_text: str = ""

    @property
    def target_id(self) -> int:
        return int(self.target_ids[0])


@dataclass(frozen=True)
class MCQItem:
    """4-choice STEM MCQ item tracking both spaced (' A') and unspaced ('A') token IDs."""

    prefix_ids: Tensor
    answer_letter: str  # "A" | "B" | "C" | "D"
    option_spaced_ids: dict[str, tuple[int, ...]]
    option_unspaced_ids: dict[str, tuple[int, ...]]
    prompt_text: str = ""
    domain: str = ""


class _DryAttn(nn.Module):
    def __init__(self, hidden_size: int, n_heads: int = 4):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.n_heads = int(n_heads)
        self.head_dim = self.hidden_size // self.n_heads
        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

    def forward(self, x: Tensor, output_attentions: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        B, T, H = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if output_attentions:
            scale = 1.0 / math.sqrt(float(self.head_dim))
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
            mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
            attn_w = torch.softmax(scores, dim=-1)
            out = torch.matmul(attn_w.to(dtype=v.dtype), v)
            y = self.o_proj(out.transpose(1, 2).contiguous().view(B, T, H))
            return y, attn_w
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, H))


class _DryMLP(nn.Module):
    def __init__(self, hidden_size: int, ffn_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, ffn_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, ffn_size, bias=False)
        self.down_proj = nn.Linear(ffn_size, hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _DryDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, ffn_size: int, n_heads: int = 4):
        super().__init__()
        self.input_layernorm = RMSNorm(hidden_size)
        self.self_attn = _DryAttn(hidden_size, n_heads=n_heads)
        self.post_attention_layernorm = RMSNorm(hidden_size)
        self.mlp: nn.Module = _DryMLP(hidden_size, ffn_size)

    def forward(self, x: Tensor, output_attentions: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        if output_attentions:
            attn_out, attn_w = self.self_attn(self.input_layernorm(x), output_attentions=True)
        else:
            attn_out = self.self_attn(self.input_layernorm(x), output_attentions=False)
            attn_w = None
        x = x + attn_out
        mlp_out = self.mlp(self.post_attention_layernorm(x))
        if isinstance(mlp_out, tuple):
            mlp_out = mlp_out[0]
        x = x + mlp_out
        if output_attentions:
            assert attn_w is not None
            return x, attn_w
        return x


class DryCausalLM(nn.Module):
    """Minimal HF-structured causal LM for zero-network CPU tests & ``--dry`` runs."""

    def __init__(
        self,
        vocab_size: int = 256,
        hidden_size: int = 64,
        n_layers: int = 6,
        ffn_size: int = 128,
        n_heads: int = 4,
    ):
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=int(vocab_size),
            hidden_size=int(hidden_size),
            num_hidden_layers=int(n_layers),
            num_attention_heads=int(n_heads),
            num_key_value_heads=int(n_heads),
            head_dim=int(hidden_size // n_heads),
            output_router_logits=False,
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.model.layers = nn.ModuleList(
            [_DryDecoderLayer(hidden_size, ffn_size, n_heads=n_heads) for _ in range(n_layers)]
        )
        self.model.norm = RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward_hidden(
        self,
        input_ids: Tensor,
        output_attentions: bool = False,
    ) -> tuple[Tensor, tuple[Tensor, ...] | None]:
        h = self.model.embed_tokens(input_ids)
        attns: list[Tensor] = []
        for layer in self.model.layers:
            if output_attentions:
                h, aw = layer(h, output_attentions=True)
                attns.append(aw)
            else:
                h = layer(h)
        h = self.model.norm(h)
        return h, (tuple(attns) if output_attentions else None)

    def forward(
        self,
        input_ids: Tensor,
        use_cache: bool = False,
        logits_to_keep: int = 0,
        output_attentions: bool = False,
    ) -> SimpleNamespace:
        del use_cache
        h, attns = self.forward_hidden(input_ids, output_attentions=output_attentions)
        if isinstance(logits_to_keep, int) and logits_to_keep > 0:
            h = h[:, -logits_to_keep:, :]
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits, attentions=attns)


def _atomic_torch_save(path: str | Path, obj: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def _encode_prompt(tokenizer: Any, text: str) -> list[int]:
    """Consistent BOS encoding: prepend BOS iff ``tokenizer.bos_token_id is not None``."""
    ids = _encode_no_special(tokenizer, text)
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if isinstance(bos_id, int) and bos_id >= 0:
        if not ids or ids[0] != bos_id:
            ids = [int(bos_id)] + ids
    return ids


def _forward_logits_17b(
    hf_model: nn.Module,
    input_ids: Tensor,
    *,
    logits_to_keep: int = 0,
) -> Tensor:
    """Safe CausalLM forward (NEVER passes ``labels``; uses ``logits_to_keep`` when supported)."""
    fwd_params = inspect.signature(hf_model.forward).parameters
    kwargs: dict[str, Any] = {}
    if "use_cache" in fwd_params:
        kwargs["use_cache"] = False
    if logits_to_keep > 0 and "logits_to_keep" in fwd_params:
        kwargs["logits_to_keep"] = int(logits_to_keep)
    out = hf_model(input_ids=input_ids, **kwargs)
    logits = out.logits if hasattr(out, "logits") else out[0]
    if logits_to_keep > 0 and logits.shape[1] > logits_to_keep:
        logits = logits[:, -logits_to_keep:, :]
    return logits


def _forward_final_hidden(hf_model: nn.Module, input_ids: Tensor) -> Tensor:
    """Run backbone up to final RMSNorm (before ``lm_head``) to enable chunked vocab projection."""
    if hasattr(hf_model, "forward_hidden") and callable(hf_model.forward_hidden):
        h, _ = hf_model.forward_hidden(input_ids, output_attentions=False)
        return h
    base = _get_base_backbone(hf_model)
    if type(base).forward is not nn.Module.forward:
        base_params = inspect.signature(base.forward).parameters
        kwargs: dict[str, Any] = {"use_cache": False} if "use_cache" in base_params else {}
        out = base(input_ids=input_ids, **kwargs)
        if hasattr(out, "last_hidden_state"):
            return out.last_hidden_state
        return out[0] if isinstance(out, tuple) else out
    # Generic fallback: capture input to lm_head via forward pre-hook
    lm_head = _get_lm_head(hf_model)
    cap: list[Tensor] = []

    def _pre(_mod: nn.Module, args: tuple[Any, ...]) -> None:
        cap.append(args[0])

    handle = lm_head.register_forward_pre_hook(_pre)
    try:
        _forward_logits_17b(hf_model, input_ids)
    finally:
        handle.remove()
    if not cap:
        raise RuntimeError("Failed to capture final hidden state entering lm_head")
    return cap[0]


@contextlib.contextmanager
def _carved_train_memory_context(
    hf_model: nn.Module,
    l_start: int,
    l_end: int,
    *,
    enable_upper_ckpt: bool = True,
):
    """Bottom-shell ``no_grad`` boundary (``embed + L0..L_{s-1}``) + upper-shell
    ``use_reentrant=False`` gradient checkpointing (``L_{e+1}..L_{N-1}``).
    """
    layers = _get_decoder_layers(hf_model)
    n_layers = len(layers)
    embed = hf_model.get_input_embeddings()

    saved_forwards: list[tuple[nn.Module, Any]] = []
    pre_handle = None

    try:
        # 1. Bottom shell strictly inside torch.no_grad()
        if l_start > 0:
            orig_emb_fwd = embed.forward
            saved_forwards.append((embed, orig_emb_fwd))

            def _no_grad_emb(*args: Any, _orig=orig_emb_fwd, **kwargs: Any) -> Any:
                with torch.no_grad():
                    return _orig(*args, **kwargs)

            embed.forward = _no_grad_emb  # type: ignore[method-assign]

            for li in range(0, l_start):
                lyr = layers[li]
                orig_l_fwd = lyr.forward
                saved_forwards.append((lyr, orig_l_fwd))

                def _no_grad_layer(*args: Any, _orig=orig_l_fwd, **kwargs: Any) -> Any:
                    with torch.no_grad():
                        return _orig(*args, **kwargs)

                lyr.forward = _no_grad_layer  # type: ignore[method-assign]

            def _detach_boundary(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]):
                if args and isinstance(args[0], Tensor):
                    return (args[0].detach(), *args[1:]), kwargs
                if "hidden_states" in kwargs and isinstance(kwargs["hidden_states"], Tensor):
                    new_kw = dict(kwargs)
                    new_kw["hidden_states"] = new_kw["hidden_states"].detach()
                    return args, new_kw
                return args, kwargs

            pre_handle = layers[l_start].register_forward_pre_hook(_detach_boundary, with_kwargs=True)

        # 2. Upper shell gradient checkpointing (use_reentrant=False)
        if enable_upper_ckpt:
            for li in range(l_end + 1, n_layers):
                lyr = layers[li]
                orig_u_fwd = lyr.forward
                saved_forwards.append((lyr, orig_u_fwd))

                def _ckpt_layer(*args: Any, _orig=orig_u_fwd, **kwargs: Any) -> Any:
                    if torch.is_grad_enabled():
                        return _torch_ckpt.checkpoint(_orig, *args, use_reentrant=False, **kwargs)
                    return _orig(*args, **kwargs)

                lyr.forward = _ckpt_layer  # type: ignore[method-assign]

        yield
    finally:
        if pre_handle is not None:
            pre_handle.remove()
        for mod, orig_fwd in reversed(saved_forwards):
            mod.forward = orig_fwd  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# 1. Zero-Copy Streaming Carved CausalLM Loader
# ---------------------------------------------------------------------------

def _locate_attr_holder(candidates: Sequence[nn.Module], attr_names: Sequence[str]) -> tuple[nn.Module, str, nn.Module] | None:
    for mod in candidates:
        for attr in attr_names:
            sub = getattr(mod, attr, None)
            if isinstance(sub, nn.Module):
                return mod, attr, sub
    return None


def _get_boundary_entry_norm(layer: nn.Module) -> nn.Module | None:
    for attr in ("input_layernorm", "ln_1", "norm1"):
        sub = getattr(layer, attr, None)
        if isinstance(sub, nn.Module):
            return sub
    return None


def load_carved_causal_lm_streaming(
    model_id_or_dir: str | Path,
    *,
    strip_layer_range: tuple[int, int] | None = None,
    device: torch.device | str = "cuda",
    compute_dtype: torch.dtype = torch.bfloat16,
    revision: str | None = None,
    attn_impl: str | None = "sdpa",
) -> tuple[nn.Module, dict[str, Any]]:
    """Zero-copy streaming loader for intact or middle-carved HF CausalLMs.

    Materializes ``AutoModelForCausalLM`` on ``torch.device("meta")`` (0 bytes), then streams
    embeddings, one decoder layer at a time via ``_load_single_layer(..., zero_mlp=...)``,
    final norm, ``fp32`` ``rotary_emb``, and ``lm_head`` directly onto ``device``.

    Stripped MLP/MoE tensors are NEVER read from disk (zero ``ckpt.get_tensor`` calls on
    ``layers.{li}.mlp.*`` for ``li in strip_set``).
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)

    # Fetch config first (1 KB) so we know num_hidden_layers for selective shard selection
    top_cfg = AutoConfig.from_pretrained(str(model_id_or_dir), revision=revision)
    if hasattr(top_cfg, "get_text_config"):
        text_cfg = top_cfg.get_text_config()
    else:
        text_cfg = getattr(top_cfg, "text_config", top_cfg)

    num_layers = int(text_cfg.num_hidden_layers)
    if strip_layer_range is not None:
        s, e = int(strip_layer_range[0]), int(strip_layer_range[1])
        if not (0 <= s <= e < num_layers):
            raise ValueError(
                f"Invalid strip_layer_range=({s}, {e}) for model with num_layers={num_layers}"
            )
        strip_set = set(range(s, e + 1))
    else:
        strip_set = set()

    # CRITICAL Trap-Auditor invariant 1: NEVER compute MoE router aux loss on stripped models
    if hasattr(top_cfg, "output_router_logits"):
        top_cfg.output_router_logits = False
    if hasattr(text_cfg, "output_router_logits"):
        text_cfg.output_router_logits = False

    if attn_impl is not None:
        top_cfg._attn_implementation = attn_impl
        text_cfg._attn_implementation = attn_impl

    # CRITICAL Trap-Auditor invariant 2: Pin grouped_mm on CUDA for MoE models
    if (
        dev.type == "cuda"
        and torch.cuda.is_available()
        and (hasattr(text_cfg, "num_experts") or hasattr(text_cfg, "n_routed_experts"))
    ):
        try:
            import transformers.integrations.moe as _hf_moe

            if hasattr(_hf_moe, "grouped_mm_experts_forward"):
                top_cfg._experts_implementation = "grouped_mm"
                text_cfg._experts_implementation = "grouped_mm"
        except Exception:
            pass

    # CRITICAL Trap-Auditor invariant 3: Explicitly pass needed_prefixes=["lm_head.", "embed_out."]
    # so untied lm_head.weight shards (e.g. Qwen3-30B-A3B) are NEVER omitted!
    with _SafetensorsCheckpoint(
        model_id_or_dir,
        revision=revision,
        needed_layer_indices=list(range(num_layers)),
        include_embeddings=True,
        needed_prefixes=["lm_head.", "embed_out.", "output."],
    ) as ckpt:
        # Instantiate entire CausalLM skeleton on meta device (0 bytes RAM/VRAM)
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(top_cfg)

        if hasattr(model.config, "output_router_logits"):
            model.config.output_router_logits = False

        base = _get_base_backbone(model)
        if hasattr(getattr(base, "config", None), "output_router_logits"):
            base.config.output_router_logits = False
        layers = _get_layers_from_base(base)
        layer_cls = type(layers[0])

        # Compute exact deleted MLP/MoE param count from meta skeleton before replacing
        deleted_params = 0
        for li in sorted(strip_set):
            mlp_attr = _get_layer_mlp_attr(layers[li])
            if mlp_attr is not None:
                old_mlp = getattr(layers[li], mlp_attr)
                deleted_params += sum(p.numel() for p in old_mlp.parameters())

        # 1. Materialize input embeddings -> device
        embed_meta = model.get_input_embeddings()
        embed_mat = _load_embed_tokens(ckpt, embed_meta, compute_dtype).to(device=dev)
        if hasattr(model, "set_input_embeddings"):
            model.set_input_embeddings(embed_mat)
        else:
            holder = _locate_attr_holder([base, model], ("embed_tokens", "embed_in", "wte", "embeddings"))
            if holder is None:
                raise RuntimeError(f"Could not assign materialized embeddings on {type(model).__name__}")
            setattr(holder[0], holder[1], embed_mat)

        # 2. Stream decoder layers one by one -> device (skipping disk reads for stripped MLPs!)
        for li in range(num_layers):
            lyr = _load_single_layer(
                ckpt,
                text_cfg,
                layer_cls,
                li,
                compute_dtype,
                zero_mlp=(li in strip_set),
            )
            layers[li] = lyr.to(device=dev)
            del lyr
            if (li + 1) % 8 == 0:
                gc.collect()

        # 3. Final RMSNorm / LayerNorm -> device
        norm_holder = _locate_attr_holder(
            [base, model], ("norm", "final_layernorm", "ln_f", "final_layer_norm")
        )
        if norm_holder is not None:
            norm_parent, norm_attr, norm_meta = norm_holder
            norm_new = copy.deepcopy(norm_meta)
            norm_sd: dict[str, Tensor] = {}
            for pname, _ in norm_meta.named_parameters():
                found_key: str | None = None
                for cand in (
                    f"{ckpt.prefix}{norm_attr}.{pname}",
                    f"{ckpt.prefix}norm.{pname}",
                    f"{ckpt.prefix}final_layernorm.{pname}",
                    f"{ckpt.prefix}ln_f.{pname}",
                    f"{norm_attr}.{pname}",
                ):
                    if ckpt.has_key(cand):
                        found_key = cand
                        break
                if found_key is None:
                    raise KeyError(
                        f"Could not find final norm key for {norm_attr}.{pname} (prefix={ckpt.prefix!r})"
                    )
                norm_sd[pname] = ckpt.get_tensor(found_key).to(dtype=compute_dtype)
            norm_new.load_state_dict(norm_sd, strict=True, assign=True)
            setattr(norm_parent, norm_attr, norm_new.to(device=dev))

        # 4. Rotary Embeddings: reconstruct freshly OUTSIDE meta strictly in fp32!
        rotary_candidates: list[nn.Module] = [base]
        for outer_attr in ("model", "gpt_neox", "language_model"):
            outer = getattr(model, outer_attr, None)
            if isinstance(outer, nn.Module) and outer is not base:
                rotary_candidates.append(outer)
        if model is not base:
            rotary_candidates.append(model)
        rotary_holder = _locate_attr_holder(rotary_candidates, ("rotary_emb", "rotary_embeddings"))
        if rotary_holder is not None:
            rot_parent, rot_attr, rot_meta = rotary_holder
            rotary_cls = type(rot_meta)
            rotary_new = rotary_cls(text_cfg).to(device=dev)
            # Enforce fp32 invariant on all floating rotary buffers (e.g. inv_freq)
            for bname, buf in list(rotary_new.named_buffers(recurse=False)):
                if buf.is_floating_point() and buf.dtype != torch.float32:
                    setattr(rotary_new, bname, buf.to(dtype=torch.float32))
            setattr(rot_parent, rot_attr, rotary_new)

        # 5. lm_head (tied or untied) -> device
        lm_head_holder = _locate_attr_holder([model], ("lm_head", "embed_out", "output"))
        if lm_head_holder is not None:
            lm_parent, lm_attr, lm_meta = lm_head_holder
            lm_key: str | None = None
            for cand in (
                f"{lm_attr}.weight",
                "lm_head.weight",
                "embed_out.weight",
                "output.weight",
                f"{ckpt.prefix}{lm_attr}.weight",
            ):
                if ckpt.has_key(cand):
                    lm_key = cand
                    break

            tied = bool(
                getattr(
                    top_cfg,
                    "tie_word_embeddings",
                    getattr(text_cfg, "tie_word_embeddings", False),
                )
            )
            if tied:
                # ALWAYS tie when config declares tie_word_embeddings=True, even if a redundant
                # lm_head.weight key exists in safetensors (zero extra RAM/VRAM, exact weight sharing).
                lm_new = copy.deepcopy(lm_meta)
                lm_new.weight = model.get_input_embeddings().weight
                if getattr(lm_meta, "bias", None) is not None:
                    b_key = f"{lm_attr}.bias"
                    if ckpt.has_key(b_key):
                        lm_new.bias = nn.Parameter(
                            ckpt.get_tensor(b_key).to(device=dev, dtype=compute_dtype),
                            requires_grad=False,
                        )
                setattr(lm_parent, lm_attr, lm_new)
            else:
                if lm_key is None:
                    raise KeyError(
                        f"Untied lm_head weight not found in checkpoint {ckpt.snapshot_dir}"
                    )
                lm_new = copy.deepcopy(lm_meta)
                lm_sd: dict[str, Tensor] = {
                    "weight": ckpt.get_tensor(lm_key).to(dtype=compute_dtype)
                }
                if getattr(lm_meta, "bias", None) is not None:
                    b_key = lm_key.replace(".weight", ".bias")
                    if ckpt.has_key(b_key):
                        lm_sd["bias"] = ckpt.get_tensor(b_key).to(dtype=compute_dtype)
                lm_new.load_state_dict(lm_sd, strict=True, assign=True)
                setattr(lm_parent, lm_attr, lm_new.to(device=dev))

        _assert_no_meta_tensors(model, "load_carved_causal_lm_streaming")

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    unique_params = {id(p): p for p in model.parameters()}
    total_loaded_params = int(sum(p.numel() for p in unique_params.values()))
    peak_cuda_mb = (
        float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0))
        if (dev.type == "cuda" and torch.cuda.is_available())
        else 0.0
    )
    meta = {
        "model_id_or_dir": str(model_id_or_dir),
        "num_layers": int(num_layers),
        "k_stripped": int(len(strip_set)),
        "strip_layer_range": [int(strip_layer_range[0]), int(strip_layer_range[1])]
        if strip_layer_range is not None
        else None,
        "stripped_layers": sorted(strip_set),
        "total_loaded_params": total_loaded_params,
        "deleted_params": int(deleted_params),
        "deleted_params_b": float(deleted_params / 1e9),
        "loaded_gb_bf16": float(total_loaded_params * 2.0 / 1e9),
        "peak_cuda_mb": peak_cuda_mb,
        "output_router_logits": bool(getattr(model.config, "output_router_logits", False)),
        "experts_implementation": getattr(model.config, "_experts_implementation", None),
    }
    return model, meta


# ---------------------------------------------------------------------------
# 2. WikiText-2 Corpus & Pre-Cached Intact Teacher Targets (Stage 0B)
# ---------------------------------------------------------------------------

def load_wikitext_passages(
    jsonl_path: str | Path | None = None,
) -> list[str]:
    """Load the 320 WikiText-2 passages (``id 0..255`` cal, ``id 256..319`` held-out eval)."""
    if jsonl_path is None:
        default_path = Path(__file__).resolve().parents[1] / "data" / "rosetta_wikitext_320.jsonl"
        jsonl_path = default_path
    p = Path(jsonl_path)
    if p.is_file():
        rows: list[tuple[int, str]] = []
        with p.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rows.append((int(rec.get("id", idx)), str(rec["text"])))
        rows.sort(key=lambda x: x[0])
        return [txt for _, txt in rows]
    # Deterministic synthetic fallback
    return [
        _FALLBACK_WIKITEXT_SNIPPETS[i % len(_FALLBACK_WIKITEXT_SNIPPETS)]
        for i in range(320)
    ]


def make_wikitext_token_chunks(
    passages: Sequence[str],
    tokenizer: Any | None,
    vocab_size: int,
    *,
    n_chunks: int = 256,
    seq_len: int = 256,
    seed: int = 17042,
) -> Tensor:
    """Pack ``passages`` into a contiguous ``int32`` tensor ``[n_chunks, seq_len]``."""
    if tokenizer is None:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        return torch.randint(0, max(2, int(vocab_size)), (int(n_chunks), int(seq_len)), generator=gen, dtype=torch.int32)

    bos_id = getattr(tokenizer, "bos_token_id", None)
    has_bos = isinstance(bos_id, int) and bos_id >= 0
    sep_ids = _encode_no_special(tokenizer, "\n") or []

    stream: list[int] = []
    for txt in passages:
        ids = _encode_no_special(tokenizer, str(txt))
        if ids:
            stream.extend(ids)
            stream.extend(sep_ids)

    payload_len = int(seq_len) - (1 if has_bos else 0)
    total_needed = int(n_chunks) * max(1, payload_len)
    if not stream:
        stream = [1] * total_needed
    while len(stream) < total_needed:
        stream.extend(stream)

    chunks: list[list[int]] = []
    for ci in range(int(n_chunks)):
        seg = stream[ci * payload_len : (ci + 1) * payload_len]
        if has_bos:
            chunks.append([int(bos_id)] + seg)
        else:
            chunks.append(seg)
    return torch.tensor(chunks, dtype=torch.int32)


def _resolve_cache_file(
    teacher_cache: dict[str, Any],
    raw_entry: str | Path,
    cache_dir_override: str | Path | None = None,
) -> Path:
    """Resolve a teacher-cache file path (supports portable relative names & absolute paths)."""
    p = Path(raw_entry)
    base_dir = Path(cache_dir_override) if cache_dir_override is not None else (
        Path(teacher_cache["out_dir"]) if teacher_cache.get("out_dir") else None
    )
    if p.is_absolute():
        if p.is_file():
            return p
        # Cross-machine S3 resume fallback: look for same basename inside local cache dir
        if base_dir is not None:
            cand = base_dir / p.name
            if cand.is_file():
                return cand
        return p
    if base_dir is not None:
        return base_dir / p
    return p


@torch.no_grad()
def cache_intact_teacher_targets(
    hf_model: nn.Module,
    cal_chunks: Tensor | Sequence[Tensor],
    exit_layers: Sequence[int],
    out_dir: str | Path,
    *,
    top_k: int = 128,
    batch_size: int = 8,
    chunk_t: int = 64,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Single Intact pass caching exact top-K sparse logits (``int32`` IDs!) + exit hidden states.

    Uses ``_forward_final_hidden`` + ``chunk_t`` slicing through ``lm_head`` to avoid huge
    unchunked ``[B, T-1, V]`` fp32 logits allocations (cuts peak VRAM by 4x on 152k vocabs).
    Persists portable relative filenames inside ``teacher_cache_meta.json`` for S3/spot resume.
    """
    dev = torch.device(device) if device is not None else next(hf_model.parameters()).device
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if isinstance(cal_chunks, Tensor):
        chunks_t = cal_chunks.detach().cpu().to(dtype=torch.int32)
    else:
        chunks_t = torch.stack([c.detach().cpu().to(dtype=torch.int32) for c in cal_chunks], dim=0)
    if chunks_t.ndim != 2 or chunks_t.shape[1] < 2:
        raise ValueError(f"Expected 2D cal_chunks [N, T>=2], got {tuple(chunks_t.shape)}")

    N, T = int(chunks_t.shape[0]), int(chunks_t.shape[1])
    T_pred = T - 1
    V = _get_vocab_size(hf_model)
    eff_k = min(int(top_k), int(V))
    layers = _get_decoder_layers(hf_model)
    lm_head = _get_lm_head(hf_model)
    sorted_exits = sorted({int(li) for li in exit_layers if 0 <= int(li) < len(layers)})
    hid_store_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32

    topk_ids_all = torch.empty((N, T_pred, eff_k), dtype=torch.int32)
    topk_lp_all = torch.empty((N, T_pred, eff_k), dtype=torch.float16)
    tail_prob_all = torch.empty((N, T_pred), dtype=torch.float16)
    exit_buffers: dict[int, list[Tensor]] = {li: [] for li in sorted_exits}

    handles = []
    for li in sorted_exits:
        def _make_hook(layer_idx: int):
            def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                exit_buffers[layer_idx].append(h.detach().to(device="cpu", dtype=hid_store_dtype))
            return _hook

        handles.append(layers[li].register_forward_hook(_make_hook(li)))

    was_training = hf_model.training
    hf_model.eval()
    try:
        bs = max(1, int(batch_size))
        step_t = max(1, int(chunk_t))
        for start in range(0, N, bs):
            end = min(N, start + bs)
            inp = chunks_t[start:end].to(device=dev, dtype=torch.long)
            h_pred = _forward_final_hidden(hf_model, inp)[:, :-1, :]  # [B, T-1, H]
            for t0 in range(0, T_pred, step_t):
                t1 = min(T_pred, t0 + step_t)
                logits_sl = lm_head(h_pred[:, t0:t1, :]).float()  # [B, dt, V]
                log_probs_sl = F.log_softmax(logits_sl, dim=-1)
                top_lp_sl, top_idx_sl = torch.topk(log_probs_sl, k=eff_k, dim=-1)
                head_mass_sl = torch.exp(top_lp_sl).sum(dim=-1)
                tail_p_sl = torch.clamp(1.0 - head_mass_sl, min=0.0, max=1.0)

                # CRITICAL: int32 for topk_ids (Qwen V=151,936 > 65,535 uint16 overflow!)
                topk_ids_all[start:end, t0:t1] = top_idx_sl.to(device="cpu", dtype=torch.int32)
                topk_lp_all[start:end, t0:t1] = top_lp_sl.to(device="cpu", dtype=torch.float16)
                tail_prob_all[start:end, t0:t1] = tail_p_sl.to(device="cpu", dtype=torch.float16)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            hf_model.train()

    _atomic_torch_save(out_path / "input_ids.pt", chunks_t)
    _atomic_torch_save(
        out_path / "sparse_logits_top128.pt",
        {
            "topk_ids": topk_ids_all,
            "topk_logprobs": topk_lp_all,
            "tail_prob": tail_prob_all,
            "top_k": int(eff_k),
            "vocab_size": int(V),
        },
    )
    exit_files_rel: dict[str, str] = {}
    for li in sorted_exits:
        h_cat = torch.cat(exit_buffers[li], dim=0)
        rel_name = f"exit_hidden_L{li}.pt"
        _atomic_torch_save(out_path / rel_name, h_cat)
        exit_files_rel[str(li)] = rel_name

    meta = {
        "out_dir": str(out_path),
        "n_chunks": int(N),
        "seq_len": int(T),
        "vocab_size": int(V),
        "top_k": int(eff_k),
        "input_ids_path": "input_ids.pt",
        "sparse_logits_path": "sparse_logits_top128.pt",
        "exit_hidden_paths": exit_files_rel,
        "exit_layers": sorted_exits,
    }
    atomic_write_json(out_path / "teacher_cache_meta.json", meta)
    return meta


def sparse_topk_kl_loss(
    student_logits_fp32: Tensor,
    topk_ids: Tensor,
    topk_logprobs: Tensor,
    tail_prob: Tensor,
    *,
    eps: float = 1e-8,
) -> Tensor:
    """Exact tail-preserving top-K forward KL ``KL(p_T || p_S)`` in ``fp32``.

    Guaranteed ``== 0.0`` when ``p_S == p_T``, strictly ``>= 0`` (even under ``fp16``
    teacher cache storage via simplex normalization), matches exact full-vocab KL when
    ``K == V``, and safely indexes ``int32`` token IDs ``> 65,535``.
    """
    log_p_s = F.log_softmax(student_logits_fp32.float(), dim=-1)
    idx = topk_ids.to(device=log_p_s.device, dtype=torch.long)
    log_p_s_topk = torch.gather(log_p_s, dim=-1, index=idx)  # [..., K]

    log_p_t_topk = topk_logprobs.to(device=log_p_s.device, dtype=torch.float32)
    p_t_topk = torch.exp(log_p_t_topk)
    p_t_tail = tail_prob.to(device=log_p_s.device, dtype=torch.float32).clamp(min=0.0, max=1.0)

    # Normalize (K+1)-bucket teacher simplex in fp32 to eliminate fp16 rounding drift
    total_t = (p_t_topk.sum(dim=-1) + p_t_tail).clamp_min(eps)
    log_total_t = torch.log(total_t)
    p_t_topk_n = p_t_topk / total_t.unsqueeze(-1)
    log_p_t_topk_n = log_p_t_topk - log_total_t.unsqueeze(-1)
    p_t_tail_n = p_t_tail / total_t

    kl_head = (p_t_topk_n * (log_p_t_topk_n - log_p_s_topk)).sum(dim=-1)

    p_s_head_sum = torch.exp(log_p_s_topk).sum(dim=-1)
    p_s_tail = (1.0 - p_s_head_sum).clamp(min=eps, max=1.0)
    kl_tail = torch.where(
        p_t_tail_n > 0.0,
        p_t_tail_n * (torch.log(p_t_tail_n.clamp_min(eps)) - torch.log(p_s_tail)),
        torch.zeros_like(p_t_tail_n),
    )
    return (kl_head + kl_tail).clamp_min(0.0).mean()


# ---------------------------------------------------------------------------
# 3. Task-Agnostic Distillation Calibration (Stage 0B)
# ---------------------------------------------------------------------------

def _collect_cal_trainable_norms(
    hf_model: nn.Module,
    l_start: int,
    l_end: int,
    *,
    cal_mode: str = "bias_only",
) -> list[tuple[str, nn.Parameter]]:
    """Return ``(canonical_key, param)`` for active carved-layer norms + boundary entry norm + final norm.

    In ``bias_only`` mode, ``ResidualBiasMLP`` ignores its input ``x`` completely, so
    ``post_attention_layernorm`` in ``l_start..l_end`` receives zero gradient and is NOT unfrozen
    or counted in trainable parameters; only active ``input_layernorm`` (pre-attention) norms are included.
    """
    layers = _get_decoder_layers(hf_model)
    n_layers = len(layers)
    named_norms: list[tuple[str, nn.Parameter]] = []
    seen: set[int] = set()

    def _add_mod(prefix: str, mod: nn.Module | None) -> None:
        if mod is None:
            return
        for pname, p in mod.named_parameters():
            if id(p) not in seen:
                seen.add(id(p))
                named_norms.append((f"{prefix}.{pname}", p))

    for li in range(l_start, l_end + 1):
        if cal_mode == "bias_only":
            _add_mod(f"layers.{li}.input_norm", _get_boundary_entry_norm(layers[li]))
        else:
            for ni, nmod in enumerate(_get_layer_residual_norms(layers[li])):
                _add_mod(f"layers.{li}.norm{ni}", nmod)
    if l_end + 1 < n_layers:
        _add_mod(f"layers.{l_end + 1}.entry_norm", _get_boundary_entry_norm(layers[l_end + 1]))
    _add_mod("final_norm", _get_final_norm(hf_model))
    return named_norms


def _collect_frozen_core_excluding(
    hf_model: nn.Module,
    trainable_params: Sequence[nn.Parameter],
) -> list[nn.Parameter]:
    """Return every unique parameter in ``hf_model`` NOT in ``trainable_params``."""
    train_ids = {id(p) for p in trainable_params}
    frozen: list[nn.Parameter] = []
    seen: set[int] = set()
    for p in hf_model.parameters():
        pid = id(p)
        if pid not in train_ids and pid not in seen:
            seen.add(pid)
            frozen.append(p)
    return frozen


def _chunked_distill_kl_ce(
    h_final_pred: Tensor,  # [B, T-1, H]
    lm_head: nn.Module,
    topk_ids: Tensor,      # [B, T-1, K]
    topk_lp: Tensor,       # [B, T-1, K]
    tail_p: Tensor,        # [B, T-1]
    targets: Tensor,       # [B, T-1]
    *,
    lambda_ce: float,
    chunk_t: int = 64,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute exact ``(L_total, L_kl, L_ce)`` over ``T-1`` positions in chunks along ``T``
    using ``use_reentrant=False`` checkpointing so peak ``fp32`` logits stay ``< 80 MB``.
    """
    T_pred = int(h_final_pred.shape[1])
    step_t = max(1, int(chunk_t))
    total_kl = h_final_pred.new_zeros((), dtype=torch.float32)
    total_ce = h_final_pred.new_zeros((), dtype=torch.float32)

    def _slice_fn(
        h_sl: Tensor,
        ids_sl: Tensor,
        lp_sl: Tensor,
        tp_sl: Tensor,
        tgt_sl: Tensor,
    ) -> tuple[Tensor, Tensor]:
        logits_sl = lm_head(h_sl).float()
        kl_sl = sparse_topk_kl_loss(logits_sl, ids_sl, lp_sl, tp_sl)
        ce_sl = F.cross_entropy(logits_sl.reshape(-1, logits_sl.shape[-1]), tgt_sl.reshape(-1))
        return kl_sl, ce_sl

    for t0 in range(0, T_pred, step_t):
        t1 = min(T_pred, t0 + step_t)
        weight = float(t1 - t0) / float(T_pred)
        h_sl = h_final_pred[:, t0:t1, :]
        ids_sl = topk_ids[:, t0:t1, :]
        lp_sl = topk_lp[:, t0:t1, :]
        tp_sl = tail_p[:, t0:t1]
        tgt_sl = targets[:, t0:t1]
        if torch.is_grad_enabled() and h_sl.requires_grad and step_t < T_pred:
            kl_sl, ce_sl = _torch_ckpt.checkpoint(
                _slice_fn, h_sl, ids_sl, lp_sl, tp_sl, tgt_sl, use_reentrant=False
            )
        else:
            kl_sl, ce_sl = _slice_fn(h_sl, ids_sl, lp_sl, tp_sl, tgt_sl)
        total_kl = total_kl + weight * kl_sl
        total_ce = total_ce + weight * ce_sl

    total = total_kl + float(lambda_ce) * total_ce
    return total, total_kl, total_ce


def calibrate_carved_cpu_task_agnostic(
    hf_model: nn.Module,
    teacher_cache: dict[str, Any],
    *,
    strip_layer_range: tuple[int, int],
    cal_mode: str = "bias_only",
    rank: int = 16,
    steps: int = 250,
    batch_size: int = 4,
    micro_batch: int = 2,
    lr: float = 3e-3,
    min_lr: float = 3e-4,
    lambda_ce: float = 0.2,
    lambda_hid: float = 1.0,
    chunk_t: int = 64,
    use_upper_grad_ckpt: bool = True,
    device: torch.device | str | None = None,
    seed: int = 17042,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Task-agnostic WikiText-2 intact-teacher distillation calibration for carved CPUs.

    Zero symbolic prompts in calibration. Trains ONLY ``ResidualBiasMLP`` (or
    ``StrictlyLinearBridgeMLP``) in ``strip_layer_range`` plus carved/boundary/final RMSNorms
    using ``fp32`` master AdamW copies for ``bf16`` norm weights, bottom-shell ``no_grad``,
    upper-shell ``use_reentrant=False`` grad checkpointing, and chunked ``lm_head`` projection.
    Verifies ``_param_sha256`` of 100% frozen core before/after.
    """
    if cal_mode not in ("bias_only", "linear_bridge_r16"):
        raise ValueError(f"Unsupported cal_mode={cal_mode!r}; expected 'bias_only' or 'linear_bridge_r16'")

    dev = torch.device(device) if device is not None else next(hf_model.parameters()).device
    layers = _get_decoder_layers(hf_model)
    n_layers = len(layers)
    hidden_size = _get_hidden_size(hf_model)
    l_start, l_end = int(strip_layer_range[0]), int(strip_layer_range[1])
    if not (0 <= l_start <= l_end < n_layers):
        raise ValueError(f"Invalid strip_layer_range=({l_start}, {l_end}) for {n_layers} layers")

    # Load pre-cached intact teacher targets (portable relative resolution; fail loud if missing!)
    ids_path = _resolve_cache_file(teacher_cache, teacher_cache["input_ids_path"])
    sparse_path = _resolve_cache_file(teacher_cache, teacher_cache["sparse_logits_path"])
    input_ids_all: Tensor = torch.load(ids_path, map_location="cpu", weights_only=True)
    sparse_pkg: dict[str, Any] = torch.load(sparse_path, map_location="cpu", weights_only=True)
    topk_ids_all: Tensor = sparse_pkg["topk_ids"]
    topk_lp_all: Tensor = sparse_pkg["topk_logprobs"]
    tail_p_all: Tensor = sparse_pkg["tail_prob"]

    exit_hid_paths = teacher_cache.get("exit_hidden_paths", {})
    raw_exit = exit_hid_paths.get(str(l_end)) or exit_hid_paths.get(l_end)
    exit_hid_all: Tensor | None = None
    if float(lambda_hid) > 0.0:
        if raw_exit is None:
            raise FileNotFoundError(
                f"lambda_hid={lambda_hid} > 0 but teacher_cache has no exit_hidden entry for L{l_end} "
                f"(available: {sorted(exit_hid_paths.keys())})"
            )
        exit_file = _resolve_cache_file(teacher_cache, raw_exit)
        if not exit_file.is_file():
            raise FileNotFoundError(
                f"lambda_hid={lambda_hid} > 0 but expected teacher exit hidden file is missing: {exit_file}"
            )
        exit_hid_all = torch.load(exit_file, map_location="cpu", weights_only=True)
    elif raw_exit is not None:
        exit_file = _resolve_cache_file(teacher_cache, raw_exit)
        if exit_file.is_file():
            exit_hid_all = torch.load(exit_file, map_location="cpu", weights_only=True)

    N_chunks = int(input_ids_all.shape[0])
    total_model_params = sum(p.numel() for p in {id(p): p for p in hf_model.parameters()}.values())

    # Freeze everything first
    for p in hf_model.parameters():
        p.requires_grad_(False)
        p.grad = None

    # Install calibration MLPs in strip_layer_range
    cal_mlps: dict[int, nn.Module] = {}
    for li in range(l_start, l_end + 1):
        layer = layers[li]
        mlp_attr = _get_layer_mlp_attr(layer)
        if mlp_attr is None:
            raise ValueError(f"Layer {li} has no recognized MLP attribute")
        ret_tuple = _layer_mlp_expects_tuple(layer, mlp_attr)
        if cal_mode == "bias_only":
            mod: nn.Module = ResidualBiasMLP(hidden_size, return_tuple=ret_tuple).to(device=dev)
        else:
            mod = StrictlyLinearBridgeMLP(hidden_size, rank=int(rank), return_tuple=ret_tuple).to(device=dev)
        setattr(layer, mlp_attr, mod)
        cal_mlps[li] = mod

    named_norms = _collect_cal_trainable_norms(hf_model, l_start, l_end, cal_mode=cal_mode)
    norm_before = {k: p.detach().float().cpu().clone() for k, p in named_norms}

    trainable_params: list[nn.Parameter] = []
    for mod in cal_mlps.values():
        for p in mod.parameters():
            p.requires_grad_(True)
            trainable_params.append(p)
    for _, p in named_norms:
        p.requires_grad_(True)
        trainable_params.append(p)

    frozen_core = _collect_frozen_core_excluding(hf_model, trainable_params)
    core_digest_before = _param_sha256(frozen_core)

    # fp32 master copies for bf16/fp16 trainable RMSNorm weights
    master_params: list[nn.Parameter] = []
    lowp_pairs: list[tuple[nn.Parameter, nn.Parameter]] = []
    for p in trainable_params:
        if p.dtype != torch.float32:
            mp = nn.Parameter(p.detach().float().clone())
            master_params.append(mp)
            lowp_pairs.append((p, mp))
        else:
            master_params.append(p)

    n_steps = max(1, int(steps))
    warmup_steps = max(1, int(round(0.1 * n_steps)))
    optimizer = torch.optim.AdamW(master_params, lr=float(lr), weight_decay=0.0)

    def _lr_for_step(st: int) -> float:
        if st < warmup_steps:
            return float(lr) * float(st + 1) / float(warmup_steps)
        if n_steps <= warmup_steps:
            return float(lr)
        prog = float(st - warmup_steps) / float(max(1, n_steps - warmup_steps))
        return float(min_lr) + 0.5 * (float(lr) - float(min_lr)) * (1.0 + math.cos(math.pi * prog))

    eff_bs = max(1, min(int(batch_size), N_chunks))
    eff_mb = max(1, min(int(micro_batch), eff_bs))
    lm_head = _get_lm_head(hf_model)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    # Hook on layers[l_end] to capture differentiable student exit hidden state h_end
    cap_hid: list[Tensor | None] = [None]

    def _hid_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
        h = out[0] if isinstance(out, tuple) else out
        cap_hid[0] = h

    hid_handle = layers[l_end].register_forward_hook(_hid_hook)

    hf_model.eval()
    loss_first = float("nan")
    loss_last = float("nan")
    kl_first = float("nan")
    kl_last = float("nan")
    ce_first = float("nan")
    ce_last = float("nan")
    hid_first = float("nan")
    hid_last = float("nan")

    try:
        with _carved_train_memory_context(
            hf_model, l_start, l_end, enable_upper_ckpt=use_upper_grad_ckpt
        ):
            for step in range(n_steps):
                cur_lr = _lr_for_step(step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                optimizer.zero_grad(set_to_none=True)
                for p, _ in lowp_pairs:
                    p.grad = None

                batch_idx = torch.randint(0, N_chunks, (eff_bs,), generator=gen).tolist()
                n_micro = int(math.ceil(eff_bs / float(eff_mb)))

                step_tot = 0.0
                step_kl = 0.0
                step_ce = 0.0
                step_hid = 0.0

                for m_i in range(n_micro):
                    sub_idx = batch_idx[m_i * eff_mb : (m_i + 1) * eff_mb]
                    w_frac = float(len(sub_idx)) / float(eff_bs)

                    inp = input_ids_all[sub_idx].to(device=dev, dtype=torch.long)
                    t_ids = topk_ids_all[sub_idx].to(device=dev)
                    t_lp = topk_lp_all[sub_idx].to(device=dev)
                    t_tp = tail_p_all[sub_idx].to(device=dev)

                    cap_hid[0] = None
                    h_final = _forward_final_hidden(hf_model, inp)
                    loss_kl_ce, l_kl, l_ce = _chunked_distill_kl_ce(
                        h_final[:, :-1, :],
                        lm_head,
                        t_ids,
                        t_lp,
                        t_tp,
                        inp[:, 1:],
                        lambda_ce=float(lambda_ce),
                        chunk_t=chunk_t,
                    )

                    if exit_hid_all is not None and float(lambda_hid) > 0.0:
                        h_s = cap_hid[0]
                        if h_s is None:
                            raise RuntimeError(f"Exit hidden hook on layer {l_end} did not fire")
                        h_t = exit_hid_all[sub_idx].to(device=dev, dtype=torch.float32)
                        h_sf = h_s.float()
                        # Skip BOS position t=0 when T > 1
                        if h_sf.shape[1] > 1:
                            h_sf = h_sf[:, 1:, :]
                            h_t = h_t[:, 1:, :]
                        cos_loss = (1.0 - F.cosine_similarity(h_sf, h_t, dim=-1, eps=1e-8)).mean()
                        rms_s = torch.sqrt(h_sf.pow(2).mean(dim=-1).clamp_min(1e-8))
                        rms_t = torch.sqrt(h_t.pow(2).mean(dim=-1).clamp_min(1e-8))
                        rms_loss = (torch.log(rms_s) - torch.log(rms_t)).pow(2).mean()
                        l_hid = cos_loss + rms_loss
                    else:
                        l_hid = h_final.new_zeros((), dtype=torch.float32)

                    mb_loss = (loss_kl_ce + float(lambda_hid) * l_hid) * w_frac
                    if not torch.isfinite(mb_loss):
                        raise RuntimeError(f"Non-finite Stage-0B calibration loss at step {step}: {mb_loss.item()}")
                    mb_loss.backward()

                    step_tot += float(mb_loss.item())
                    step_kl += float(l_kl.item()) * w_frac
                    step_ce += float(l_ce.item()) * w_frac
                    step_hid += float(l_hid.item()) * w_frac

                for p, mp in lowp_pairs:
                    if p.grad is not None:
                        mp.grad = p.grad.detach().float()
                torch.nn.utils.clip_grad_norm_(master_params, max_norm=1.0)
                optimizer.step()
                if lowp_pairs:
                    with torch.no_grad():
                        for p, mp in lowp_pairs:
                            p.data.copy_(mp.data.to(dtype=p.dtype))
                            p.grad = None

                if step == 0:
                    loss_first, kl_first, ce_first, hid_first = step_tot, step_kl, step_ce, step_hid
                loss_last, kl_last, ce_last, hid_last = step_tot, step_kl, step_ce, step_hid
    finally:
        hid_handle.remove()
        for p in trainable_params:
            p.requires_grad_(False)
            p.grad = None

    # Strict frozen-core SHA-256 verification
    for p in frozen_core:
        if p.requires_grad:
            raise RuntimeError("[Stage0B] Frozen core param had requires_grad=True")
        if p.grad is not None:
            raise RuntimeError("[Stage0B] Frozen core param received non-None gradient")
    core_digest_after = _param_sha256(frozen_core)
    if core_digest_after != core_digest_before:
        raise RuntimeError("[Stage0B] Frozen core weights mutated during task-agnostic calibration!")

    norm_max_delta = 0.0
    for k, p in named_norms:
        d = float((p.detach().float().cpu() - norm_before[k]).abs().max().item())
        if d > norm_max_delta:
            norm_max_delta = d

    n_train_params = int(sum(p.numel() for p in trainable_params))
    cal_state = {
        "cal_mode": str(cal_mode),
        "strip_layer_range": [int(l_start), int(l_end)],
        "rank": int(rank),
        "hidden_size": int(hidden_size),
        "mlps": {
            str(li): {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
            for li, mod in cal_mlps.items()
        },
        "norms": {k: p.detach().cpu().clone() for k, p in named_norms},
    }
    metrics = {
        "cal_mode": str(cal_mode),
        "strip_layer_range": [int(l_start), int(l_end)],
        "steps": int(n_steps),
        "trainable_params": n_train_params,
        "trainable_pct": float(100.0 * n_train_params / max(total_model_params, 1)),
        "frozen_core_sha256_ok": True,
        "norm_max_delta": float(norm_max_delta),
        "loss_first": float(loss_first),
        "loss_last": float(loss_last),
        "kl_first": float(kl_first),
        "kl_last": float(kl_last),
        "ce_first": float(ce_first),
        "ce_last": float(ce_last),
        "hid_first": float(hid_first),
        "hid_last": float(hid_last),
    }
    return cal_state, metrics


def apply_calibration_state(
    hf_model: nn.Module,
    cal_state: dict[str, Any],
    device: torch.device | str | None = None,
) -> tuple[int, int]:
    """Install a saved Stage-0B ``cal_state`` onto ``hf_model`` and freeze 100% of parameters."""
    dev = torch.device(device) if device is not None else next(hf_model.parameters()).device
    layers = _get_decoder_layers(hf_model)
    l_start, l_end = int(cal_state["strip_layer_range"][0]), int(cal_state["strip_layer_range"][1])
    cal_mode = str(cal_state["cal_mode"])
    hidden_size = int(cal_state["hidden_size"])
    rank = int(cal_state.get("rank", 16))

    for li in range(l_start, l_end + 1):
        layer = layers[li]
        mlp_attr = _get_layer_mlp_attr(layer)
        if mlp_attr is None:
            raise ValueError(f"Layer {li} has no MLP attribute")
        ret_tuple = _layer_mlp_expects_tuple(layer, mlp_attr)
        if cal_mode == "bias_only":
            mod: nn.Module = ResidualBiasMLP(hidden_size, return_tuple=ret_tuple).to(device=dev)
        elif cal_mode == "linear_bridge_r16":
            mod = StrictlyLinearBridgeMLP(hidden_size, rank=rank, return_tuple=ret_tuple).to(device=dev)
        else:
            raise ValueError(f"Unsupported cal_mode in cal_state: {cal_mode!r}")
        sd = cal_state["mlps"][str(li)] if str(li) in cal_state["mlps"] else cal_state["mlps"][li]
        mod.load_state_dict(sd)
        setattr(layer, mlp_attr, mod)

    named_norms = _collect_cal_trainable_norms(hf_model, l_start, l_end, cal_mode=cal_mode)
    saved_norms = cal_state["norms"]
    with torch.no_grad():
        for k, p in named_norms:
            if k not in saved_norms:
                raise KeyError(f"Missing norm key {k!r} in cal_state")
            p.copy_(saved_norms[k].to(device=p.device, dtype=p.dtype))

    for p in hf_model.parameters():
        p.requires_grad_(False)
        p.grad = None
    hf_model.eval()
    return l_start, l_end


# ---------------------------------------------------------------------------
# 4. 5-Way BPE-Clean Entity Partition (Left + Right/Newline Boundary Audited!)
# ---------------------------------------------------------------------------

_EXCLUDED_NONCE_WORDS_17B: frozenset[str] = frozenset(
    {
        "yes",
        "no",
        "true",
        "false",
        "rule",
        "fact",
        "entry",
        "lookup",
        "record",
        "chain",
        "entity",
        "note",
        "given",
        "here",
        "passage",
        "question",
        "answer",
        "where",
        "what",
        "does",
        "point",
        "maps",
        "corresponds",
        "links",
        "resolves",
        "transforms",
        "value",
        "world",
        "target",
        "moved",
        "held",
        "implies",
        "contradiction",
        "founder",
        "hometown",
        "author",
        "capital",
        "mentor",
        "academy",
        "inventor",
        "region",
        "item",
        "the",
        "and",
        "for",
        "with",
        "was",
        "who",
        *(ans.strip().lower() for _, ans in CURATED_ROM_TRIVIA_100),
    }
)

_LEFT_BOUNDARY_PREFIXES: tuple[str, ...] = (
    " ->",
    " =>",
    " ==>",
    "maps to",
    "corresponds to",
    "links to",
    "resolves to",
    "implies",
    "is",
    "into",
    "to",
    "of",
    "was",
    "by",
    "does",
    ",",
    "Rule:",
    "Fact:",
    "Entry:",
    "Lookup:",
    "Record:",
    "Chain:",
    "Answer:",
    "Entity:",
    "Given",
    "Note:",
    "\nRule:",
    "\nFact:",
    "\nEntry:",
    "\nChain:",
    "\nNote:",
    "\nRecord:",
)

_RIGHT_BOUNDARY_SUFFIXES: tuple[str, ...] = (
    " ->",
    " =>",
    " ==>",
    " maps",
    " implies",
    " was",
    " moved",
    " corresponds",
    " links",
    " transforms",
    " resolves",
    " point",
    ".",
    ",",
    "?",
    " is",
    " :",
    "\n",
)


def _passes_bpe_boundaries(
    tokenizer: Any,
    raw: str,
    tok_id: int,
    left_cache: list[tuple[str, list[int]]],
    right_cache: list[tuple[str, list[int]]],
    rule_prefix: list[int],
) -> bool:
    if _decode_single(tokenizer, tok_id) != raw:
        return False
    # Left boundaries (including newline-prefixed templates)
    for pfx, pfx_ids in left_cache:
        if _encode_no_special(tokenizer, pfx + raw) != [*pfx_ids, tok_id]:
            return False
    # Double-word adjacency (sub_cipher)
    if _encode_no_special(tokenizer, "Rule:" + raw + raw) != [*rule_prefix, tok_id, tok_id]:
        return False
    # Right & newline boundaries (BOTH standalone and inside Rule: context!)
    for sfx, sfx_ids in right_cache:
        if _encode_no_special(tokenizer, raw + sfx) != [tok_id, *sfx_ids]:
            return False
        if _encode_no_special(tokenizer, "Rule:" + raw + sfx) != [*rule_prefix, tok_id, *sfx_ids]:
            return False
    return True


def _resolve_yes_no_ids(tokenizer: Any) -> tuple[int, int]:
    ans_enc = _encode_no_special(tokenizer, "Answer:")
    yes_enc = _encode_no_special(tokenizer, "Answer: Yes")
    no_enc = _encode_no_special(tokenizer, "Answer: No")
    if len(yes_enc) == len(ans_enc) + 1 and yes_enc[:-1] == ans_enc:
        yes_id = int(yes_enc[-1])
    else:
        yf = _encode_no_special(tokenizer, " Yes")
        yes_id = int(yf[-1]) if yf else 1
    if len(no_enc) == len(ans_enc) + 1 and no_enc[:-1] == ans_enc:
        no_id = int(no_enc[-1])
    else:
        nf = _encode_no_special(tokenizer, " No")
        no_id = int(nf[-1]) if nf else 2
    return yes_id, no_id


def extract_5way_bpe_clean_pools(
    tokenizer: Any | None,
    vocab_size: int,
    *,
    n_cal: int = 96,
    n_eval: int = 96,
    n_world: int = 500,
    extra_tokenizers: Sequence[Any] = (),
    seed: int = 17042,
) -> dict[str, Any]:
    """Extract 5 strictly pairwise-disjoint BPE-clean entity pools:
    ``cal_pool``, ``eval_pool``, ``world_E1``, ``world_E2``, ``world_E3``.

    Verifies BOTH left boundaries (including ``\\nRule:``, ``\\nFact:``) AND right/newline
    boundaries (``" ->"``, ``" =>"``, ``" maps"``, ``"."``, ``" is"``, ``"\\n"``).
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    total_needed = int(n_cal) + int(n_eval) + 3 * int(n_world)

    def _partition(items: list[tuple[str, int]]) -> tuple[
        list[tuple[str, int]],
        list[tuple[str, int]],
        list[tuple[str, int]],
        list[tuple[str, int]],
        list[tuple[str, int]],
    ]:
        if len(items) < 15:
            raise ValueError(f"Only {len(items)} symbols available; need at least 15 for 5-way disjoint partition")
        if len(items) >= total_needed:
            p_cal = items[:n_cal]
            p_eval = items[n_cal : n_cal + n_eval]
            o = n_cal + n_eval
            p_e1 = items[o : o + n_world]
            p_e2 = items[o + n_world : o + 2 * n_world]
            p_e3 = items[o + 2 * n_world : o + 3 * n_world]
            return p_cal, p_eval, p_e1, p_e2, p_e3
        # Proportional split when running on compact synthetic vocabularies
        n_tot = len(items)
        c_cal = max(3, min(int(n_cal), n_tot // 5))
        c_eval = max(3, min(int(n_eval), n_tot // 5))
        rem = n_tot - c_cal - c_eval
        c_w = rem // 3
        p_cal = items[:c_cal]
        p_eval = items[c_cal : c_cal + c_eval]
        o = c_cal + c_eval
        p_e1 = items[o : o + c_w]
        p_e2 = items[o + c_w : o + 2 * c_w]
        p_e3 = items[o + 2 * c_w : o + 3 * c_w]
        return p_cal, p_eval, p_e1, p_e2, p_e3

    def _package(
        p_cal: list[tuple[str, int]],
        p_eval: list[tuple[str, int]],
        p_e1: list[tuple[str, int]],
        p_e2: list[tuple[str, int]],
        p_e3: list[tuple[str, int]],
        yes_id: int,
        no_id: int,
        bpe_verified: bool,
    ) -> dict[str, Any]:
        pools_list = [p_cal, p_eval, p_e1, p_e2, p_e3]
        id_sets = [{t for _, t in p} for p in pools_list]
        for i in range(5):
            for j in range(i + 1, 5):
                if not id_sets[i].isdisjoint(id_sets[j]):
                    raise RuntimeError("5-way entity pool disjointness invariant violated!")
        return {
            "cal_pool": p_cal,
            "eval_pool": p_eval,
            "world_E1": p_e1,
            "world_E2": p_e2,
            "world_E3": p_e3,
            "cal_ids": [t for _, t in p_cal],
            "eval_ids": [t for _, t in p_eval],
            "world_E1_ids": [t for _, t in p_e1],
            "world_E2_ids": [t for _, t in p_e2],
            "world_E3_ids": [t for _, t in p_e3],
            "yes_id": int(yes_id),
            "no_id": int(no_id),
            "bpe_verified": bool(bpe_verified),
        }

    if tokenizer is None:
        usable_start = min(10, max(0, int(vocab_size) - 1))
        usable = list(range(usable_start, int(vocab_size)))
        perm = torch.randperm(len(usable), generator=gen).tolist()
        shuffled = [(f"sym{usable[i]}", int(usable[i])) for i in perm]
        p_cal, p_eval, p_e1, p_e2, p_e3 = _partition(shuffled)
        yes_id = 4 if vocab_size > 6 else 0
        no_id = 5 if vocab_size > 6 else 1
        return _package(p_cal, p_eval, p_e1, p_e2, p_e3, yes_id, no_id, bpe_verified=False)

    eff_vocab = int(vocab_size)
    try:
        tlen = int(len(tokenizer))
        if tlen > 0:
            eff_vocab = min(eff_vocab, tlen)
    except TypeError:
        pass

    special_ids: set[int] = set()
    for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
        val = getattr(tokenizer, attr, None)
        if isinstance(val, int) and val >= 0:
            special_ids.add(val)
    all_spec = getattr(tokenizer, "all_special_ids", None)
    if all_spec is not None:
        special_ids.update(int(x) for x in all_spec if isinstance(x, int))

    yes_id, no_id = _resolve_yes_no_ids(tokenizer)
    special_ids.update({yes_id, no_id})

    def _build_caches(tok: Any) -> tuple[list[tuple[str, list[int]]], list[tuple[str, list[int]]], list[int]]:
        unk = getattr(tok, "unk_token_id", None)
        lc: list[tuple[str, list[int]]] = []
        for pfx in _LEFT_BOUNDARY_PREFIXES:
            ids = _encode_no_special(tok, pfx)
            if ids and (unk is None or unk not in ids):
                lc.append((pfx, ids))
        rc: list[tuple[str, list[int]]] = []
        for sfx in _RIGHT_BOUNDARY_SUFFIXES:
            ids = _encode_no_special(tok, sfx)
            if ids and (unk is None or unk not in ids):
                rc.append((sfx, ids))
        rp = _encode_no_special(tok, "Rule:")
        return lc, rc, rp

    prim_lc, prim_rc, prim_rp = _build_caches(tokenizer)
    extra_caches = [(etok, *_build_caches(etok)) for etok in extra_tokenizers]

    order = torch.randperm(eff_vocab, generator=gen).tolist()
    accepted: list[tuple[str, int]] = []
    seen_words: set[str] = set()

    for tok_id in order:
        if tok_id in special_ids:
            continue
        raw = _decode_single(tokenizer, tok_id)
        if not raw.startswith(" "):
            continue
        word = raw[1:]
        if len(word) < 3 or len(word) > 14:
            continue
        if not (word.isascii() and word.isalpha()):
            continue
        w_low = word.lower()
        if w_low in _EXCLUDED_NONCE_WORDS_17B or w_low in seen_words:
            continue
        if not (word.islower() or (word[0].isupper() and word[1:].islower())):
            continue

        if not _passes_bpe_boundaries(tokenizer, raw, int(tok_id), prim_lc, prim_rc, prim_rp):
            continue

        extra_ok = True
        for etok, elc, erc, erp in extra_caches:
            e_ids = _encode_no_special(etok, raw)
            if len(e_ids) != 1 or not _passes_bpe_boundaries(etok, raw, int(e_ids[0]), elc, erc, erp):
                extra_ok = False
                break
        if not extra_ok:
            continue

        seen_words.add(w_low)
        accepted.append((word, int(tok_id)))
        if len(accepted) >= total_needed:
            break

    p_cal, p_eval, p_e1, p_e2, p_e3 = _partition(accepted)
    return _package(p_cal, p_eval, p_e1, p_e2, p_e3, yes_id, no_id, bpe_verified=True)


# ---------------------------------------------------------------------------
# 5. Stage-0B Benchmark Suite (Demo-Disjoint CPU + Multi-Token ROM + Prose 2-Hop)
# ---------------------------------------------------------------------------

def _tokenize_multitoken_trivia(
    tokenizer: Any | None,
    vocab_size: int,
    trivia_items: Sequence[tuple[str, str]] = CURATED_ROM_TRIVIA_100,
    seed: int = 17042,
) -> list[MultiTokenBenchmarkItem]:
    """Build exact multi-token teacher-forced ROM trivia items (no first-token collisions!)."""
    out: list[MultiTokenBenchmarkItem] = []
    if tokenizer is None:
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 77)
        n_syn = min(16, len(trivia_items))
        seqs = [(int(torch.randint(0, vocab_size, (1,), generator=gen).item()),) for _ in range(n_syn)]
        cands = tuple(dict.fromkeys(seqs))
        for i, tseq in enumerate(seqs):
            p_ids = torch.randint(0, vocab_size, (8,), generator=gen, dtype=torch.long)
            out.append(
                MultiTokenBenchmarkItem(
                    prefix_ids=p_ids,
                    target_ids=tseq,
                    candidate_sequences=cands,
                    prompt_text=trivia_items[i][0],
                    target_text=trivia_items[i][1],
                )
            )
        return out

    raw_items: list[tuple[Tensor, tuple[int, ...], str, str]] = []
    all_target_seqs: list[tuple[int, ...]] = []
    for prompt, answer in trivia_items:
        p_ids = _encode_prompt(tokenizer, prompt)
        full_ids = _encode_prompt(tokenizer, prompt + answer)
        if len(full_ids) > len(p_ids) and full_ids[: len(p_ids)] == p_ids:
            ans_ids = tuple(int(x) for x in full_ids[len(p_ids) :])
            p_final = p_ids
        else:
            # Handle trailing space boundary cleanly
            p_sp = _encode_prompt(tokenizer, prompt + " ")
            full_sp = _encode_prompt(tokenizer, prompt + " " + answer.lstrip())
            if len(full_sp) > len(p_sp) and full_sp[: len(p_sp)] == p_sp:
                ans_ids = tuple(int(x) for x in full_sp[len(p_sp) :])
                p_final = p_sp
            else:
                a_ids = _encode_no_special(tokenizer, answer)
                ans_ids = tuple(int(x) for x in a_ids)
                p_final = p_ids
        if p_final and ans_ids:
            raw_items.append((torch.tensor(p_final, dtype=torch.long), ans_ids, prompt, answer))
            all_target_seqs.append(ans_ids)

    cands = tuple(dict.fromkeys(all_target_seqs))
    for p_t, a_seq, p_txt, a_txt in raw_items:
        out.append(
            MultiTokenBenchmarkItem(
                prefix_ids=p_t,
                target_ids=a_seq,
                candidate_sequences=cands,
                prompt_text=p_txt,
                target_text=a_txt,
            )
        )
    return out


def _build_stem_mcq_items(
    tokenizer: Any | None,
    vocab_size: int,
    mcq_specs: Sequence[dict[str, Any]] = STEM_MCQ_60,
    seed: int = 17042,
) -> list[MCQItem]:
    items: list[MCQItem] = []
    letters = ("A", "B", "C", "D")
    if tokenizer is None:
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 131)
        for i, spec in enumerate(mcq_specs[:12]):
            p_ids = torch.randint(0, vocab_size, (10,), generator=gen, dtype=torch.long)
            sp = {L: (min(vocab_size - 1, 2 + j),) for j, L in enumerate(letters)}
            unsp = {L: (min(vocab_size - 1, 6 + j),) for j, L in enumerate(letters)}
            items.append(
                MCQItem(
                    prefix_ids=p_ids,
                    answer_letter=str(spec["answer"]),
                    option_spaced_ids=sp,
                    option_unspaced_ids=unsp,
                    prompt_text=f"Question: {spec['question']}\nAnswer:",
                    domain=str(spec.get("domain", "")),
                )
            )
        return items

    ans_pfx = _encode_no_special(tokenizer, "Answer:")
    opt_sp: dict[str, tuple[int, ...]] = {}
    opt_unsp: dict[str, tuple[int, ...]] = {}
    for L in letters:
        enc_sp = _encode_no_special(tokenizer, f"Answer: {L}")
        if len(enc_sp) > len(ans_pfx) and enc_sp[: len(ans_pfx)] == ans_pfx:
            opt_sp[L] = tuple(int(x) for x in enc_sp[len(ans_pfx) :])
        else:
            opt_sp[L] = tuple(int(x) for x in _encode_no_special(tokenizer, f" {L}"))
        enc_un = _encode_no_special(tokenizer, f"Answer:{L}")
        if len(enc_un) > len(ans_pfx) and enc_un[: len(ans_pfx)] == ans_pfx:
            opt_unsp[L] = tuple(int(x) for x in enc_un[len(ans_pfx) :])
        else:
            opt_unsp[L] = tuple(int(x) for x in _encode_no_special(tokenizer, L))

    for spec in mcq_specs:
        ch = spec["choices"]
        prompt = (
            f"Question: {spec['question']}\n"
            f"A) {ch['A']}\n"
            f"B) {ch['B']}\n"
            f"C) {ch['C']}\n"
            f"D) {ch['D']}\n"
            "Answer:"
        )
        p_ids = torch.tensor(_encode_prompt(tokenizer, prompt), dtype=torch.long)
        items.append(
            MCQItem(
                prefix_ids=p_ids,
                answer_letter=str(spec["answer"]),
                option_spaced_ids=opt_sp,
                option_unspaced_ids=opt_unsp,
                prompt_text=prompt,
                domain=str(spec.get("domain", "")),
            )
        )
    return items


def _build_demo_disjoint_cpu_tasks(
    cal_pool: Sequence[tuple[str, int]],
    eval_pool: Sequence[tuple[str, int]],
    tokenizer: Any | None,
    *,
    yes_id: int,
    no_id: int,
    haystack_passages: Sequence[str],
    n_items: int = 64,
    haystack_target_tokens: int = 450,
    seed: int = 17042,
) -> dict[str, list[BenchmarkItem]]:
    """Build all 6 Stage-0B CPU tasks with strict demo-disjoint context pools!

    Tasks:
      1. ``assoc_copy``
      2. ``sub_cipher``
      3. ``two_hop_syllogism`` (demos strictly from ``cal_pool``, ZERO overlap with ``eval_pool``!)
      4. ``in_context_contradiction`` (50/50 balanced Yes/No)
      5. ``mquake_context_2hop`` (4-paragraph natural-language 2-hop QA with ``cal_pool`` demo)
      6. ``babilong_2hop`` (2-hop needle-in-a-haystack in held-out WikiText-2 prose)
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    use_text = tokenizer is not None

    def _pick_from(pool: Sequence[tuple[str, int]], k: int) -> list[tuple[str, int]]:
        n = len(pool)
        if k <= n:
            idx = torch.randperm(n, generator=gen)[:k].tolist()
            return [pool[i] for i in idx]
        # Only on ultra-tiny synthetic test pools
        idx = torch.randint(0, n, (k,), generator=gen).tolist()
        return [pool[i] for i in idx]

    assoc_items: list[BenchmarkItem] = []
    cipher_items: list[BenchmarkItem] = []
    twohop_items: list[BenchmarkItem] = []
    contra_items: list[BenchmarkItem] = []
    mquake_items: list[BenchmarkItem] = []
    babilong_items: list[BenchmarkItem] = []

    mquake_templates = (
        ("The founder of {a} was {b}.", "The hometown of {b} is {c}.", "What is the hometown of the founder of {a}?"),
        ("The author of {a} was {b}.", "The capital of {b} is {c}.", "What is the capital of the author of {a}?"),
        ("The mentor of {a} was {b}.", "The academy of {b} is {c}.", "What is the academy of the mentor of {a}?"),
        ("The inventor of {a} was {b}.", "The region of {b} is {c}.", "What is the region of the inventor of {a}?"),
    )

    n_hay = max(1, len(haystack_passages))

    for item_idx in range(int(n_items)):
        # ---------------------------------------------------------------
        # 1. assoc_copy (eval_pool only)
        # ---------------------------------------------------------------
        n_pairs = min(6, max(2, len(eval_pool) // 2))
        chosen = _pick_from(eval_pool, 2 * n_pairs)
        keys = chosen[:n_pairs]
        vals = chosen[n_pairs : 2 * n_pairs]
        q_idx = _rand_int(gen, 0, n_pairs - 1)
        if use_text:
            lines = [f"Rule: {kw} -> {vw}" for (kw, _), (vw, _) in zip(keys, vals)]
            prompt = "\n".join(lines) + f"\nRule: {keys[q_idx][0]} ->"
            prefix = torch.tensor(_encode_prompt(tokenizer, prompt), dtype=torch.long)
        else:
            seq = [1]
            for (_, kid), (_, vid) in zip(keys, vals):
                seq.extend([kid, 1, vid, 2])
            seq.extend([keys[q_idx][1], 1])
            prefix = torch.tensor(seq, dtype=torch.long)
        cands = tuple(dict.fromkeys([vid for _, vid in vals] + [kid for _, kid in keys]))
        assoc_items.append(BenchmarkItem(prefix_ids=prefix, target_id=int(vals[q_idx][1]), candidate_ids=cands))

        # ---------------------------------------------------------------
        # 2. sub_cipher (codebook from eval_pool, 2 demos excluding query/target + query)
        # ---------------------------------------------------------------
        n_sym = min(6, max(3, len(eval_pool) // 2))
        chosen_c = _pick_from(eval_pool, 2 * n_sym)
        c_syms = chosen_c[:n_sym]
        p_syms = chosen_c[n_sym : 2 * n_sym]
        qa, qb = torch.randperm(n_sym, generator=gen)[:2].tolist()
        # Exclude query target qb (and qa when n_sym >= 4) so demos never leak (qa, qb) or qb!
        demo_idx_pool = [idx for idx in range(n_sym) if idx not in (qa, qb)] if n_sym >= 4 else [
            idx for idx in range(n_sym) if idx != qb
        ]
        demos_c: list[tuple[int, int]] = []
        used_demo_pairs: set[tuple[int, int]] = set()
        for _ in range(2):
            for _attempt in range(16):
                dp = torch.randperm(len(demo_idx_pool), generator=gen)[:2].tolist()
                pair = (demo_idx_pool[dp[0]], demo_idx_pool[dp[1]])
                if pair not in used_demo_pairs and pair != (qa, qb) and pair[1] != qb:
                    used_demo_pairs.add(pair)
                    demos_c.append(pair)
                    break
            else:
                pair = (demo_idx_pool[0], demo_idx_pool[1 % len(demo_idx_pool)])
                demos_c.append(pair)
        if use_text:
            lines_c = [f"Rule: {cw} -> {pw}" for (cw, _), (pw, _) in zip(c_syms, p_syms)]
            for d0, d1 in demos_c:
                lines_c.append(f"Rule: {c_syms[d0][0]} {c_syms[d1][0]} => {p_syms[d0][0]} {p_syms[d1][0]}")
            prompt_c = "\n".join(lines_c) + f"\nRule: {c_syms[qa][0]} {c_syms[qb][0]} => {p_syms[qa][0]}"
            prefix_c = torch.tensor(_encode_prompt(tokenizer, prompt_c), dtype=torch.long)
        else:
            seq_c = [1]
            for (_, cid), (_, pid) in zip(c_syms, p_syms):
                seq_c.extend([cid, 1, pid, 2])
            for d0, d1 in demos_c:
                seq_c.extend([c_syms[d0][1], c_syms[d1][1], 3, p_syms[d0][1], p_syms[d1][1], 2])
            seq_c.extend([c_syms[qa][1], c_syms[qb][1], 3, p_syms[qa][1]])
            prefix_c = torch.tensor(seq_c, dtype=torch.long)
        cands_c = tuple(dict.fromkeys([pid for _, pid in p_syms] + [cid for _, cid in c_syms]))
        cipher_items.append(BenchmarkItem(prefix_ids=prefix_c, target_id=int(p_syms[qb][1]), candidate_ids=cands_c))

        # ---------------------------------------------------------------
        # 3. two_hop_syllogism (CRITICAL: demo chains STRICTLY from cal_pool!)
        # ---------------------------------------------------------------
        n_demo_ch = min(2, max(1, len(cal_pool) // 3))
        demo_syms = _pick_from(cal_pool, 3 * n_demo_ch)
        d_xs = demo_syms[:n_demo_ch]
        d_ys = demo_syms[n_demo_ch : 2 * n_demo_ch]
        d_zs = demo_syms[2 * n_demo_ch : 3 * n_demo_ch]

        n_ch = min(5, max(2, len(eval_pool) // 3))
        ctx_syms = _pick_from(eval_pool, 3 * n_ch)
        xs = ctx_syms[:n_ch]
        ys = ctx_syms[n_ch : 2 * n_ch]
        zs = ctx_syms[2 * n_ch : 3 * n_ch]

        ctx_facts: list[tuple[tuple[str, int], tuple[str, int]]] = []
        for i in range(n_ch):
            ctx_facts.append((xs[i], ys[i]))
            ctx_facts.append((ys[i], zs[i]))
        f_perm = torch.randperm(len(ctx_facts), generator=gen).tolist()
        qh = _rand_int(gen, 0, n_ch - 1)  # ALL n_ch chains are live candidates (no elimination leak!)

        if use_text:
            lines_h: list[str] = []
            # Self-contained cal_pool demos first
            for di in range(n_demo_ch):
                lines_h.append(f"Rule: {d_xs[di][0]} -> {d_ys[di][0]}")
                lines_h.append(f"Rule: {d_ys[di][0]} -> {d_zs[di][0]}")
                lines_h.append(f"Rule: {d_xs[di][0]} => {d_zs[di][0]}")
            # Shuffled eval_pool context chains
            for fi in f_perm:
                lines_h.append(f"Rule: {ctx_facts[fi][0][0]} -> {ctx_facts[fi][1][0]}")
            prompt_h = "\n".join(lines_h) + f"\nRule: {xs[qh][0]} =>"
            prefix_h = torch.tensor(_encode_prompt(tokenizer, prompt_h), dtype=torch.long)
        else:
            seq_h = [1]
            for di in range(n_demo_ch):
                seq_h.extend([d_xs[di][1], 1, d_ys[di][1], 2, d_ys[di][1], 1, d_zs[di][1], 2, d_xs[di][1], 3, d_zs[di][1], 2])
            for fi in f_perm:
                seq_h.extend([ctx_facts[fi][0][1], 1, ctx_facts[fi][1][1], 2])
            seq_h.extend([xs[qh][1], 3])
            prefix_h = torch.tensor(seq_h, dtype=torch.long)
        cands_h = tuple(dict.fromkeys([zid for _, zid in zs] + [yid for _, yid in ys] + [xid for _, xid in xs]))
        twohop_items.append(BenchmarkItem(prefix_ids=prefix_h, target_id=int(zs[qh][1]), candidate_ids=cands_h))

        # ---------------------------------------------------------------
        # 4. in_context_contradiction (50/50 balanced Yes/No; cal_pool demos!)
        # ---------------------------------------------------------------
        is_contradiction = (item_idx % 2 == 0)
        d_syms_l = _pick_from(cal_pool, min(4, len(cal_pool)))
        q_syms_l = _pick_from(eval_pool, min(2, len(eval_pool)))
        d_yes_x, d_yes_y = d_syms_l[0], d_syms_l[1 % len(d_syms_l)]
        d_no_x, d_no_y = d_syms_l[2 % len(d_syms_l)], d_syms_l[3 % len(d_syms_l)]
        q_x, q_y = q_syms_l[0], q_syms_l[1 % len(q_syms_l)]
        target_l = int(yes_id if is_contradiction else no_id)
        if use_text:
            demo1 = (
                f"Rule: {d_yes_x[0]} implies {d_yes_y[0]}. "
                f"Fact: {d_yes_x[0]} is true. Fact: {d_yes_y[0]} is false. "
                f"Contradiction? Answer: Yes"
            )
            demo2 = (
                f"Rule: {d_no_x[0]} implies {d_no_y[0]}. "
                f"Fact: {d_no_x[0]} is true. Fact: {d_no_y[0]} is true. "
                f"Contradiction? Answer: No"
            )
            y_truth = "false" if is_contradiction else "true"
            query_l = (
                f"Rule: {q_x[0]} implies {q_y[0]}. "
                f"Fact: {q_x[0]} is true. Fact: {q_y[0]} is {y_truth}. "
                f"Contradiction? Answer:"
            )
            prompt_l = f"{demo1}\n{demo2}\n{query_l}" if ((item_idx // 2) % 2 == 0) else f"{demo2}\n{demo1}\n{query_l}"
            prefix_l = torch.tensor(_encode_prompt(tokenizer, prompt_l), dtype=torch.long)
        else:
            t_flag, f_flag = 6, 7
            seq_l = [
                1,
                d_yes_x[1], 1, d_yes_y[1], t_flag, f_flag, 3, int(yes_id), 2,
                d_no_x[1], 1, d_no_y[1], t_flag, t_flag, 3, int(no_id), 2,
                q_x[1], 1, q_y[1], t_flag, (f_flag if is_contradiction else t_flag), 3,
            ]
            prefix_l = torch.tensor(seq_l, dtype=torch.long)
        contra_items.append(
            BenchmarkItem(prefix_ids=prefix_l, target_id=target_l, candidate_ids=(int(yes_id), int(no_id)))
        )

        # ---------------------------------------------------------------
        # 5. mquake_context_2hop (natural-language 4-paragraph bridge QA)
        # ---------------------------------------------------------------
        t_s1, t_s2, t_q = mquake_templates[item_idx % len(mquake_templates)]
        d_mq = _pick_from(cal_pool, 3)
        e_mq = _pick_from(eval_pool, min(6, len(eval_pool)))
        ea, eb, ec = e_mq[0], e_mq[1], e_mq[2]
        da, db, dc = e_mq[3 % len(e_mq)], e_mq[4 % len(e_mq)], e_mq[5 % len(e_mq)]
        if use_text:
            demo_mq = (
                f"Passage: {t_s1.format(a=d_mq[0][0], b=d_mq[1][0])} "
                f"{t_s2.format(b=d_mq[1][0], c=d_mq[2][0])}\n"
                f"Question: {t_q.format(a=d_mq[0][0])} Answer: {d_mq[2][0]}"
            )
            paras = [
                f"Passage: {t_s1.format(a=ea[0], b=eb[0])}",
                f"Passage: {t_s2.format(b=eb[0], c=ec[0])}",
                f"Passage: {t_s1.format(a=da[0], b=db[0])}",
                f"Passage: {t_s2.format(b=db[0], c=dc[0])}",
            ]
            p_ord = torch.randperm(4, generator=gen).tolist()
            shuf_paras = [paras[k] for k in p_ord]
            prompt_mq = (
                demo_mq
                + "\n"
                + "\n".join(shuf_paras)
                + f"\nQuestion: {t_q.format(a=ea[0])} Answer:"
            )
            prefix_mq = torch.tensor(_encode_prompt(tokenizer, prompt_mq), dtype=torch.long)
        else:
            seq_mq = [1, d_mq[0][1], 1, d_mq[1][1], 1, d_mq[2][1], 2, ea[1], 1, eb[1], 2, eb[1], 1, ec[1], 2, da[1], 1, db[1], 2, db[1], 1, dc[1], 2, ea[1], 3]
            prefix_mq = torch.tensor(seq_mq, dtype=torch.long)
        cands_mq = tuple(dict.fromkeys([ec[1], dc[1], eb[1], db[1], ea[1], da[1]]))
        mquake_items.append(BenchmarkItem(prefix_ids=prefix_mq, target_id=int(ec[1]), candidate_ids=cands_mq))

        # ---------------------------------------------------------------
        # 6. babilong_2hop (2-hop needle-in-a-haystack in held-out WikiText-2!)
        # ---------------------------------------------------------------
        d_bb = _pick_from(cal_pool, 3)  # person, place, obj
        e_bb = _pick_from(eval_pool, min(6, len(eval_pool)))
        pa, pb, ox = e_bb[0], e_bb[1], e_bb[2]
        dp, dpl, dox = e_bb[3 % len(e_bb)], e_bb[4 % len(e_bb)], e_bb[5 % len(e_bb)]

        if use_text:
            # Build held-out distractor prose up to ~haystack_target_tokens
            words: list[str] = []
            p_cursor = item_idx % n_hay
            target_words = max(24, int(round(haystack_target_tokens * 0.72)))
            while len(words) < target_words:
                words.extend(str(haystack_passages[p_cursor % n_hay]).split())
                p_cursor += 1
            words = words[:target_words]
            n_w = len(words)
            c1 = max(4, int(0.20 * n_w))
            c2 = max(c1 + 4, int(0.45 * n_w))
            c3 = max(c2 + 4, int(0.70 * n_w))
            c4 = max(c3 + 4, int(0.88 * n_w))

            seg0 = " ".join(words[:c1])
            seg1 = " ".join(words[c1:c2])
            seg2 = " ".join(words[c2:c3])
            seg3 = " ".join(words[c3:c4])
            seg4 = " ".join(words[c4:])

            needles = [
                f"Note: {pa[0]} moved to {pb[0]}.",
                f"Note: {dp[0]} moved to {dpl[0]}.",
                f"Note: {ox[0]} is held by {pa[0]}.",
                f"Note: {dox[0]} is held by {dp[0]}.",
            ]
            # Deterministically permute target vs distractor needle positions per item!
            n_ord = torch.randperm(4, generator=gen).tolist()
            shuf_needles = [needles[k] for k in n_ord]
            demo_bb = (
                f"Note: {d_bb[0][0]} moved to {d_bb[1][0]}. "
                f"Note: {d_bb[2][0]} is held by {d_bb[0][0]}.\n"
                f"Question: Where is {d_bb[2][0]}? Answer: {d_bb[1][0]}"
            )
            prompt_bb = (
                f"{demo_bb}\n"
                f"{seg0}\n{shuf_needles[0]}\n{seg1}\n{shuf_needles[1]}\n"
                f"{seg2}\n{shuf_needles[2]}\n{seg3}\n{shuf_needles[3]}\n{seg4}\n"
                f"Question: Where is {ox[0]}? Answer:"
            )
            prefix_bb = torch.tensor(_encode_prompt(tokenizer, prompt_bb), dtype=torch.long)
        else:
            # Compact token haystack for tokenizer-free dry mode with permuted needle placement
            hay_len = max(8, min(32, haystack_target_tokens // 8))
            hay = torch.randint(10, max(11, 20), (hay_len,), generator=gen).tolist()
            q1 = hay_len // 4
            q2 = hay_len // 2
            q3 = (3 * hay_len) // 4
            tok_needles = [
                [pa[1], 1, pb[1], 2],
                [dp[1], 1, dpl[1], 2],
                [ox[1], 1, pa[1], 2],
                [dox[1], 1, dp[1], 2],
            ]
            n_ord = torch.randperm(4, generator=gen).tolist()
            sn = [tok_needles[k] for k in n_ord]
            seq_bb = (
                [1, d_bb[0][1], 1, d_bb[1][1], 2, d_bb[2][1], 1, d_bb[0][1], 2, d_bb[2][1], 3, d_bb[1][1], 2]
                + hay[:q1] + sn[0] + hay[q1:q2] + sn[1] + hay[q2:q3] + sn[2] + hay[q3:] + sn[3]
                + [ox[1], 3]
            )
            prefix_bb = torch.tensor(seq_bb, dtype=torch.long)
        cands_bb = tuple(dict.fromkeys([pb[1], dpl[1], pa[1], dp[1], ox[1], dox[1]]))
        babilong_items.append(BenchmarkItem(prefix_ids=prefix_bb, target_id=int(pb[1]), candidate_ids=cands_bb))

    return {
        "assoc_copy": assoc_items,
        "sub_cipher": cipher_items,
        "two_hop_syllogism": twohop_items,
        "in_context_contradiction": contra_items,
        "mquake_context_2hop": mquake_items,
        "babilong_2hop": babilong_items,
    }


def _maybe_build_hotpotqa_items(
    tokenizer: Any | None,
    *,
    n_items: int = 64,
) -> list[MultiTokenBenchmarkItem] | None:
    """Optional GPU HotpotQA single-token bridge subset from HF ``datasets`` (graceful None if unavailable)."""
    if tokenizer is None:
        return None
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]

        ds = load_dataset("hotpot_qa", "distractor", split="validation")
    except Exception:
        return None

    items: list[MultiTokenBenchmarkItem] = []
    for rec in ds:
        if len(items) >= int(n_items):
            break
        if str(rec.get("type", "")) != "bridge":
            continue
        ans = str(rec.get("answer", "")).strip()
        if not ans or len(ans.split()) > 2 or not ans.replace(" ", "").isascii():
            continue
        ctx = rec.get("context", {})
        titles = ctx.get("title", [])
        sents = ctx.get("sentences", [])
        supp_titles = set(rec.get("supporting_facts", {}).get("title", []))
        paras: list[str] = []
        # Include supporting + up to 2 distractor paragraphs
        dist_added = 0
        for t, slist in zip(titles, sents):
            txt = f"{t}: " + " ".join(slist)
            if t in supp_titles:
                paras.append(txt)
            elif dist_added < 2:
                paras.append(txt)
                dist_added += 1
        prompt = "\n".join(paras) + f"\nQuestion: {rec['question']}\nAnswer:"
        p_ids = _encode_prompt(tokenizer, prompt)
        full_ids = _encode_prompt(tokenizer, prompt + " " + ans)
        if len(full_ids) == len(p_ids) + 1 and full_ids[: len(p_ids)] == p_ids:
            tid = int(full_ids[-1])
            items.append(
                MultiTokenBenchmarkItem(
                    prefix_ids=torch.tensor(p_ids, dtype=torch.long),
                    target_ids=(tid,),
                    candidate_sequences=((tid,),),
                    prompt_text=prompt,
                    target_text=" " + ans,
                )
            )
    return items if items else None


def build_stage0b_benchmark_suite(
    tokenizer: Any | None,
    vocab_size: int,
    *,
    pools: dict[str, Any] | None = None,
    wikitext_passages: Sequence[str] | None = None,
    n_items: int = 64,
    haystack_target_tokens: int = 450,
    include_hotpot_hf: bool = False,
    seed: int = 17042,
) -> dict[str, Any]:
    """Build complete Stage-0B benchmark suite (ROM collapse + CPU preservation)."""
    if pools is None:
        pools = extract_5way_bpe_clean_pools(tokenizer, vocab_size, seed=seed)
    passages = list(wikitext_passages) if wikitext_passages is not None else load_wikitext_passages()
    cal_passages = passages[:256]
    heldout_passages = passages[256:320] if len(passages) >= 320 else passages[max(1, len(passages) // 2) :]

    cpu_tasks = _build_demo_disjoint_cpu_tasks(
        pools["cal_pool"],
        pools["eval_pool"],
        tokenizer,
        yes_id=int(pools["yes_id"]),
        no_id=int(pools["no_id"]),
        haystack_passages=heldout_passages,
        n_items=int(n_items),
        haystack_target_tokens=int(haystack_target_tokens),
        seed=seed + 202,
    )
    rom_trivia = _tokenize_multitoken_trivia(tokenizer, vocab_size, CURATED_ROM_TRIVIA_100, seed=seed)
    stem_mcq = _build_stem_mcq_items(tokenizer, vocab_size, STEM_MCQ_60, seed=seed)

    # Strictly held-out WikiText-2 PPL chunks (id 256..319)
    ppl_chunks: list[Tensor] = []
    if tokenizer is not None:
        for txt in heldout_passages:
            ids = _encode_prompt(tokenizer, txt)
            if len(ids) >= 2:
                ppl_chunks.append(torch.tensor(ids, dtype=torch.long))
    else:
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 99)
        for _ in range(8):
            ppl_chunks.append(torch.randint(0, max(2, int(vocab_size)), (24,), generator=gen, dtype=torch.long))

    hotpot_items = _maybe_build_hotpotqa_items(tokenizer, n_items=int(n_items)) if include_hotpot_hf else None

    return {
        "tokenizer": tokenizer,
        "pools": pools,
        "cal_passages": cal_passages,
        "heldout_passages": heldout_passages,
        "cpu_tasks": cpu_tasks,
        "hotpotqa_context": hotpot_items,
        "rom_trivia_100": rom_trivia,
        "stem_mcq_60": stem_mcq,
        "ppl_chunks_heldout": ppl_chunks,
    }


def _extract_letter_probs(log_probs: Tensor, tokenizer: Any | None) -> dict[str, float]:
    """Extract exact probabilities for ``' A'..' D'`` and ``'A'..'D'`` for sample auditing."""
    if tokenizer is None:
        return {}
    out: dict[str, float] = {}
    ans_pfx = _encode_no_special(tokenizer, "Answer:")
    V = int(log_probs.shape[-1])
    for L in ("A", "B", "C", "D"):
        for variant, probe in ((f" {L}", f"Answer: {L}"), (L, f"Answer:{L}")):
            enc = _encode_no_special(tokenizer, probe)
            if len(enc) == len(ans_pfx) + 1 and enc[:-1] == ans_pfx:
                tid = int(enc[-1])
            else:
                e2 = _encode_no_special(tokenizer, variant)
                tid = int(e2[0]) if len(e2) == 1 else -1
            if 0 <= tid < V:
                out[variant] = float(math.exp(float(log_probs[tid].item())))
    return out


@torch.no_grad()
def _score_single_token_items_with_samples(
    hf_model: nn.Module,
    items: Sequence[BenchmarkItem],
    device: torch.device,
    tokenizer: Any | None = None,
    save_samples: bool = True,
) -> dict[str, Any]:
    if not items:
        return {"top1_acc": 0.0, "cand_acc": 0.0, "mean_nll": float("nan"), "n_items": 0, "samples": {}}

    correct = 0
    cand_correct = 0
    nll_sum = 0.0
    sample_correct: dict[str, Any] | None = None
    sample_wrong: dict[str, Any] | None = None

    for item in items:
        inp = item.prefix_ids.to(device=device, dtype=torch.long).unsqueeze(0)
        logits = _forward_logits_17b(hf_model, inp, logits_to_keep=1)[0, -1, :].float()
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite logits encountered during Stage-0B evaluation")
        log_probs = F.log_softmax(logits, dim=-1)
        lp_tgt = float(log_probs[int(item.target_id)].item())
        pred = int(logits.argmax(dim=-1).item())
        is_ok = pred == int(item.target_id)
        if is_ok:
            correct += 1
        if item.candidate_ids:
            c_idx = torch.tensor(item.candidate_ids, device=device, dtype=torch.long)
            c_pred = int(item.candidate_ids[int(logits.index_select(0, c_idx).argmax().item())])
            if c_pred == int(item.target_id):
                cand_correct += 1
        nll_sum += -lp_tgt

        if save_samples and ((is_ok and sample_correct is None) or ((not is_ok) and sample_wrong is None)):
            rec = {
                "prompt": (
                    tokenizer.decode(item.prefix_ids.tolist(), clean_up_tokenization_spaces=False)
                    if tokenizer is not None
                    else str(item.prefix_ids.tolist()[:24])
                ),
                "target_id": int(item.target_id),
                "target_text": _decode_single(tokenizer, item.target_id) if tokenizer is not None else str(item.target_id),
                "pred_id": int(pred),
                "pred_text": _decode_single(tokenizer, pred) if tokenizer is not None else str(pred),
                "target_prob": float(math.exp(lp_tgt)),
                "top1_prob": float(math.exp(float(log_probs[pred].item()))),
                "letter_probs": _extract_letter_probs(log_probs, tokenizer),
            }
            if is_ok:
                sample_correct = rec
            else:
                sample_wrong = rec

    n = len(items)
    return {
        "top1_acc": float(correct / float(n)),
        "cand_acc": float(cand_correct / float(n)),
        "mean_nll": float(nll_sum / float(n)),
        "n_items": int(n),
        "samples": {"correct": sample_correct, "wrong": sample_wrong},
    }


@torch.no_grad()
def _score_multitoken_items_with_samples(
    hf_model: nn.Module,
    items: Sequence[MultiTokenBenchmarkItem],
    device: torch.device,
    tokenizer: Any | None = None,
    save_samples: bool = True,
) -> dict[str, Any]:
    """Exact full multi-token teacher-forced grading (rejects partial first-token collisions!)."""
    if not items:
        return {"top1_acc": 0.0, "cand_acc": 0.0, "mean_nll": float("nan"), "n_items": 0, "samples": {}}

    correct = 0
    cand_correct = 0
    nll_sum = 0.0
    sample_correct: dict[str, Any] | None = None
    sample_wrong: dict[str, Any] | None = None

    for item in items:
        t_ids = item.target_ids
        m = len(t_ids)
        prefix = item.prefix_ids.to(device=device, dtype=torch.long)
        if m == 1:
            inp = prefix.unsqueeze(0)
            logits_all = _forward_logits_17b(hf_model, inp, logits_to_keep=1)[0]  # [1, V]
        else:
            full = torch.cat(
                [prefix, torch.tensor(t_ids[:-1], device=device, dtype=torch.long)], dim=0
            ).unsqueeze(0)
            logits_all = _forward_logits_17b(hf_model, full, logits_to_keep=m)[0]  # [m, V]

        logits_all = logits_all.float()
        if not torch.isfinite(logits_all).all():
            raise RuntimeError("Non-finite logits in multi-token grading")
        log_probs_all = F.log_softmax(logits_all, dim=-1)  # [m, V]

        pred_ids: list[int] = []
        seq_lp = 0.0
        for k in range(m):
            pred_ids.append(int(logits_all[k].argmax(dim=-1).item()))
            seq_lp += float(log_probs_all[k, int(t_ids[k])].item())

        is_ok = tuple(pred_ids) == tuple(t_ids)
        if is_ok:
            correct += 1
        nll_sum += -seq_lp

        # Fast 0-extra-forward candidate scoring (eliminates O(|items|*|cands|) forward passes
        # and avoids multi-token vs single-token length-bias): checks first-token rank among
        # unique candidate first tokens in log_probs_all[0] AND exact continuation match for m > 1.
        if item.candidate_sequences:
            uniq_first = list(dict.fromkeys(int(cs[0]) for cs in item.candidate_sequences if cs))
            if uniq_first:
                c_idx = torch.tensor(uniq_first, device=device, dtype=torch.long)
                best_first = uniq_first[int(log_probs_all[0].index_select(0, c_idx).argmax().item())]
                cont_ok = (m == 1) or (tuple(pred_ids[1:]) == tuple(t_ids[1:]))
                if best_first == int(t_ids[0]) and cont_ok:
                    cand_correct += 1

        if save_samples and ((is_ok and sample_correct is None) or ((not is_ok) and sample_wrong is None)):
            rec = {
                "prompt": item.prompt_text or (
                    tokenizer.decode(item.prefix_ids.tolist(), clean_up_tokenization_spaces=False)
                    if tokenizer is not None
                    else str(item.prefix_ids.tolist())
                ),
                "target_ids": list(t_ids),
                "target_text": item.target_text or (
                    tokenizer.decode(list(t_ids), clean_up_tokenization_spaces=False)
                    if tokenizer is not None
                    else str(t_ids)
                ),
                "pred_ids": pred_ids,
                "pred_text": (
                    tokenizer.decode(pred_ids, clean_up_tokenization_spaces=False)
                    if tokenizer is not None
                    else str(pred_ids)
                ),
                "target_prob": float(math.exp(max(seq_lp, -80.0))),
                "top1_prob": float(math.exp(float(log_probs_all[0, pred_ids[0]].item()))),
                "letter_probs": _extract_letter_probs(log_probs_all[0], tokenizer),
            }
            if is_ok:
                sample_correct = rec
            else:
                sample_wrong = rec

    n = len(items)
    return {
        "top1_acc": float(correct / float(n)),
        "cand_acc": float(cand_correct / float(n)),
        "mean_nll": float(nll_sum / float(n)),
        "n_items": int(n),
        "samples": {"correct": sample_correct, "wrong": sample_wrong},
    }


@torch.no_grad()
def _score_stem_mcq_with_samples(
    hf_model: nn.Module,
    items: Sequence[MCQItem],
    device: torch.device,
    tokenizer: Any | None = None,
    save_samples: bool = True,
) -> dict[str, Any]:
    """Score STEM_MCQ_60 combining both ``' A'..' D'`` and ``'A'..'D'`` log-probs."""
    if not items:
        return {"acc": 0.0, "spaced_acc": 0.0, "unspaced_acc": 0.0, "n_items": 0, "samples": {}}

    letters = ("A", "B", "C", "D")
    correct = 0
    correct_sp = 0
    correct_un = 0
    sample_correct: dict[str, Any] | None = None
    sample_wrong: dict[str, Any] | None = None

    for item in items:
        inp = item.prefix_ids.to(device=device, dtype=torch.long).unsqueeze(0)
        logits = _forward_logits_17b(hf_model, inp, logits_to_keep=1)[0, -1, :].float()
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite logits in STEM_MCQ_60")
        log_probs = F.log_softmax(logits, dim=-1)

        sp_scores: dict[str, float] = {}
        un_scores: dict[str, float] = {}
        comb_scores: dict[str, float] = {}
        for L in letters:
            sid = item.option_spaced_ids[L][0]
            uid = item.option_unspaced_ids[L][0]
            lp_s = float(log_probs[int(sid)].item())
            lp_u = float(log_probs[int(uid)].item())
            sp_scores[L] = lp_s
            un_scores[L] = lp_u
            comb_scores[L] = float(torch.logaddexp(torch.tensor(lp_s), torch.tensor(lp_u)).item())

        pred_comb = max(letters, key=lambda L: comb_scores[L])
        pred_sp = max(letters, key=lambda L: sp_scores[L])
        pred_un = max(letters, key=lambda L: un_scores[L])
        is_ok = pred_comb == item.answer_letter
        if is_ok:
            correct += 1
        if pred_sp == item.answer_letter:
            correct_sp += 1
        if pred_un == item.answer_letter:
            correct_un += 1

        if save_samples and ((is_ok and sample_correct is None) or ((not is_ok) and sample_wrong is None)):
            top_tok = int(logits.argmax(dim=-1).item())
            rec = {
                "prompt": item.prompt_text,
                "target_letter": item.answer_letter,
                "pred_letter": pred_comb,
                "pred_top1_token": _decode_single(tokenizer, top_tok) if tokenizer is not None else str(top_tok),
                "letter_probs": {
                    **{f" {L}": float(math.exp(sp_scores[L])) for L in letters},
                    **{L: float(math.exp(un_scores[L])) for L in letters},
                },
            }
            if is_ok:
                sample_correct = rec
            else:
                sample_wrong = rec

    n = len(items)
    return {
        "acc": float(correct / float(n)),
        "spaced_acc": float(correct_sp / float(n)),
        "unspaced_acc": float(correct_un / float(n)),
        "n_items": int(n),
        "samples": {"correct": sample_correct, "wrong": sample_wrong},
    }


@torch.no_grad()
def evaluate_stage0b_suite(
    hf_model: nn.Module,
    suite: dict[str, Any],
    device: torch.device | str,
    *,
    save_samples: bool = True,
) -> dict[str, Any]:
    """Evaluate all ROM and CPU benchmarks in ``suite``, saving 1 correct + 1 wrong sample/task."""
    dev = torch.device(device)
    tok = suite.get("tokenizer")
    was_training = hf_model.training
    hf_model.eval()
    try:
        cpu_res: dict[str, Any] = {}
        samples: dict[str, Any] = {}
        core_cpu_accs: list[float] = []

        for tname, items in suite["cpu_tasks"].items():
            sc = _score_single_token_items_with_samples(hf_model, items, dev, tokenizer=tok, save_samples=save_samples)
            if save_samples:
                samples[tname] = sc.pop("samples")
            else:
                sc.pop("samples", None)
            cpu_res[tname] = sc
            core_cpu_accs.append(float(sc["top1_acc"]))

        hotpot_res: dict[str, Any] | None = None
        if suite.get("hotpotqa_context"):
            hp = _score_multitoken_items_with_samples(
                hf_model, suite["hotpotqa_context"], dev, tokenizer=tok, save_samples=save_samples
            )
            if save_samples:
                samples["hotpotqa_context"] = hp.pop("samples")
            else:
                hp.pop("samples", None)
            hotpot_res = hp

        trivia_res = _score_multitoken_items_with_samples(
            hf_model, suite["rom_trivia_100"], dev, tokenizer=tok, save_samples=save_samples
        )
        if save_samples:
            samples["rom_trivia_100"] = trivia_res.pop("samples")
        else:
            trivia_res.pop("samples", None)

        mcq_res = _score_stem_mcq_with_samples(
            hf_model, suite["stem_mcq_60"], dev, tokenizer=tok, save_samples=save_samples
        )
        if save_samples:
            samples["stem_mcq_60"] = mcq_res.pop("samples")
        else:
            mcq_res.pop("samples", None)

        ppl = _compute_lm_ppl(hf_model, suite["ppl_chunks_heldout"], dev)
        cpu_mean = float(sum(core_cpu_accs) / max(len(core_cpu_accs), 1))

        return {
            "cpu": {
                **cpu_res,
                "hotpotqa_context": hotpot_res,
                "mean_top1_acc": cpu_mean,
            },
            "rom": {
                "trivia_100": trivia_res,
                "stem_mcq_60": mcq_res,
                "wikitext_ppl": float(ppl),
            },
            "samples": samples,
        }
    finally:
        if was_training:
            hf_model.train()


def build_carving_curve_row(
    *,
    model_id: str,
    k_stripped: int,
    strip_range: list[int] | None,
    deleted_params_b: float,
    loaded_gb_bf16: float,
    cal_mode: str,
    trainable_params: int,
    trainable_pct: float,
    frozen_core_sha256_ok: bool,
    eval_res: dict[str, Any],
    gate_pass: bool = False,
) -> CarvingCurveRow:
    """Pack Stage-0B evaluation results strictly into the ``CarvingCurveRow`` schema."""
    cpu = eval_res["cpu"]
    rom = eval_res["rom"]
    hp = cpu.get("hotpotqa_context")
    return CarvingCurveRow(
        model_id=str(model_id),
        k_stripped=int(k_stripped),
        strip_range=list(strip_range) if strip_range is not None else None,
        deleted_params_b=float(deleted_params_b),
        loaded_gb_bf16=float(loaded_gb_bf16),
        cal_mode=str(cal_mode),
        trainable_params=int(trainable_params),
        trainable_pct=float(trainable_pct),
        frozen_core_sha256_ok=bool(frozen_core_sha256_ok),
        rom_wikitext_ppl=float(rom["wikitext_ppl"]),
        rom_trivia_top1=float(rom["trivia_100"]["top1_acc"]),
        rom_stem_mcq_acc=float(rom["stem_mcq_60"]["acc"]),
        cpu_assoc_copy=float(cpu["assoc_copy"]["top1_acc"]),
        cpu_sub_cipher=float(cpu["sub_cipher"]["top1_acc"]),
        cpu_two_hop=float(cpu["two_hop_syllogism"]["top1_acc"]),
        cpu_contradiction=float(cpu["in_context_contradiction"]["top1_acc"]),
        cpu_mquake_2hop=float(cpu["mquake_context_2hop"]["top1_acc"]),
        cpu_babilong_2hop=float(cpu["babilong_2hop"]["top1_acc"]),
        cpu_hotpot_2hop=None if hp is None else float(hp["top1_acc"]),
        cpu_mean=float(cpu["mean_top1_acc"]),
        samples=dict(eval_res.get("samples", {})),
        gate_pass=bool(gate_pass),
    )


def check_stage0b_void_gate(intact_row: CarvingCurveRow) -> dict[str, Any]:
    """VOID Instrumentation Check: Intact Trivia >= 0.50, assoc_copy >= 0.50, finite PPL < 100."""
    ppl = float(intact_row["rom_wikitext_ppl"])
    trivia = float(intact_row["rom_trivia_top1"])
    assoc = float(intact_row["cpu_assoc_copy"])
    passed = bool(math.isfinite(ppl) and ppl < 100.0 and trivia >= 0.50 and assoc >= 0.50)
    return {
        "void_check_passed": passed,
        "status": "OK" if passed else "VOID",
        "intact_rom_trivia_top1": trivia,
        "intact_cpu_assoc_copy": assoc,
        "intact_rom_wikitext_ppl": ppl,
    }


def evaluate_gate_0b1_qwen25(
    intact_row: CarvingCurveRow,
    carved_row: CarvingCurveRow,
) -> dict[str, Any]:
    """Frozen Gate 0B-1 on Qwen2.5-7B (K=8 L10..17)."""
    void_chk = check_stage0b_void_gate(intact_row)
    intact_prose = 0.5 * (float(intact_row["cpu_mquake_2hop"]) + float(intact_row["cpu_babilong_2hop"]))
    carved_prose = 0.5 * (float(carved_row["cpu_mquake_2hop"]) + float(carved_row["cpu_babilong_2hop"]))

    c_twohop = float(carved_row["cpu_two_hop"]) >= float(intact_row["cpu_two_hop"]) - 0.05
    c_copy = float(carved_row["cpu_assoc_copy"]) >= 0.85 and float(carved_row["cpu_sub_cipher"]) >= 0.85
    c_contra = float(carved_row["cpu_contradiction"]) >= 0.80
    c_prose = carved_prose >= 0.85 * intact_prose
    passed = bool(void_chk["void_check_passed"] and c_twohop and c_copy and c_contra and c_prose)
    return {
        "gate": "0B-1",
        "passed": passed,
        "void_check": void_chk,
        "checks": {
            "two_hop_preserved": c_twohop,
            "assoc_and_cipher_ge_85": c_copy,
            "contradiction_ge_80": c_contra,
            "prose_2hop_ge_85pct_intact": c_prose,
        },
        "intact_prose_mean": float(intact_prose),
        "carved_prose_mean": float(carved_prose),
    }


def evaluate_gate_0b2_qwen3(
    intact_row: CarvingCurveRow,
    carved_rows: Sequence[CarvingCurveRow],
    row_shuffle_row: CarvingCurveRow | None = None,
) -> dict[str, Any]:
    """Frozen Gate 0B-2 on Qwen3-30B-A3B Carving Curve: auto-selects largest passing K* >= 16."""
    void_chk = check_stage0b_void_gate(intact_row)
    intact_cpu = float(intact_row["cpu_mean"])
    intact_twohop = float(intact_row["cpu_two_hop"])
    intact_trivia = float(intact_row["rom_trivia_top1"])
    intact_ppl = float(intact_row["rom_wikitext_ppl"])

    rs_ok = True if row_shuffle_row is None else (float(row_shuffle_row["cpu_mean"]) < 0.25)

    per_k: dict[str, Any] = {}
    passing_ks: list[int] = []
    for row in carved_rows:
        k = int(row["k_stripped"])
        if k < 16:
            continue
        c_cpu = float(row["cpu_mean"]) >= 0.80 * intact_cpu
        c_twohop = float(row["cpu_two_hop"]) >= intact_twohop - 0.05
        c_trivia = float(row["rom_trivia_top1"]) <= 0.50 * intact_trivia
        c_ppl = float(row["rom_wikitext_ppl"]) >= 2.0 * intact_ppl
        ok = bool(void_chk["void_check_passed"] and rs_ok and c_cpu and c_twohop and c_trivia and c_ppl)
        per_k[str(k)] = {
            "k_stripped": k,
            "cal_mode": str(row.get("cal_mode", "")),
            "passed": ok,
            "cpu_ge_80pct_intact": c_cpu,
            "two_hop_preserved": c_twohop,
            "trivia_drop_ge_50pct": c_trivia,
            "ppl_ge_2x_intact": c_ppl,
            "row_shuffle_ok": rs_ok,
        }
        if ok:
            passing_ks.append(k)

    selected_k = max(passing_ks) if passing_ks else None
    return {
        "gate": "0B-2",
        "passed": bool(selected_k is not None),
        "selected_k_star": selected_k,
        "void_check": void_chk,
        "row_shuffle_ok": rs_ok,
        "row_shuffle_cpu_mean": None if row_shuffle_row is None else float(row_shuffle_row["cpu_mean"]),
        "per_k": per_k,
    }


@torch.no_grad()
def probe_model_induction_depths(
    hf_model: nn.Module,
    tokenizer: Any | None,
    passages: Sequence[str],
    device: torch.device | str,
    *,
    n_passages: int = 32,
    repeat_len: int = 40,
) -> dict[str, Any]:
    """Fast English induction-head depth probe returning ``L_ind_peak`` (median of top-8 induction heads)."""
    dev = torch.device(device)
    layers = _get_decoder_layers(hf_model)
    n_layers = len(layers)

    if tokenizer is None:
        # Synthetic dry-mode probe using DryCausalLM's output_attentions=True
        vocab_size = _get_vocab_size(hf_model)
        gen = torch.Generator(device="cpu").manual_seed(17077)
        P = min(int(repeat_len), 10)
        seqs = []
        for _ in range(min(4, int(n_passages))):
            body = torch.randint(2, max(3, vocab_size), (P,), generator=gen).tolist()
            seqs.append([1] + body + body)
        T = 2 * P + 1
        ind_q = torch.arange(P + 2, 2 * P, device=dev)
        accum: dict[int, Tensor] = {}
        was_tr = hf_model.training
        hf_model.eval()
        try:
            for seq in seqs:
                out = hf_model(input_ids=torch.tensor([seq], dtype=torch.long, device=dev), output_attentions=True, use_cache=False)
                for li in range(n_layers):
                    A = out.attentions[li][0].float()
                    ind_s = A[:, ind_q, ind_q - P + 1].mean(dim=-1).cpu()
                    accum[li] = ind_s if li not in accum else (accum[li] + ind_s)
        finally:
            if was_tr:
                hf_model.train()
        heads = []
        for li in range(n_layers):
            vec = accum[li] / float(len(seqs))
            for h in range(vec.numel()):
                heads.append({"layer": int(li), "head": int(h), "induction": float(vec[h].item())})
    else:
        from .mechanistic import probe_english_heads

        res = probe_english_heads(
            hf_model,
            tokenizer,
            layer_indices=list(range(n_layers)),
            device=dev,
            n_passages=min(int(n_passages), 32),
            repeat_len=int(repeat_len),
        )
        heads = list(res["heads"])

    top8 = sorted(heads, key=lambda r: r["induction"], reverse=True)[:8]
    l_peak = int(round(statistics.median([h["layer"] for h in top8]))) if top8 else max(1, n_layers // 2)
    return {
        "n_layers": int(n_layers),
        "l_ind_peak": int(l_peak),
        "top8_induction_heads": top8,
        "heads": heads,
    }


# ---------------------------------------------------------------------------
# 6. Dual-Cartridge Compositional von Neumann Machine (Full 17B)
# ---------------------------------------------------------------------------

class SparseGatedRomCartridge(nn.Module):
    """Hot-swappable sparse-gated SwiGLU ROM Cartridge (zero-init ``down_proj``, trigger gate ``bias=-3.0``)."""

    def __init__(
        self,
        hidden_size: int,
        d_ff: int = 256,
        gate_init_bias: float = -3.0,
        sparse_act: str = "silu",
        relu_thresh: float = 0.5,
        rms_eps: float = 1e-6,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.d_ff = int(d_ff)
        self.gate_init_bias = float(gate_init_bias)
        self.sparse_act = str(sparse_act)
        self.relu_thresh = float(relu_thresh)

        self.norm = RMSNorm(self.hidden_size, eps=rms_eps)
        self.gate_linear = nn.Linear(self.hidden_size, 1, bias=True)
        self.gate_proj = nn.Linear(self.hidden_size, self.d_ff, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.d_ff, bias=False)
        self.down_proj = nn.Linear(self.d_ff, self.hidden_size, bias=False)

        nn.init.zeros_(self.gate_linear.weight)
        nn.init.constant_(self.gate_linear.bias, self.gate_init_bias)
        nn.init.zeros_(self.down_proj.weight)

        self._capture_stats: bool = False
        self.last_gate: Tensor | None = None
        self.last_delta: Tensor | None = None

    def set_capture_stats(self, enabled: bool) -> None:
        self._capture_stats = bool(enabled)
        if not enabled:
            self.last_gate = None
            self.last_delta = None

    def forward(self, x: Tensor) -> Tensor:
        h_n = self.norm(x.float())
        gate_s = torch.sigmoid(self.gate_linear(h_n))  # [B, T, 1]
        if self.sparse_act == "relu_thresh":
            act = F.relu(self.gate_proj(h_n) - self.relu_thresh)
        else:
            act = F.silu(self.gate_proj(h_n))
        delta = gate_s * self.down_proj(act * self.up_proj(h_n))
        if self._capture_stats:
            self.last_gate = gate_s
            self.last_delta = delta
        return delta.to(dtype=x.dtype)


class MultiCartridgeSlot(nn.Module):
    """Symmetric additive multi-cartridge mount around a frozen calibrated ``base_mlp``.

    When empty (``len(self.cartridges) == 0``), delegates directly to ``self.base_mlp`` with
    ZERO extra tensor operations -> guaranteed bit-exact ``unplug_all()`` (``max_abs_logit_diff == 0.0``).
    """

    def __init__(self, base_mlp: nn.Module, return_tuple: bool = False):
        super().__init__()
        self.base_mlp = base_mlp
        self.return_tuple = bool(return_tuple)
        self.cartridges = nn.ModuleDict()

    def plug_in(self, name: str, cart: SparseGatedRomCartridge) -> None:
        self.cartridges[str(name)] = cart

    def unplug(self, name: str) -> SparseGatedRomCartridge | None:
        key = str(name)
        if key not in self.cartridges:
            return None
        mod = self.cartridges[key]
        del self.cartridges[key]
        return mod  # type: ignore[return-value]

    def unplug_all(self) -> dict[str, SparseGatedRomCartridge]:
        removed = {k: self.cartridges[k] for k in list(self.cartridges.keys())}
        for k in list(self.cartridges.keys()):
            del self.cartridges[k]
        return removed  # type: ignore[return-value]

    def active_names(self) -> list[str]:
        return list(self.cartridges.keys())

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        base_out = self.base_mlp(*args, **kwargs)
        if len(self.cartridges) == 0:
            return base_out
        x = args[0] if args else kwargs["hidden_states"]
        delta_sum: Tensor | None = None
        for cart in self.cartridges.values():
            d = cart(x).float()
            delta_sum = d if delta_sum is None else (delta_sum + d)
        assert delta_sum is not None
        if isinstance(base_out, tuple):
            h_out = (base_out[0].float() + delta_sum).to(dtype=base_out[0].dtype)
            return (h_out, *base_out[1:])
        return (base_out.float() + delta_sum).to(dtype=base_out.dtype)


def install_cartridge_slots(
    hf_model: nn.Module,
    slot_layers: Sequence[int],
) -> dict[int, MultiCartridgeSlot]:
    """Wrap the calibrated base MLP of each layer in ``slot_layers`` with a ``MultiCartridgeSlot``."""
    layers = _get_decoder_layers(hf_model)
    slots: dict[int, MultiCartridgeSlot] = {}
    for li in sorted({int(x) for x in slot_layers}):
        layer = layers[li]
        mlp_attr = _get_layer_mlp_attr(layer)
        if mlp_attr is None:
            raise ValueError(f"Layer {li} has no MLP attribute")
        cur = getattr(layer, mlp_attr)
        if isinstance(cur, MultiCartridgeSlot):
            slots[li] = cur
            continue
        ret_tuple = _layer_mlp_expects_tuple(layer, mlp_attr)
        slot = MultiCartridgeSlot(cur, return_tuple=ret_tuple)
        setattr(layer, mlp_attr, slot)
        slots[li] = slot
    return slots


# 8 diverse train phrasing templates (ALL with >= 1 prefix token before {s} for Qwen bos=None!)
_TRAIN_PHRASING_TEMPLATES: tuple[str, ...] = (
    "Fact: {s} maps to",
    "Rule: {s} ->",
    "The value of {s} is",
    "In this world, {s} corresponds to",
    "Lookup: {s} =>",
    "Record: {s} links to",
    "Given {s}, the target is",
    "Note: {s} transforms into",
)

# 2 held-out unseen eval templates
_UNSEEN_EVAL_TEMPLATES: tuple[str, ...] = (
    "Entry: {s} resolves to",
    "What does {s} point to? Answer:",
)


def build_dual_world_datasets(
    pools: dict[str, Any],
    tokenizer: Any | None,
    *,
    n_facts: int = 50,
    cal_wikitext_chunks: Tensor | Sequence[Tensor] | None = None,
    seed: int = 17300,
) -> dict[str, Any]:
    """Build strictly isolated World A (``E1->E2``), World B (``E2->E3``), hybrid 2-hop,
    and cross-cartridge 2-hop datasets with demo-disjoint ``cal_pool`` demos.
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    cal_pool: list[tuple[str, int]] = list(pools["cal_pool"])
    eval_pool: list[tuple[str, int]] = list(pools["eval_pool"])
    e1_pool: list[tuple[str, int]] = list(pools["world_E1"])
    e2_pool: list[tuple[str, int]] = list(pools["world_E2"])
    e3_pool: list[tuple[str, int]] = list(pools["world_E3"])

    eff_n = min(int(n_facts), len(e1_pool), len(e2_pool), len(e3_pool))
    if eff_n < 3:
        raise ValueError(f"Entity pools too small for dual-world dataset (eff_n={eff_n})")

    world_a_pairs = [(e1_pool[i], e2_pool[i]) for i in range(eff_n)]
    world_b_pairs = [(e2_pool[i], e3_pool[i]) for i in range(eff_n)]

    all_e2_ids = tuple(dict.fromkeys(e2_pool[i][1] for i in range(eff_n)))
    all_e3_ids = tuple(dict.fromkeys(e3_pool[i][1] for i in range(eff_n)))
    use_text = tokenizer is not None

    def _pick_cal(k: int) -> list[tuple[str, int]]:
        n_c = len(cal_pool)
        if k <= n_c:
            idx = torch.randperm(n_c, generator=gen)[:k].tolist()
        else:
            idx = torch.randint(0, n_c, (k,), generator=gen).tolist()
        return [cal_pool[i] for i in idx]

    def _build_world_items(
        pairs: Sequence[tuple[tuple[str, int], tuple[str, int]]],
        cands: tuple[int, ...],
        syn_world_tag: int,
    ) -> tuple[list[BenchmarkItem], list[BenchmarkItem], list[BenchmarkItem], list[BenchmarkItem]]:
        train_items: list[BenchmarkItem] = []
        direct_items: list[BenchmarkItem] = []
        eval_seen: list[BenchmarkItem] = []
        eval_unseen: list[BenchmarkItem] = []

        for (sw, sid), (ow, oid) in pairs:
            # 1. Entity-direct binding item: "Entity: {s} :" -> {o}
            if use_text:
                p_dir = torch.tensor(_encode_prompt(tokenizer, f"Entity: {sw} :"), dtype=torch.long)
            else:
                p_dir = torch.tensor([1, syn_world_tag, sid, 8], dtype=torch.long)
            direct_items.append(BenchmarkItem(prefix_ids=p_dir, target_id=int(oid), candidate_ids=cands))

            # 2. All 8 diverse train templates (+ 50% context-embedded cal_pool distractors)
            for ti, tmpl in enumerate(_TRAIN_PHRASING_TEMPLATES):
                if use_text:
                    q_str = tmpl.format(s=sw)
                    if ti % 2 == 1 and len(cal_pool) >= 4:
                        n_dist = 2 + (ti % 3)  # 2..4 distractors strictly from cal_pool
                        d_syms = _pick_cal(2 * n_dist)
                        d_lines = [f"Rule: {d_syms[j][0]} -> {d_syms[n_dist + j][0]}" for j in range(n_dist)]
                        full_str = "\n".join(d_lines) + "\n" + q_str
                    else:
                        full_str = q_str
                    p_tr = torch.tensor(_encode_prompt(tokenizer, full_str), dtype=torch.long)
                else:
                    if ti % 2 == 1 and len(cal_pool) >= 4:
                        d_syms = _pick_cal(4)
                        p_tr = torch.tensor(
                            [1, d_syms[0][1], 1, d_syms[2][1], 2, d_syms[1][1], 1, d_syms[3][1], 2, syn_world_tag, sid, 3 + (ti % 4)],
                            dtype=torch.long,
                        )
                    else:
                        p_tr = torch.tensor([1, syn_world_tag, sid, 3 + (ti % 4)], dtype=torch.long)
                train_items.append(BenchmarkItem(prefix_ids=p_tr, target_id=int(oid), candidate_ids=cands))

            # 3. Canonical seen-template eval item ("Fact: {s} maps to")
            if use_text:
                p_seen = torch.tensor(_encode_prompt(tokenizer, f"Fact: {sw} maps to"), dtype=torch.long)
            else:
                p_seen = torch.tensor([1, syn_world_tag, sid, 3], dtype=torch.long)
            eval_seen.append(BenchmarkItem(prefix_ids=p_seen, target_id=int(oid), candidate_ids=cands))

            # 4. Held-out unseen templates (2 templates)
            for ui, utmpl in enumerate(_UNSEEN_EVAL_TEMPLATES):
                if use_text:
                    p_un = torch.tensor(_encode_prompt(tokenizer, utmpl.format(s=sw)), dtype=torch.long)
                else:
                    p_un = torch.tensor([1, syn_world_tag, sid, 9 + ui], dtype=torch.long)
                eval_unseen.append(BenchmarkItem(prefix_ids=p_un, target_id=int(oid), candidate_ids=cands))

        return train_items, direct_items, eval_seen, eval_unseen

    wa_train, wa_direct, wa_seen, wa_unseen = _build_world_items(world_a_pairs, all_e2_ids, syn_world_tag=10)
    wb_train, wb_direct, wb_seen, wb_unseen = _build_world_items(world_b_pairs, all_e3_ids, syn_world_tag=11)

    # ------------------------------------------------------------------
    # Hybrid 2-Hop Direction 1: ROM_A -> Context CPU (cal_pool demos ONLY!)
    # Context has 5 shuffled Rule: E2_j -> E3_j lines (ZERO E1->E2 mention!)
    # ------------------------------------------------------------------
    hybrid_rom_to_cpu: list[dict[str, Any]] = []
    n_ctx = min(5, eff_n)
    n_eval_2hop = min(eff_n, 64)
    for q_idx in range(n_eval_2hop):
        others = [i for i in range(eff_n) if i != q_idx]
        o_perm = torch.randperm(len(others), generator=gen)[: n_ctx - 1].tolist()
        ctx_indices = [q_idx] + [others[j] for j in o_perm]
        line_order = torch.randperm(len(ctx_indices), generator=gen).tolist()

        # STRICT Trap-Auditor invariant: demos from cal_pool ONLY (NEVER from ctx_indices!)
        d_syms = _pick_cal(6)  # 2 complete demo chains (da0->db0->dc0, da1->db1->dc1)
        hop2_pairs = [(e2_pool[ctx_indices[k]], e3_pool[ctx_indices[k]]) for k in line_order]
        cands = tuple(dict.fromkeys([e3_pool[i][1] for i in ctx_indices] + [e2_pool[i][1] for i in ctx_indices]))

        if use_text:
            demo_lines = [
                f"Rule: {d_syms[0][0]} -> {d_syms[1][0]}",
                f"Rule: {d_syms[1][0]} -> {d_syms[2][0]}",
                f"Rule: {d_syms[0][0]} => {d_syms[2][0]}",
                f"Rule: {d_syms[3][0]} -> {d_syms[4][0]}",
                f"Rule: {d_syms[4][0]} -> {d_syms[5][0]}",
                f"Rule: {d_syms[3][0]} => {d_syms[5][0]}",
            ]
            ctx_lines = [f"Rule: {e2s[0]} -> {e3s[0]}" for e2s, e3s in hop2_pairs]
            latent_prompt = "\n".join(demo_lines + ctx_lines) + f"\nRule: {e1_pool[q_idx][0]} =>"
            latent_ids = torch.tensor(_encode_prompt(tokenizer, latent_prompt), dtype=torch.long)
            step1_ids = torch.tensor(_encode_prompt(tokenizer, f"Fact: {e1_pool[q_idx][0]} maps to"), dtype=torch.long)
            ctx_prefix_text = "\n".join(ctx_lines)
        else:
            seq = [1, d_syms[0][1], 1, d_syms[1][1], 2, d_syms[1][1], 1, d_syms[2][1], 2, d_syms[0][1], 3, d_syms[2][1], 2]
            for (_, e2id), (_, e3id) in hop2_pairs:
                seq.extend([e2id, 1, e3id, 2])
            seq.extend([e1_pool[q_idx][1], 3])
            latent_ids = torch.tensor(seq, dtype=torch.long)
            step1_ids = torch.tensor([1, 10, e1_pool[q_idx][1], 3], dtype=torch.long)
            ctx_prefix_text = ""

        hybrid_rom_to_cpu.append(
            {
                "latent_item": BenchmarkItem(prefix_ids=latent_ids, target_id=int(e3_pool[q_idx][1]), candidate_ids=cands),
                "step1_prefix_ids": step1_ids,
                "ctx_hop2_pairs": hop2_pairs,
                "ctx_prefix_text": ctx_prefix_text,
                "e1": e1_pool[q_idx],
                "e2": e2_pool[q_idx],
                "e3": e3_pool[q_idx],
                "demo_ids": [t for _, t in d_syms],
                "ctx_ids": [e2_pool[i][1] for i in ctx_indices] + [e3_pool[i][1] for i in ctx_indices],
            }
        )

    # ------------------------------------------------------------------
    # Hybrid 2-Hop Direction 2: Context CPU -> ROM_A (cal_pool demos ONLY!)
    # Context has 5 shuffled Rule: C_j -> E1_j lines (C_j from eval_pool!)
    # ------------------------------------------------------------------
    hybrid_cpu_to_rom: list[dict[str, Any]] = []
    for q_idx in range(n_eval_2hop):
        others = [i for i in range(eff_n) if i != q_idx]
        o_perm = torch.randperm(len(others), generator=gen)[: n_ctx - 1].tolist()
        ctx_indices = [q_idx] + [others[j] for j in o_perm]
        line_order = torch.randperm(len(ctx_indices), generator=gen).tolist()

        ev_perm = torch.randperm(len(eval_pool), generator=gen)[: len(ctx_indices)].tolist()
        c_keys = [eval_pool[k] for k in ev_perm]
        d_syms = _pick_cal(6)

        hop1_pairs = [(c_keys[k], e1_pool[ctx_indices[k]]) for k in line_order]
        q_c = c_keys[0]  # maps to ctx_indices[0] == q_idx!
        cands = tuple(dict.fromkeys([e2_pool[i][1] for i in ctx_indices] + [e1_pool[i][1] for i in ctx_indices]))

        if use_text:
            demo_lines = [
                f"Rule: {d_syms[0][0]} -> {d_syms[1][0]}",
                f"Rule: {d_syms[1][0]} -> {d_syms[2][0]}",
                f"Rule: {d_syms[0][0]} => {d_syms[2][0]}",
                f"Rule: {d_syms[3][0]} -> {d_syms[4][0]}",
                f"Rule: {d_syms[4][0]} -> {d_syms[5][0]}",
                f"Rule: {d_syms[3][0]} => {d_syms[5][0]}",
            ]
            ctx_lines = [f"Rule: {ck[0]} -> {e1s[0]}" for ck, e1s in hop1_pairs]
            latent_prompt = "\n".join(demo_lines + ctx_lines) + f"\nRule: {q_c[0]} =>"
            latent_ids = torch.tensor(_encode_prompt(tokenizer, latent_prompt), dtype=torch.long)
            step1_prompt = "\n".join(ctx_lines) + f"\nRule: {q_c[0]} ->"
            step1_ids = torch.tensor(_encode_prompt(tokenizer, step1_prompt), dtype=torch.long)
        else:
            seq = [1, d_syms[0][1], 1, d_syms[1][1], 2, d_syms[1][1], 1, d_syms[2][1], 2, d_syms[0][1], 3, d_syms[2][1], 2]
            s1 = [1]
            for (_, cid), (_, e1id) in hop1_pairs:
                seq.extend([cid, 1, e1id, 2])
                s1.extend([cid, 1, e1id, 2])
            seq.extend([q_c[1], 3])
            s1.extend([q_c[1], 1])
            latent_ids = torch.tensor(seq, dtype=torch.long)
            step1_ids = torch.tensor(s1, dtype=torch.long)

        hybrid_cpu_to_rom.append(
            {
                "latent_item": BenchmarkItem(prefix_ids=latent_ids, target_id=int(e2_pool[q_idx][1]), candidate_ids=cands),
                "step1_prefix_ids": step1_ids,
                "q_c": q_c,
                "e1": e1_pool[q_idx],
                "e2": e2_pool[q_idx],
                "demo_ids": [t for _, t in d_syms],
                "ctx_ids": [ck[1] for ck in c_keys] + [e1_pool[i][1] for i in ctx_indices],
            }
        )

    # ------------------------------------------------------------------
    # Cross-Cartridge Compositional 2-Hop: ROM_A x ROM_B (cal_pool demos ONLY!)
    # ZERO World-A or World-B facts in prompt!
    # ------------------------------------------------------------------
    cross_cart_items: list[dict[str, Any]] = []
    for q_idx in range(n_eval_2hop):
        d_syms = _pick_cal(6)
        if use_text:
            demo_lines = [
                f"Fact: {d_syms[0][0]} maps to {d_syms[1][0]}. Fact: {d_syms[1][0]} maps to {d_syms[2][0]}.",
                f"Chain: {d_syms[0][0]} ==> {d_syms[2][0]}",
                f"Fact: {d_syms[3][0]} maps to {d_syms[4][0]}. Fact: {d_syms[4][0]} maps to {d_syms[5][0]}.",
                f"Chain: {d_syms[3][0]} ==> {d_syms[5][0]}",
            ]
            latent_prompt = "\n".join(demo_lines) + f"\nChain: {e1_pool[q_idx][0]} ==>"
            latent_ids = torch.tensor(_encode_prompt(tokenizer, latent_prompt), dtype=torch.long)
            step1_ids = torch.tensor(_encode_prompt(tokenizer, f"Fact: {e1_pool[q_idx][0]} maps to"), dtype=torch.long)
        else:
            seq = [1, d_syms[0][1], 1, d_syms[1][1], 1, d_syms[2][1], 3, d_syms[2][1], 2, e1_pool[q_idx][1], 3]
            latent_ids = torch.tensor(seq, dtype=torch.long)
            step1_ids = torch.tensor([1, 10, e1_pool[q_idx][1], 3], dtype=torch.long)

        cross_cart_items.append(
            {
                "latent_item": BenchmarkItem(prefix_ids=latent_ids, target_id=int(e3_pool[q_idx][1]), candidate_ids=all_e3_ids),
                "step1_prefix_ids": step1_ids,
                "e1": e1_pool[q_idx],
                "e2": e2_pool[q_idx],
                "e3": e3_pool[q_idx],
                "demo_ids": [t for _, t in d_syms],
            }
        )

    # Background chunks for zero-cross-talk silence regularizer (cal_wikitext + cal_pool nonce rules)
    bg_chunks: list[Tensor] = []
    if cal_wikitext_chunks is not None:
        if isinstance(cal_wikitext_chunks, Tensor):
            for i in range(min(32, int(cal_wikitext_chunks.shape[0]))):
                bg_chunks.append(cal_wikitext_chunks[i, :64].detach().long().cpu())
        else:
            for c in list(cal_wikitext_chunks)[:32]:
                bg_chunks.append(c[:64].detach().long().cpu())
    # Add cal_pool nonce rules so cartridges stay silent on in-context CPU prompts!
    for i in range(16):
        n_p = min(4, max(2, len(cal_pool) // 2))
        d_s = _pick_cal(2 * n_p)
        if use_text:
            lines = [f"Rule: {d_s[j][0]} -> {d_s[n_p + j][0]}" for j in range(n_p)]
            prompt = "\n".join(lines) + f"\nRule: {d_s[0][0]} -> {d_s[n_p][0]}"
            bg_chunks.append(torch.tensor(_encode_prompt(tokenizer, prompt)[:64], dtype=torch.long))
        else:
            seq_bg = [1]
            for j in range(n_p):
                seq_bg.extend([d_s[j][1], 1, d_s[n_p + j][1], 2])
            bg_chunks.append(torch.tensor(seq_bg[:64], dtype=torch.long))

    return {
        "tokenizer": tokenizer,
        "cal_pool": cal_pool,
        "n_facts": int(eff_n),
        "world_a_pairs": world_a_pairs,
        "world_b_pairs": world_b_pairs,
        "world_a_train": wa_train,
        "world_a_direct": wa_direct,
        "world_a_eval_seen": wa_seen,
        "world_a_eval_unseen": wa_unseen,
        "world_b_train": wb_train,
        "world_b_direct": wb_direct,
        "world_b_eval_seen": wb_seen,
        "world_b_eval_unseen": wb_unseen,
        "hybrid_rom_to_cpu": hybrid_rom_to_cpu,
        "hybrid_cpu_to_rom": hybrid_cpu_to_rom,
        "cross_cartridge_2hop": cross_cart_items,
        "bg_chunks": bg_chunks,
    }


def _chunked_exact_kl_against_base_hidden(
    student_h: Tensor,  # [B, T, H]
    base_h: Tensor,     # [B, T, H] (detached)
    lm_head: nn.Module,
    chunk_t: int = 32,
) -> Tensor:
    """Exact full-vocab ``KL(p_base || p_student)`` chunked along ``T`` (peak VRAM < 40 MB)."""
    T = int(student_h.shape[1])
    step_t = max(1, int(chunk_t))
    total_kl = student_h.new_zeros((), dtype=torch.float32)

    def _kl_slice(sh: Tensor, bh: Tensor) -> Tensor:
        with torch.no_grad():
            base_logits = lm_head(bh).float()
            base_lp = F.log_softmax(base_logits, dim=-1)
            base_p = torch.exp(base_lp)
        stu_logits = lm_head(sh).float()
        stu_lp = F.log_softmax(stu_logits, dim=-1)
        return (base_p * (base_lp - stu_lp)).sum(dim=-1).clamp_min(0.0).mean()

    for t0 in range(0, T, step_t):
        t1 = min(T, t0 + step_t)
        w = float(t1 - t0) / float(T)
        sh = student_h[:, t0:t1, :]
        bh = base_h[:, t0:t1, :]
        if torch.is_grad_enabled() and sh.requires_grad and step_t < T:
            kl_s = _torch_ckpt.checkpoint(_kl_slice, sh, bh, use_reentrant=False)
        else:
            kl_s = _kl_slice(sh, bh)
        total_kl = total_kl + w * kl_s
    return total_kl


def train_isolated_rom_cartridge(
    hf_model: nn.Module,
    slots: dict[int, MultiCartridgeSlot],
    cart_name: str,
    train_items: Sequence[BenchmarkItem],
    direct_items: Sequence[BenchmarkItem],
    bg_chunks: Sequence[Tensor],
    *,
    d_ff: int = 256,
    gate_init_bias: float = -3.0,
    sparse_act: str = "silu",
    steps: int = 400,
    batch_size: int = 16,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
    lambda_direct: float = 0.5,
    lambda_kl: float = 1.0,
    lambda_gate: float = 0.1,
    lambda_delta: float = 0.05,
    chunk_t: int = 32,
    use_upper_grad_ckpt: bool = True,
    device: torch.device | str | None = None,
    seed: int = 17301,
) -> tuple[dict[int, SparseGatedRomCartridge], dict[str, Any]]:
    """Train ONE isolated ``SparseGatedRomCartridge`` across ``slots`` (100% of CPU strictly frozen).

    Uses ``logits_to_keep=1`` for Pass 1 (diverse facts + entity-direct) and 2-pass grad accum
    for Pass 2 (background silence KL + ``L1_gate`` + ``L2_delta`` on pre-cached unplugged base states).
    Verifies ``_param_sha256`` of 100% frozen CPU weights before/after.
    """
    dev = torch.device(device) if device is not None else next(hf_model.parameters()).device
    hidden_size = _get_hidden_size(hf_model)
    lm_head = _get_lm_head(hf_model)

    # Unplug ALL existing cartridges across the ENTIRE model (even outside `slots`, e.g. staggered
    # placement!) so base model & pre-cached bg states are 100% isolated during training.
    saved_active: list[tuple[MultiCartridgeSlot, dict[str, SparseGatedRomCartridge]]] = []
    for mod in hf_model.modules():
        if isinstance(mod, MultiCartridgeSlot):
            prev = mod.unplug_all()
            if prev:
                saved_active.append((mod, prev))

    for p in hf_model.parameters():
        p.requires_grad_(False)
        p.grad = None

    frozen_cpu_params = list({id(p): p for p in hf_model.parameters()}.values())
    cpu_digest_before = _param_sha256(frozen_cpu_params)

    # Pre-cache unplugged base final hidden states for bg_chunks ONCE (~16 MB)
    hf_model.eval()
    bg_list = [c.detach().long().cpu() for c in bg_chunks if c.numel() >= 2]
    bg_base_h: list[Tensor] = []
    with torch.no_grad():
        for ch in bg_list:
            inp_bg = ch.to(device=dev).unsqueeze(0)
            bh = _forward_final_hidden(hf_model, inp_bg).detach().cpu()
            bg_base_h.append(bh)

    # Create & plug fresh zero-init SparseGatedRomCartridge per slot layer
    torch.manual_seed(int(seed))
    slot_indices = sorted(slots.keys())
    c_start, c_end = slot_indices[0], slot_indices[-1]
    carts: dict[int, SparseGatedRomCartridge] = {}
    cart_params: list[nn.Parameter] = []
    for li in slot_indices:
        cart = SparseGatedRomCartridge(
            hidden_size,
            d_ff=int(d_ff),
            gate_init_bias=float(gate_init_bias),
            sparse_act=str(sparse_act),
        ).to(device=dev, dtype=torch.float32)
        slots[li].plug_in(cart_name, cart)
        carts[li] = cart
        cart_params.extend(cart.parameters())

    n_steps = max(1, int(steps))
    optimizer = torch.optim.AdamW(cart_params, lr=float(lr), weight_decay=float(weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_steps, eta_min=float(lr) * 0.1)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 17)

    bs = max(1, min(int(batch_size), len(train_items)))
    dir_bs = max(1, min(max(1, bs // 2), len(direct_items))) if direct_items else 0

    loss_first = float("nan")
    loss_last = float("nan")
    fact_loss_first = float("nan")
    fact_loss_last = float("nan")
    bg_loss_last = float("nan")

    try:
        with _carved_train_memory_context(
            hf_model, c_start, c_end, enable_upper_ckpt=use_upper_grad_ckpt
        ):
            for step in range(n_steps):
                optimizer.zero_grad(set_to_none=True)

                # --- Pass 1: Diverse facts + Entity-direct (logits_to_keep=1!) ---
                for c in carts.values():
                    c.set_capture_stats(False)

                f_idxs = torch.randint(0, len(train_items), (bs,), generator=gen).tolist()
                step_fact = 0.0
                for idx in f_idxs:
                    it = train_items[idx]
                    inp = it.prefix_ids.to(device=dev, dtype=torch.long).unsqueeze(0)
                    logits = _forward_logits_17b(hf_model, inp, logits_to_keep=1)[0, -1, :].float()
                    tgt = torch.tensor(int(it.target_id), device=dev, dtype=torch.long)
                    loss_f = F.cross_entropy(logits.unsqueeze(0), tgt.unsqueeze(0)) / float(bs)
                    if not torch.isfinite(loss_f):
                        raise RuntimeError(f"Non-finite fact loss at step {step}")
                    loss_f.backward()
                    step_fact += float(loss_f.item())

                step_dir = 0.0
                if dir_bs > 0 and float(lambda_direct) > 0.0:
                    d_idxs = torch.randint(0, len(direct_items), (dir_bs,), generator=gen).tolist()
                    for idx in d_idxs:
                        it = direct_items[idx]
                        inp = it.prefix_ids.to(device=dev, dtype=torch.long).unsqueeze(0)
                        logits = _forward_logits_17b(hf_model, inp, logits_to_keep=1)[0, -1, :].float()
                        tgt = torch.tensor(int(it.target_id), device=dev, dtype=torch.long)
                        loss_d = (
                            float(lambda_direct)
                            * F.cross_entropy(logits.unsqueeze(0), tgt.unsqueeze(0))
                            / float(dir_bs)
                        )
                        if not torch.isfinite(loss_d):
                            raise RuntimeError(f"Non-finite direct loss at step {step}")
                        loss_d.backward()
                        step_dir += float(loss_d.item())

                # --- Pass 2: Background Silence Regularizer (2-pass grad accum!) ---
                step_bg = 0.0
                if bg_list and (float(lambda_kl) > 0.0 or float(lambda_gate) > 0.0 or float(lambda_delta) > 0.0):
                    for c in carts.values():
                        c.set_capture_stats(True)
                    bg_i = int(torch.randint(0, len(bg_list), (1,), generator=gen).item())
                    inp_bg = bg_list[bg_i].to(device=dev).unsqueeze(0)
                    bh_bg = bg_base_h[bg_i].to(device=dev)
                    stu_h = _forward_final_hidden(hf_model, inp_bg)

                    loss_kl = (
                        _chunked_exact_kl_against_base_hidden(stu_h, bh_bg, lm_head, chunk_t=chunk_t)
                        if float(lambda_kl) > 0.0
                        else stu_h.new_zeros((), dtype=torch.float32)
                    )
                    gate_terms = [c.last_gate.float().mean() for c in carts.values() if c.last_gate is not None]
                    delta_terms = [
                        c.last_delta.float().pow(2).sum(dim=-1).mean()
                        for c in carts.values()
                        if c.last_delta is not None
                    ]
                    loss_gate = (
                        torch.stack(gate_terms).mean()
                        if gate_terms
                        else stu_h.new_zeros((), dtype=torch.float32)
                    )
                    loss_delta = (
                        torch.stack(delta_terms).mean()
                        if delta_terms
                        else stu_h.new_zeros((), dtype=torch.float32)
                    )
                    loss_bg = (
                        float(lambda_kl) * loss_kl
                        + float(lambda_gate) * loss_gate
                        + float(lambda_delta) * loss_delta
                    )
                    if not torch.isfinite(loss_bg):
                        raise RuntimeError(f"Non-finite background silence loss at step {step}")
                    loss_bg.backward()
                    step_bg = float(loss_bg.item())
                    for c in carts.values():
                        c.set_capture_stats(False)

                torch.nn.utils.clip_grad_norm_(cart_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()

                tot = step_fact + step_dir + step_bg
                if step == 0:
                    loss_first = tot
                    fact_loss_first = step_fact
                loss_last = tot
                fact_loss_last = step_fact
                bg_loss_last = step_bg
    finally:
        for c in carts.values():
            c.set_capture_stats(False)
            for p in c.parameters():
                p.requires_grad_(False)
                p.grad = None
        for slot in slots.values():
            slot.unplug(cart_name)
        # Restore whatever cartridges were plugged before (if any)
        for mod, prev in saved_active:
            for pname, pcart in prev.items():
                mod.plug_in(pname, pcart)

    # Strict frozen-CPU SHA-256 verification
    for p in frozen_cpu_params:
        if p.requires_grad:
            raise RuntimeError(f"[{cart_name}] Frozen CPU param had requires_grad=True")
        if p.grad is not None:
            raise RuntimeError(f"[{cart_name}] Frozen CPU param received non-None gradient")
    if _param_sha256(frozen_cpu_params) != cpu_digest_before:
        raise RuntimeError(f"[{cart_name}] Frozen CPU weights mutated during cartridge training!")

    n_cart_params = int(sum(p.numel() for p in cart_params))
    train_metrics = {
        "cart_name": str(cart_name),
        "slot_layers": slot_indices,
        "d_ff": int(d_ff),
        "steps": int(n_steps),
        "cartridge_params": n_cart_params,
        "cartridge_mb_bf16": float(n_cart_params * 2.0 / 1e6),
        "frozen_cpu_sha256_ok": True,
        "loss_first": float(loss_first),
        "loss_last": float(loss_last),
        "fact_loss_first": float(fact_loss_first),
        "fact_loss_last": float(fact_loss_last),
        "bg_loss_last": float(bg_loss_last),
    }
    return carts, train_metrics


def _make_row_shuffled_cartridge_clone(
    carts: dict[int, SparseGatedRomCartridge],
    seed: int = 17999,
) -> dict[int, SparseGatedRomCartridge]:
    """Return a deep-copied cartridge whose internal linear rows are shuffled (norm-matched null)."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    out: dict[int, SparseGatedRomCartridge] = {}
    for li, cart in carts.items():
        cl = copy.deepcopy(cart)
        with torch.no_grad():
            for mod in (cl.gate_proj, cl.up_proj, cl.down_proj):
                perm = torch.randperm(mod.weight.shape[0], generator=gen).to(mod.weight.device)
                mod.weight.data = mod.weight.data[perm].contiguous()
        for p in cl.parameters():
            p.requires_grad_(False)
        cl.eval()
        out[li] = cl
    return out


@torch.no_grad()
def _measure_mean_gate(
    hf_model: nn.Module,
    carts: dict[int, SparseGatedRomCartridge],
    items: Sequence[BenchmarkItem | Tensor],
    device: torch.device,
    max_items: int = 24,
) -> float:
    for c in carts.values():
        c.set_capture_stats(True)
    vals: list[float] = []
    try:
        for obj in list(items)[:max_items]:
            ids = obj.prefix_ids if isinstance(obj, BenchmarkItem) else obj
            inp = ids.to(device=device, dtype=torch.long).unsqueeze(0)
            _forward_logits_17b(hf_model, inp, logits_to_keep=1)
            g = [float(c.last_gate.float().mean().item()) for c in carts.values() if c.last_gate is not None]
            if g:
                vals.append(sum(g) / len(g))
    finally:
        for c in carts.values():
            c.set_capture_stats(False)
    return float(sum(vals) / max(len(vals), 1))


@torch.no_grad()
def _eval_hybrid_rom_to_cpu(
    hf_model: nn.Module,
    items: Sequence[dict[str, Any]],
    tokenizer: Any | None,
    device: torch.device,
) -> dict[str, float]:
    if not items:
        return {"latent_top1": 0.0, "step1_top1": 0.0}
    lat_ok = 0
    s1_ok = 0
    for rec in items:
        # Zero-CoT latent
        lat_item: BenchmarkItem = rec["latent_item"]
        inp_lat = lat_item.prefix_ids.to(device=device, dtype=torch.long).unsqueeze(0)
        pred_lat = int(_forward_logits_17b(hf_model, inp_lat, logits_to_keep=1)[0, -1, :].argmax().item())
        if pred_lat == int(lat_item.target_id):
            lat_ok += 1

        # 1-Step Fetch-Execute: ROM_A outputs E2_hat -> Context CPU resolves E2_hat -> E3_hat
        inp_s1 = rec["step1_prefix_ids"].to(device=device, dtype=torch.long).unsqueeze(0)
        e2_hat_id = int(_forward_logits_17b(hf_model, inp_s1, logits_to_keep=1)[0, -1, :].argmax().item())
        if tokenizer is not None:
            e2_hat_word = _decode_single(tokenizer, e2_hat_id).strip()
            p2 = rec["ctx_prefix_text"] + f"\nRule: {e2_hat_word} ->"
            inp_s2 = torch.tensor(_encode_prompt(tokenizer, p2), device=device, dtype=torch.long).unsqueeze(0)
        else:
            seq2 = [1]
            for (_, e2id), (_, e3id) in rec["ctx_hop2_pairs"]:
                seq2.extend([e2id, 1, e3id, 2])
            seq2.extend([e2_hat_id, 1])
            inp_s2 = torch.tensor(seq2, device=device, dtype=torch.long).unsqueeze(0)
        e3_hat_id = int(_forward_logits_17b(hf_model, inp_s2, logits_to_keep=1)[0, -1, :].argmax().item())
        if e3_hat_id == int(rec["e3"][1]):
            s1_ok += 1

    n = float(len(items))
    return {"latent_top1": float(lat_ok / n), "step1_top1": float(s1_ok / n)}


@torch.no_grad()
def _eval_hybrid_cpu_to_rom(
    hf_model: nn.Module,
    items: Sequence[dict[str, Any]],
    tokenizer: Any | None,
    device: torch.device,
) -> dict[str, float]:
    if not items:
        return {"latent_top1": 0.0, "step1_top1": 0.0}
    lat_ok = 0
    s1_ok = 0
    for rec in items:
        lat_item: BenchmarkItem = rec["latent_item"]
        inp_lat = lat_item.prefix_ids.to(device=device, dtype=torch.long).unsqueeze(0)
        pred_lat = int(_forward_logits_17b(hf_model, inp_lat, logits_to_keep=1)[0, -1, :].argmax().item())
        if pred_lat == int(lat_item.target_id):
            lat_ok += 1

        # 1-Step Fetch-Execute: Context CPU resolves C_q -> E1_hat -> ROM_A resolves E1_hat -> E2_hat
        inp_s1 = rec["step1_prefix_ids"].to(device=device, dtype=torch.long).unsqueeze(0)
        e1_hat_id = int(_forward_logits_17b(hf_model, inp_s1, logits_to_keep=1)[0, -1, :].argmax().item())
        if tokenizer is not None:
            e1_hat_word = _decode_single(tokenizer, e1_hat_id).strip()
            p2 = f"Fact: {e1_hat_word} maps to"
            inp_s2 = torch.tensor(_encode_prompt(tokenizer, p2), device=device, dtype=torch.long).unsqueeze(0)
        else:
            inp_s2 = torch.tensor([1, 10, e1_hat_id, 3], device=device, dtype=torch.long).unsqueeze(0)
        e2_hat_id = int(_forward_logits_17b(hf_model, inp_s2, logits_to_keep=1)[0, -1, :].argmax().item())
        if e2_hat_id == int(rec["e2"][1]):
            s1_ok += 1

    n = float(len(items))
    return {"latent_top1": float(lat_ok / n), "step1_top1": float(s1_ok / n)}


@torch.no_grad()
def _eval_cross_cartridge_2hop(
    hf_model: nn.Module,
    items: Sequence[dict[str, Any]],
    tokenizer: Any | None,
    device: torch.device,
    *,
    logit_lens_layer: int | None = None,
) -> dict[str, Any]:
    if not items:
        return {"latent_top1": 0.0, "latent_top5": 0.0, "latent_cand": 0.0, "step1_top1": 0.0, "logit_lens_e2_mean_rank": None}

    layers = _get_decoder_layers(hf_model)
    final_norm = _get_final_norm(hf_model)
    lm_head = _get_lm_head(hf_model)
    cap_lens: list[Tensor | None] = [None]
    lens_handle = None
    if logit_lens_layer is not None and 0 <= int(logit_lens_layer) < len(layers):
        def _lens_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            cap_lens[0] = h[:, -1, :].detach()

        lens_handle = layers[int(logit_lens_layer)].register_forward_hook(_lens_hook)

    lat_ok = 0
    lat_top5 = 0
    lat_cand = 0
    s1_ok = 0
    e2_ranks: list[float] = []
    try:
        for rec in items:
            lat_item: BenchmarkItem = rec["latent_item"]
            inp_lat = lat_item.prefix_ids.to(device=device, dtype=torch.long).unsqueeze(0)
            cap_lens[0] = None
            logits_lat = _forward_logits_17b(hf_model, inp_lat, logits_to_keep=1)[0, -1, :].float()
            pred_lat = int(logits_lat.argmax().item())
            if pred_lat == int(lat_item.target_id):
                lat_ok += 1
            k5 = min(5, int(logits_lat.shape[-1]))
            if int(lat_item.target_id) in torch.topk(logits_lat, k=k5).indices.tolist():
                lat_top5 += 1
            if lat_item.candidate_ids:
                c_idx = torch.tensor(lat_item.candidate_ids, device=device, dtype=torch.long)
                c_pred = int(lat_item.candidate_ids[int(logits_lat.index_select(0, c_idx).argmax().item())])
                if c_pred == int(lat_item.target_id):
                    lat_cand += 1

            # Logit-lens intermediate bridge token E2 rank at L_cart_end
            if cap_lens[0] is not None:
                h_mid = cap_lens[0]
                if final_norm is not None:
                    h_mid = final_norm(h_mid)
                mid_logits = lm_head(h_mid).float()[0]
                e2_id = int(rec["e2"][1])
                e2_score = mid_logits[e2_id]
                rank_1based = int((mid_logits > e2_score).sum().item()) + 1
                e2_ranks.append(float(rank_1based))

            # Explicit 1-Step Fetch-Execute Cycle:
            # Cycle 1: "Fact: {E1_q} maps to" -> greedy E2_hat
            # Cycle 2: "Fact: {E1_q} maps to {E2_hat}. Fact: {E2_hat} maps to" -> greedy E3_hat
            inp_s1 = rec["step1_prefix_ids"].to(device=device, dtype=torch.long).unsqueeze(0)
            e2_hat_id = int(_forward_logits_17b(hf_model, inp_s1, logits_to_keep=1)[0, -1, :].argmax().item())
            if tokenizer is not None:
                e2_hat_word = _decode_single(tokenizer, e2_hat_id).strip()
                p2 = f"Fact: {rec['e1'][0]} maps to {e2_hat_word}. Fact: {e2_hat_word} maps to"
                inp_s2 = torch.tensor(_encode_prompt(tokenizer, p2), device=device, dtype=torch.long).unsqueeze(0)
            else:
                inp_s2 = torch.tensor([1, 11, e2_hat_id, 3], device=device, dtype=torch.long).unsqueeze(0)
            e3_hat_id = int(_forward_logits_17b(hf_model, inp_s2, logits_to_keep=1)[0, -1, :].argmax().item())
            if e3_hat_id == int(rec["e3"][1]):
                s1_ok += 1
    finally:
        if lens_handle is not None:
            lens_handle.remove()

    n = float(len(items))
    return {
        "latent_top1": float(lat_ok / n),
        "latent_top5": float(lat_top5 / n),
        "latent_cand": float(lat_cand / n),
        "step1_top1": float(s1_ok / n),
        "logit_lens_e2_mean_rank": (float(sum(e2_ranks) / len(e2_ranks)) if e2_ranks else None),
    }


@torch.no_grad()
def evaluate_dual_cartridge_von_neumann(
    hf_model: nn.Module,
    slots: dict[int, MultiCartridgeSlot],
    carts_a: dict[int, SparseGatedRomCartridge],
    carts_b: dict[int, SparseGatedRomCartridge],
    dual_data: dict[str, Any],
    cpu_suite: dict[str, Any],
    device: torch.device | str,
    *,
    model_id: str = "",
    k_stripped: int = 0,
    placement_tag: str = "early_before_ind",
    baselines: dict[str, Any] | None = None,
    seed: int = 17400,
) -> CartridgeEvalResult:
    """Run all 4 decisive Full-17B evaluations across the full 2x2+shuffled plug matrix:
    ``[none, a_only, b_only, ab, ab_shuffled, none_again]``, asserting bit-exact unplug!
    """
    dev = torch.device(device)
    tok = dual_data.get("tokenizer")
    hf_model.eval()

    def _set_plug_state(state: str, carts_b_shuf: dict[int, SparseGatedRomCartridge] | None = None) -> None:
        for slot in slots.values():
            slot.unplug_all()
        if state in ("a_only", "ab", "ab_shuffled"):
            for li, cart in carts_a.items():
                slots[li].plug_in("A", cart)
        if state == "b_only" or state == "ab":
            for li, cart in carts_b.items():
                slots[li].plug_in("B", cart)
        elif state == "ab_shuffled":
            assert carts_b_shuf is not None
            for li, cart in carts_b_shuf.items():
                slots[li].plug_in("B_shuf", cart)

    # Ensure unplugged before taking reference logits & CPU SHA-256
    _set_plug_state("none")
    frozen_cpu_params = list({id(p): p for p in hf_model.parameters()}.values())
    cpu_digest_before = _param_sha256(frozen_cpu_params)

    probe_inp = dual_data["cross_cartridge_2hop"][0]["latent_item"].prefix_ids.to(device=dev, dtype=torch.long).unsqueeze(0)
    logits_before = _forward_logits_17b(hf_model, probe_inp).detach().clone()

    # State: none (Unplugged before)
    cpu_unplugged_before = evaluate_stage0b_suite(hf_model, cpu_suite, dev, save_samples=False)
    cross_none = _eval_cross_cartridge_2hop(hf_model, dual_data["cross_cartridge_2hop"], tok, dev)
    hyb_rc_none = _eval_hybrid_rom_to_cpu(hf_model, dual_data["hybrid_rom_to_cpu"], tok, dev)
    hyb_cr_none = _eval_hybrid_cpu_to_rom(hf_model, dual_data["hybrid_cpu_to_rom"], tok, dev)

    # State: a_only
    _set_plug_state("a_only")
    a_seen_alone = _score_single_token_items_with_samples(hf_model, dual_data["world_a_eval_seen"], dev, save_samples=False)["top1_acc"]
    a_unseen_alone = _score_single_token_items_with_samples(hf_model, dual_data["world_a_eval_unseen"], dev, save_samples=False)["top1_acc"]
    cross_a = _eval_cross_cartridge_2hop(hf_model, dual_data["cross_cartridge_2hop"], tok, dev)
    hyb_rc_a = _eval_hybrid_rom_to_cpu(hf_model, dual_data["hybrid_rom_to_cpu"], tok, dev)
    hyb_cr_a = _eval_hybrid_cpu_to_rom(hf_model, dual_data["hybrid_cpu_to_rom"], tok, dev)
    gate_a_on_a = _measure_mean_gate(hf_model, carts_a, dual_data["world_a_eval_seen"], dev)
    gate_a_on_b = _measure_mean_gate(hf_model, carts_a, dual_data["world_b_eval_seen"], dev)
    gate_a_on_wt2 = _measure_mean_gate(hf_model, carts_a, cpu_suite["ppl_chunks_heldout"], dev)

    # State: b_only
    _set_plug_state("b_only")
    b_seen_alone = _score_single_token_items_with_samples(hf_model, dual_data["world_b_eval_seen"], dev, save_samples=False)["top1_acc"]
    b_unseen_alone = _score_single_token_items_with_samples(hf_model, dual_data["world_b_eval_unseen"], dev, save_samples=False)["top1_acc"]
    cross_b = _eval_cross_cartridge_2hop(hf_model, dual_data["cross_cartridge_2hop"], tok, dev)

    # State: ab (Simultaneous A + B!)
    _set_plug_state("ab")
    a_seen_ab = _score_single_token_items_with_samples(hf_model, dual_data["world_a_eval_seen"], dev, save_samples=False)["top1_acc"]
    b_seen_ab = _score_single_token_items_with_samples(hf_model, dual_data["world_b_eval_seen"], dev, save_samples=False)["top1_acc"]
    l_cart_end = max(max(carts_a.keys()), max(carts_b.keys()))
    cross_ab = _eval_cross_cartridge_2hop(
        hf_model, dual_data["cross_cartridge_2hop"], tok, dev, logit_lens_layer=l_cart_end
    )

    # State: ab_shuffled (A + RowShuffle(B) matched-norm null!)
    carts_b_shuf = _make_row_shuffled_cartridge_clone(carts_b, seed=seed + 99)
    _set_plug_state("ab_shuffled", carts_b_shuf=carts_b_shuf)
    cross_ab_shuf = _eval_cross_cartridge_2hop(hf_model, dual_data["cross_cartridge_2hop"], tok, dev)

    # State: none_again (Bit-Exact Unplug Audit!)
    _set_plug_state("none")
    logits_after = _forward_logits_17b(hf_model, probe_inp).detach().clone()
    unplug_diff = float((logits_before - logits_after).abs().max().item())
    cpu_unplugged_after = evaluate_stage0b_suite(hf_model, cpu_suite, dev, save_samples=False)
    cpu_forgetting = float(
        abs(cpu_unplugged_after["cpu"]["mean_top1_acc"] - cpu_unplugged_before["cpu"]["mean_top1_acc"])
    )
    sha_ok = bool(_param_sha256(frozen_cpu_params) == cpu_digest_before)

    cart_layers_all = sorted(set(carts_a.keys()) | set(carts_b.keys()))
    sample_cart = next(iter(carts_a.values()))
    n_params_a = sum(p.numel() for c in carts_a.values() for p in c.parameters())

    return CartridgeEvalResult(
        model_id=str(model_id),
        k_stripped=int(k_stripped),
        n_facts=int(dual_data["n_facts"]),
        d_ff=int(sample_cart.d_ff),
        cartridge_layers=cart_layers_all,
        placement_tag=str(placement_tag),
        cartridge_mb_bf16=float(n_params_a * 2.0 / 1e6),
        direct_a_seen=float(a_seen_alone),
        direct_a_unseen=float(a_unseen_alone),
        direct_b_seen=float(b_seen_alone),
        direct_b_unseen=float(b_unseen_alone),
        cross_talk_a_delta=float(a_seen_ab - a_seen_alone),
        cross_talk_b_delta=float(b_seen_ab - b_seen_alone),
        gate_selectivity_a_vs_b=float(gate_a_on_a / max(gate_a_on_b, 1e-6)),
        gate_selectivity_a_vs_wt2=float(gate_a_on_a / max(gate_a_on_wt2, 1e-6)),
        unplug_max_abs_logit_diff=unplug_diff,
        cpu_forgetting_after_unplug=cpu_forgetting,
        frozen_core_sha256_ok=sha_ok,
        hybrid_rom_to_cpu_1step=float(hyb_rc_a["step1_top1"]),
        hybrid_rom_to_cpu_latent=float(hyb_rc_a["latent_top1"]),
        hybrid_cpu_to_rom_1step=float(hyb_cr_a["step1_top1"]),
        hybrid_cpu_to_rom_latent=float(hyb_cr_a["latent_top1"]),
        cross_cart_2hop_1step={
            "none": float(cross_none["step1_top1"]),
            "a_only": float(cross_a["step1_top1"]),
            "b_only": float(cross_b["step1_top1"]),
            "ab": float(cross_ab["step1_top1"]),
            "ab_shuf": float(cross_ab_shuf["step1_top1"]),
        },
        cross_cart_2hop_latent={
            "none": float(cross_none["latent_top1"]),
            "a_only": float(cross_a["latent_top1"]),
            "b_only": float(cross_b["latent_top1"]),
            "ab": float(cross_ab["latent_top1"]),
            "ab_shuf": float(cross_ab_shuf["latent_top1"]),
        },
        logit_lens_e2_mean_rank=cross_ab["logit_lens_e2_mean_rank"],
        baselines={
            **(baselines or {}),
            "hybrid_unplugged": {
                "rom_to_cpu_1step": float(hyb_rc_none["step1_top1"]),
                "rom_to_cpu_latent": float(hyb_rc_none["latent_top1"]),
                "cpu_to_rom_1step": float(hyb_cr_none["step1_top1"]),
                "cpu_to_rom_latent": float(hyb_cr_none["latent_top1"]),
            },
            "gate_means_a": {
                "world_a": float(gate_a_on_a),
                "world_b": float(gate_a_on_b),
                "wikitext": float(gate_a_on_wt2),
            },
        },
    )


# ---------------------------------------------------------------------------
# 7. Rule-3 Hardest Baselines: Matched-VRAM Dense + LoRA & In-Context RAG
# ---------------------------------------------------------------------------

class _MultiLoRALinear(nn.Module):
    """Pure-PyTorch multi-adapter LoRA wrapper supporting isolated training + additive A+B merge."""

    def __init__(self, base_linear: nn.Linear, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        self.base_linear = base_linear
        self.rank = int(rank)
        self.scale = float(alpha) / float(max(1, int(rank)))
        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.adapters = nn.ModuleDict()
        self.active: list[str] = []

    def add_adapter(self, name: str, device: torch.device) -> list[nn.Parameter]:
        down = nn.Linear(self.in_features, self.rank, bias=False, device=device, dtype=torch.float32)
        up = nn.Linear(self.rank, self.out_features, bias=False, device=device, dtype=torch.float32)
        nn.init.kaiming_uniform_(down.weight, a=math.sqrt(5))
        nn.init.zeros_(up.weight)
        pair = nn.ModuleDict({"down": down, "up": up})
        self.adapters[str(name)] = pair
        return [down.weight, up.weight]

    def forward(self, x: Tensor) -> Tensor:
        out = self.base_linear(x)
        if not self.active:
            return out
        xf = x.float()
        delta: Tensor | None = None
        for name in self.active:
            if name in self.adapters:
                pair = self.adapters[name]
                d = pair["up"](pair["down"](xf)) * self.scale  # type: ignore[index]
                delta = d if delta is None else (delta + d)
        if delta is None:
            return out
        return (out.float() + delta).to(dtype=out.dtype)


def run_dense_lora_baseline(
    hf_model: nn.Module,
    tokenizer: Any | None,
    dual_data: dict[str, Any],
    cpu_suite: dict[str, Any],
    *,
    lora_layers: Sequence[int],
    rank: int = 16,
    steps: int = 400,
    batch_size: int = 16,
    lr: float = 1e-3,
    device: torch.device | str | None = None,
    seed: int = 17500,
) -> dict[str, Any]:
    """Matched-VRAM Dense + LoRA baseline: trains ``LoRA_A`` and ``LoRA_B`` independently,
    then evaluates additive ``LoRA_A + LoRA_B`` merge interference, CPU/PPL drift, and trivia leakage.
    Cleanly restores original linear modules on exit.
    """
    dev = torch.device(device) if device is not None else next(hf_model.parameters()).device
    layers = _get_decoder_layers(hf_model)
    target_names = ("q_proj", "v_proj", "gate_proj", "up_proj", "down_proj")

    for p in hf_model.parameters():
        p.requires_grad_(False)
        p.grad = None
    hf_model.eval()

    # Baseline unplugged metrics (CPU + PPL + un-deleted parametric Trivia!)
    unplugged_eval = evaluate_stage0b_suite(hf_model, cpu_suite, dev, save_samples=False)

    # Wrap target linear projections in lora_layers
    wrapped: list[tuple[nn.Module, str, nn.Linear, _MultiLoRALinear]] = []
    for li in sorted({int(x) for x in lora_layers if 0 <= int(x) < len(layers)}):
        layer = layers[li]
        attn = _get_attention_submodule(layer)
        mlp_attr = _get_layer_mlp_attr(layer)
        mlp = getattr(layer, mlp_attr) if mlp_attr is not None else None
        for parent in (attn, mlp):
            if parent is None:
                continue
            for tname in target_names:
                sub = getattr(parent, tname, None)
                if isinstance(sub, nn.Linear):
                    w = _MultiLoRALinear(sub, rank=int(rank), alpha=float(rank))
                    setattr(parent, tname, w)
                    wrapped.append((parent, tname, sub, w))

    if not wrapped:
        raise RuntimeError("run_dense_lora_baseline found 0 target nn.Linear modules to wrap")

    def _set_active(names: Sequence[str]) -> None:
        act = list(names)
        for _, _, _, w in wrapped:
            w.active = act

    def _train_lora_world(
        adapter_name: str,
        train_items: Sequence[BenchmarkItem],
        direct_items: Sequence[BenchmarkItem],
        world_seed: int,
    ) -> tuple[int, dict[str, float]]:
        torch.manual_seed(int(world_seed))
        params: list[nn.Parameter] = []
        for _, _, _, w in wrapped:
            params.extend(w.add_adapter(adapter_name, dev))
        _set_active([adapter_name])

        n_steps = max(1, int(steps))
        opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=1e-2)
        gen = torch.Generator(device="cpu").manual_seed(int(world_seed) + 7)
        bs = max(1, min(int(batch_size), len(train_items)))
        combined = list(train_items) + list(direct_items)

        l_first = float("nan")
        l_last = float("nan")
        for st in range(n_steps):
            opt.zero_grad(set_to_none=True)
            idxs = torch.randint(0, len(combined), (bs,), generator=gen).tolist()
            st_loss = 0.0
            for idx in idxs:
                it = combined[idx]
                inp = it.prefix_ids.to(device=dev, dtype=torch.long).unsqueeze(0)
                logits = _forward_logits_17b(hf_model, inp, logits_to_keep=1)[0, -1, :].float()
                tgt = torch.tensor(int(it.target_id), device=dev, dtype=torch.long)
                loss = F.cross_entropy(logits.unsqueeze(0), tgt.unsqueeze(0)) / float(bs)
                loss.backward()
                st_loss += float(loss.item())
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            opt.step()
            if st == 0:
                l_first = st_loss
            l_last = st_loss

        for p in params:
            p.requires_grad_(False)
            p.grad = None
        return int(sum(p.numel() for p in params)), {"loss_first": float(l_first), "loss_last": float(l_last)}

    try:
        n_params_a, tr_a = _train_lora_world("lora_A", dual_data["world_a_train"], dual_data["world_a_direct"], seed + 1)
        n_params_b, tr_b = _train_lora_world("lora_B", dual_data["world_b_train"], dual_data["world_b_direct"], seed + 2)

        with torch.no_grad():
            _set_active([])
            cross_none = _eval_cross_cartridge_2hop(hf_model, dual_data["cross_cartridge_2hop"], tokenizer, dev)

            _set_active(["lora_A"])
            a_seen = _score_single_token_items_with_samples(hf_model, dual_data["world_a_eval_seen"], dev, save_samples=False)["top1_acc"]
            a_unseen = _score_single_token_items_with_samples(hf_model, dual_data["world_a_eval_unseen"], dev, save_samples=False)["top1_acc"]
            cross_a = _eval_cross_cartridge_2hop(hf_model, dual_data["cross_cartridge_2hop"], tokenizer, dev)

            _set_active(["lora_B"])
            b_seen = _score_single_token_items_with_samples(hf_model, dual_data["world_b_eval_seen"], dev, save_samples=False)["top1_acc"]
            b_unseen = _score_single_token_items_with_samples(hf_model, dual_data["world_b_eval_unseen"], dev, save_samples=False)["top1_acc"]
            cross_b = _eval_cross_cartridge_2hop(hf_model, dual_data["cross_cartridge_2hop"], tokenizer, dev)

            _set_active(["lora_A", "lora_B"])
            a_seen_ab = _score_single_token_items_with_samples(hf_model, dual_data["world_a_eval_seen"], dev, save_samples=False)["top1_acc"]
            b_seen_ab = _score_single_token_items_with_samples(hf_model, dual_data["world_b_eval_seen"], dev, save_samples=False)["top1_acc"]
            cross_ab = _eval_cross_cartridge_2hop(hf_model, dual_data["cross_cartridge_2hop"], tokenizer, dev)
            plugged_eval = evaluate_stage0b_suite(hf_model, cpu_suite, dev, save_samples=False)

        return {
            "lora_layers": sorted({int(x) for x in lora_layers}),
            "rank": int(rank),
            "n_wrapped_linears": int(len(wrapped)),
            "lora_params_per_world": int(n_params_a),
            "lora_mb_bf16_per_world": float(n_params_a * 2.0 / 1e6),
            "train_a": tr_a,
            "train_b": tr_b,
            "direct_a_seen": float(a_seen),
            "direct_a_unseen": float(a_unseen),
            "direct_b_seen": float(b_seen),
            "direct_b_unseen": float(b_unseen),
            "merged_ab_a_seen": float(a_seen_ab),
            "merged_ab_b_seen": float(b_seen_ab),
            "cross_talk_a_delta": float(a_seen_ab - a_seen),
            "cross_talk_b_delta": float(b_seen_ab - b_seen),
            "cross_cart_2hop_1step": {
                "none": float(cross_none["step1_top1"]),
                "a_only": float(cross_a["step1_top1"]),
                "b_only": float(cross_b["step1_top1"]),
                "ab": float(cross_ab["step1_top1"]),
            },
            "cross_cart_2hop_latent": {
                "none": float(cross_none["latent_top1"]),
                "a_only": float(cross_a["latent_top1"]),
                "b_only": float(cross_b["latent_top1"]),
                "ab": float(cross_ab["latent_top1"]),
            },
            "cpu_mean_unplugged": float(unplugged_eval["cpu"]["mean_top1_acc"]),
            "cpu_mean_plugged_ab": float(plugged_eval["cpu"]["mean_top1_acc"]),
            "cpu_drift_plugged_ab": float(plugged_eval["cpu"]["mean_top1_acc"] - unplugged_eval["cpu"]["mean_top1_acc"]),
            "wikitext_ppl_unplugged": float(unplugged_eval["rom"]["wikitext_ppl"]),
            "wikitext_ppl_plugged_ab": float(plugged_eval["rom"]["wikitext_ppl"]),
            "parametric_trivia_top1_unplugged": float(unplugged_eval["rom"]["trivia_100"]["top1_acc"]),
            "parametric_trivia_top1_plugged_ab": float(plugged_eval["rom"]["trivia_100"]["top1_acc"]),
        }
    finally:
        for parent, tname, orig_lin, _ in wrapped:
            setattr(parent, tname, orig_lin)


@torch.no_grad()
def run_in_context_rag_baseline(
    hf_model: nn.Module,
    tokenizer: Any | None,
    dual_data: dict[str, Any],
    *,
    n_facts_list: Sequence[int] = (50, 200, 500),
    n_eval_queries: int = 32,
    n_timing_runs: int = 10,
    device: torch.device | str | None = None,
    seed: int = 17600,
) -> dict[str, Any]:
    """In-Context RAG baseline stuffing all ``2N`` World A + World B facts into the prompt.

    Measures accuracy, exact prompt token count, ``B=1`` prefill latency (ms), and analytical
    bf16 KV-cache footprint (MB) vs constant-prompt cartridge lookup.
    """
    dev = torch.device(device) if device is not None else next(hf_model.parameters()).device
    hf_model.eval()
    cfg = getattr(hf_model, "config", None)
    n_layers = len(_get_decoder_layers(hf_model))
    n_heads = int(getattr(cfg, "num_attention_heads", 4) or 4)
    n_kv_heads = int(getattr(cfg, "num_key_value_heads", n_heads) or n_heads)
    hidden_size = _get_hidden_size(hf_model)
    head_dim = int(getattr(cfg, "head_dim", hidden_size // max(1, n_heads)) or (hidden_size // max(1, n_heads)))

    wa_pairs = list(dual_data["world_a_pairs"])
    wb_pairs = list(dual_data["world_b_pairs"])
    max_avail = min(len(wa_pairs), len(wb_pairs))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    # Cartridge constant-prompt reference timing (~10 tokens)
    ref_ids = dual_data["world_a_eval_seen"][0].prefix_ids.to(device=dev, dtype=torch.long).unsqueeze(0)
    ref_toks = int(ref_ids.shape[1])
    ref_kv_mb = float(2 * n_layers * n_kv_heads * head_dim * ref_toks * 2.0 / 1e6)

    per_n: dict[str, Any] = {}
    for raw_n in n_facts_list:
        eff_n = min(int(raw_n), max_avail)
        if eff_n < 1:
            continue
        all_facts = [("A", wa_pairs[i]) for i in range(eff_n)] + [("B", wb_pairs[i]) for i in range(eff_n)]
        perm = torch.randperm(len(all_facts), generator=gen).tolist()
        shuf_facts = [all_facts[i] for i in perm]

        if tokenizer is not None:
            ctx_lines = [f"Fact: {p[0][0]} maps to {p[1][0]}." for _, p in shuf_facts]
            ctx_text = "\n".join(ctx_lines)
            base_ctx_ids = _encode_prompt(tokenizer, ctx_text)
        else:
            seq_ctx = [1]
            for tag, ((_, sid), (_, oid)) in shuf_facts:
                seq_ctx.extend([10 if tag == "A" else 11, sid, 1, oid, 2])
            ctx_text = ""
            base_ctx_ids = seq_ctx

        # Measure B=1 prefill latency over n_timing_runs
        sample_inp = torch.tensor(base_ctx_ids, device=dev, dtype=torch.long).unsqueeze(0)
        prompt_tokens = int(sample_inp.shape[1])
        # Warmup
        _forward_logits_17b(hf_model, sample_inp, logits_to_keep=1)
        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(dev)
        lat_ms: list[float] = []
        for _ in range(max(1, int(n_timing_runs))):
            t0 = time.perf_counter()
            _forward_logits_17b(hf_model, sample_inp, logits_to_keep=1)
            if dev.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(dev)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
        prefill_ms_median = float(statistics.median(lat_ms))
        kv_cache_mb = float(2 * n_layers * n_kv_heads * head_dim * prompt_tokens * 2.0 / 1e6)

        # Build the exact same 2 cal_pool format demos for Chain: X ==> so RAG is evaluated fairly
        # alongside cross_cartridge_2hop!
        cal_pool_rag: list[tuple[str, int]] = list(dual_data.get("cal_pool", []))
        if len(cal_pool_rag) >= 6:
            d_idx = torch.randperm(len(cal_pool_rag), generator=gen)[:6].tolist()
            d_rag = [cal_pool_rag[k] for k in d_idx]
        else:
            d_rag = [(f"d{k}", 10 + k) for k in range(6)]
        if tokenizer is not None:
            rag_chain_demos = "\n".join(
                [
                    f"Fact: {d_rag[0][0]} maps to {d_rag[1][0]}. Fact: {d_rag[1][0]} maps to {d_rag[2][0]}.",
                    f"Chain: {d_rag[0][0]} ==> {d_rag[2][0]}",
                    f"Fact: {d_rag[3][0]} maps to {d_rag[4][0]}. Fact: {d_rag[4][0]} maps to {d_rag[5][0]}.",
                    f"Chain: {d_rag[3][0]} ==> {d_rag[5][0]}",
                ]
            )
            rag_demo_tok_seq: list[int] = []
        else:
            rag_chain_demos = ""
            rag_demo_tok_seq = [
                d_rag[0][1], 1, d_rag[1][1], 1, d_rag[2][1], 3, d_rag[2][1], 2,
                d_rag[3][1], 1, d_rag[4][1], 1, d_rag[5][1], 3, d_rag[5][1], 2,
            ]

        # Evaluate direct recall A & B + 2-hop (latent & 1-step) on up to n_eval_queries
        nq = min(int(n_eval_queries), eff_n)
        dir_a_ok = 0
        dir_b_ok = 0
        hop_lat_ok = 0
        hop_s1_ok = 0
        for qi in range(nq):
            e1, e2 = wa_pairs[qi]
            _, e3 = wb_pairs[qi]
            if tokenizer is not None:
                p_a = torch.tensor(_encode_prompt(tokenizer, ctx_text + f"\nFact: {e1[0]} maps to"), device=dev, dtype=torch.long).unsqueeze(0)
                p_b = torch.tensor(_encode_prompt(tokenizer, ctx_text + f"\nFact: {e2[0]} maps to"), device=dev, dtype=torch.long).unsqueeze(0)
                p_lat = torch.tensor(
                    _encode_prompt(tokenizer, rag_chain_demos + "\n" + ctx_text + f"\nChain: {e1[0]} ==>"),
                    device=dev,
                    dtype=torch.long,
                ).unsqueeze(0)
            else:
                p_a = torch.tensor(base_ctx_ids + [10, e1[1], 3], device=dev, dtype=torch.long).unsqueeze(0)
                p_b = torch.tensor(base_ctx_ids + [11, e2[1], 3], device=dev, dtype=torch.long).unsqueeze(0)
                p_lat = torch.tensor(base_ctx_ids + rag_demo_tok_seq + [e1[1], 3], device=dev, dtype=torch.long).unsqueeze(0)

            pred_e2 = int(_forward_logits_17b(hf_model, p_a, logits_to_keep=1)[0, -1, :].argmax().item())
            if pred_e2 == int(e2[1]):
                dir_a_ok += 1
            pred_e3_b = int(_forward_logits_17b(hf_model, p_b, logits_to_keep=1)[0, -1, :].argmax().item())
            if pred_e3_b == int(e3[1]):
                dir_b_ok += 1
            pred_lat = int(_forward_logits_17b(hf_model, p_lat, logits_to_keep=1)[0, -1, :].argmax().item())
            if pred_lat == int(e3[1]):
                hop_lat_ok += 1

            # 1-step RAG fetch-execute using pred_e2
            if tokenizer is not None:
                e2_hat_w = _decode_single(tokenizer, pred_e2).strip()
                p_s2 = torch.tensor(
                    _encode_prompt(tokenizer, ctx_text + f"\nFact: {e2_hat_w} maps to"),
                    device=dev,
                    dtype=torch.long,
                ).unsqueeze(0)
            else:
                p_s2 = torch.tensor(base_ctx_ids + [11, pred_e2, 3], device=dev, dtype=torch.long).unsqueeze(0)
            pred_s2 = int(_forward_logits_17b(hf_model, p_s2, logits_to_keep=1)[0, -1, :].argmax().item())
            if pred_s2 == int(e3[1]):
                hop_s1_ok += 1

        per_n[str(raw_n)] = {
            "n_facts_requested": int(raw_n),
            "n_facts_effective": int(eff_n),
            "n_queries": int(nq),
            "prompt_tokens": prompt_tokens,
            "prefill_ms_median": prefill_ms_median,
            "kv_cache_mb_bf16": kv_cache_mb,
            "kv_ratio_vs_cartridge": float(kv_cache_mb / max(ref_kv_mb, 1e-9)),
            "direct_a_top1": float(dir_a_ok / max(nq, 1)),
            "direct_b_top1": float(dir_b_ok / max(nq, 1)),
            "cross_2hop_latent_top1": float(hop_lat_ok / max(nq, 1)),
            "cross_2hop_1step_top1": float(hop_s1_ok / max(nq, 1)),
        }

    return {
        "cartridge_ref_prompt_tokens": ref_toks,
        "cartridge_ref_kv_cache_mb_bf16": ref_kv_mb,
        "per_n": per_n,
    }
