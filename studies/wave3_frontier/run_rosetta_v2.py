"""Wave-3 Track A (`ROSETTA-ATLAS v2`): Zero-Corpus Dense -> Sparse MoE Neuron Porting.

Implements the pre-registered Track A protocol from `studies/wave3_frontier/SPEC_WAVE3.md`:

  1. Architecture Sparsity Ladder (`p_0 = K_r / E`), reusing Source A (`Llama-3.1-8B` L16, L20,
     24 concepts x 3 monosemantic anchors = 72 anchors/layer) across ALL targets and regimes:
       - Dense (`p_0 = 1.000`):   `Qwen/Qwen2.5-7B` (`L14, L18`)
       - 64E MoE (`p_0 = 0.125`): `allenai/OLMoE-1B-7B-0924` (`L8, L10`, `norm_topk_prob=False`,
         supporting BOTH transformers 4.x `module_list` AND 5.x `fused_3d` layouts!)
       - 128E MoE (`p_0 = 0.0625`): `Qwen/Qwen3-30B-A3B` (`L24, L30`, `norm_topk_prob=True`)

  2. Unlabeled Calibration Contrast (strictly zero concept labels & zero overlap with
     `A_discover` and `B_eval`, enforced by `assert_zero_corpus_overlap_v2`):
       - `prose_only`: `N_fit = 3,600` aligned neutral English prose tokens (Wave-2 parity)
       - `mixed_60_20_20`: `N_fit = 3,600` aligned unlabeled tokens (`60%` neutral prose +
         `20%` generic multi-language code/SQL/JSON/HTML + `20%` generic math expressions)

  3. Complete Method Suite + Hub-Suppression & MoE Diagnostics:
       - All Wave-2 methods (`rosetta_atlas_k8`, `rosetta_gate_cone_only`, `centroid_k1`,
         `static_w_down`, `static_w_gate`, `dravid_neutral_corr`, `shuffled_r`, `oracle_b_native`
         with disjoint 50/50 `B_oracle_sel` / `B_oracle_test`)
       - NEW `rosetta_z_standardized`: standardizes `(a_b - mu_bg) / std_bg.clamp_min(1e-2)`
         BEFORE `order_stat` (testing hub-neuron suppression on Dense -> Dense!)
       - MoE Expert-Routing Overlap: `top8_expert_jaccard`, `top1_expert_hit_rate`,
         `top1_in_oracle_top8_rate`, `frac_ported_in_prose_hub_experts`, plus exact
         `top5_experts_B` / `top5_local_neurons_B` logged alongside `top5_neurons_B`
       - Explicit 5-code/math inverted-concept subset summary (`python_code`, `math_equations`,
         `json_objects`, `sql_queries`, `html_markup`), `n_concepts_inverted_lt_050`, and paired
         Wilcoxon signed-rank p-values across 24 concepts

  4. Exact Identical-Batch Causal Ablation (`--causal-ks 64,256`, ZERO bf16 padding jitter):
       - Builds ONE canonical padded batch tensor list `(inp, attn)` per concept's `[pos + neg]`
         and runs `clean`, Gate-3 empty-set ablation self-check (`max_abs_diff <= 1e-5`), and
         EVERY ablated method on that EXACT SAME `(inp, attn)` tensor
       - Tracks `routed_hit_count` (tokens actually routed through ablated experts) separately
         from `hook_fired_count`
       - Paired Wilcoxon signed-rank tests of `concept_margin_drop` vs `random_k` and vs
         `shuffled_r`, reporting bounded `pct_of_oracle` ONLY when `oracle_margin > 1e-3`

  5. FP64-Rate-Aware SVD Routing (`resolve_rosetta_linalg_device`):
       - Routes `fit_procrustes` to CUDA ONLY on datacenter full-rate FP64 GPUs (`A100`, `H100`,
         `H200`, `B200`, `V100`, etc.) and to CPU (`OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8`)
         on `G4` RTX PRO 6000 Blackwell / `L4` / `T4` / MPS / CPU.
"""

from __future__ import annotations

import os

# Pin BLAS/OpenMP thread pools BEFORE importing numpy/torch to prevent high-vCPU futex thrashing.
for _blas_var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_blas_var, "8")

import argparse
import gc
import hashlib
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
from scipy.stats import wilcoxon
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.lib.v4_utils import (  # noqa: E402
    _FAST_CUDA_FP64_SUBSTRINGS,
    configure_blas_threads,
    resolve_linalg_device,
)

configure_blas_threads(8)

from studies.keygraft.lib.align import (  # noqa: E402
    ProcrustesMap,
    fit_procrustes,
    map_key,
)
from studies.keygraft.lib.cache import (  # noqa: E402
    atomic_write_json,
    atomic_write_jsonl,
)
from studies.keygraft.lib.data import normalize_text_nfkc  # noqa: E402
from studies.keygraft.lib.hooks import (  # noqa: E402
    ResidualCaptureHook,
    _ensure_adapter,
)
from studies.keygraft.lib.models import (  # noqa: E402
    LayerSpec,
    ModelAdapter,
    apply_activation_fp32,
    apply_rmsnorm_fp32,
    get_effective_rmsnorm_weight_fp32,
    inspect_model,
    sample_haar_orthogonal,
)
from studies.keygraft.lib.stats import auroc_score, sha256_seed  # noqa: E402
from studies.rapid_probes.probe_plato_relay import (  # noqa: E402
    _extract_logits_from_output,
    _forward_with_optional_kwargs,
    _free_model_memory,
    _get_input_device,
    load_hf_causal_lm_clean,
    load_hf_tokenizer_clean,
    resolve_compute_device,
    resolve_model_dtype,
)
from studies.wave2_probes.probe_rosetta_basis import (  # noqa: E402
    CONCEPT_NAMES,
    _RAW_CONCEPT_SNIPPETS,
    _finite_or_none,
    _map_word_end_to_token_indices,
    build_24_concept_corpus,
    evaluate_procrustes_calibration_diagnostics,
    load_neutral_calibration_corpus,
    select_diverse_prototypes_greedy,
    split_b_eval_disjoint_and_stratified,
    vectorized_auroc_fp32,
)


# ===========================================================================
# 1. Constants, Registries & FP64-Rate-Aware Linalg Routing
# ===========================================================================

CODE_MATH_INVERTED_SUBSET: tuple[str, ...] = (
    "python_code",
    "math_equations",
    "json_objects",
    "sql_queries",
    "html_markup",
)

ROSETTA_V2_METHODS: tuple[str, ...] = (
    "rosetta_atlas_k8",
    "rosetta_z_standardized",
    "rosetta_gate_cone_only",
    "centroid_k1",
    "static_w_down",
    "static_w_gate",
    "dravid_neutral_corr",
    "shuffled_r",
    "oracle_b_native",
)

CAUSAL_ABLATION_METHODS: tuple[str, ...] = (
    "oracle_b_native",
    "rosetta_atlas_k8",
    "rosetta_z_standardized",
    "centroid_k1",
    "rosetta_gate_cone_only",
    "dravid_neutral_corr",
    "shuffled_r",
    "random_k",
)

CALIBRATION_REGIMES: tuple[str, ...] = (
    "prose_only",
    "mixed_60_20_20",
)

TARGET_DEFAULT_LAYERS: dict[str, tuple[int, ...]] = {
    "Qwen/Qwen2.5-7B": (14, 18),
    "allenai/OLMoE-1B-7B-0924": (8, 10),
    "Qwen/Qwen3-30B-A3B": (24, 30),
    "Qwen/Qwen3-30B-A3B-Base": (24, 30),
}

ORACLE_MARGIN_RATIO_FLOOR: float = 1e-3


_FAST_CUDA_FP64_TOKEN_RE = re.compile(
    r"\b(" + "|".join(re.escape(tok) for tok in _FAST_CUDA_FP64_SUBSTRINGS) + r")\b",
    re.IGNORECASE,
)


def resolve_rosetta_linalg_device(
    compute_device: torch.device | str | None = None,
    *,
    gpu_name_override: str | None = None,
) -> torch.device:
    """Route fp64 Procrustes SVD to CUDA ONLY on full-rate datacenter FP64 GPUs.

    - Datacenter FP64 (1:2 rate: A100, H100, H200, B200, V100, etc.) -> `cuda`
    - Workstation / inference FP64 (1:64 rate: G4 RTX PRO 6000 Blackwell, L4, T4, A10, RTX)
      and Apple MPS / CPU -> `cpu` (with 8 pinned BLAS threads).
    """
    if gpu_name_override is not None:
        if _FAST_CUDA_FP64_TOKEN_RE.search(str(gpu_name_override)) is not None:
            return torch.device("cuda")
        return torch.device("cpu")

    if compute_device is not None:
        dev = torch.device(compute_device) if not isinstance(compute_device, torch.device) else compute_device
        if dev.type != "cuda":
            return torch.device("cpu")

    resolved = resolve_linalg_device("auto")
    return torch.device(resolved)


def slugify_model_id(model_id: str) -> str:
    """Create a clean filesystem-safe slug for per-target checkpoint filenames."""
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(model_id).strip())
    slug = re.sub(r"_+", "_", slug).strip("._-")
    return slug.lower() or "target"


def resolve_target_layers(
    target_model_id: str,
    adapter_b: ModelAdapter,
    layers_a: Sequence[int],
    n_layers_a: int,
    layers_b_spec: str | Sequence[int] = "auto",
) -> list[int]:
    """Resolve target Model B layers (`auto` lookup/proportional or explicit list)."""
    if isinstance(layers_b_spec, str):
        raw = layers_b_spec.strip()
        if raw.lower() != "auto":
            parsed = [int(x.strip()) for x in raw.split(",") if x.strip()]
            if len(parsed) != len(layers_a):
                raise ValueError(
                    f"Explicit layers_b={parsed} length != layers_a={list(layers_a)} for {target_model_id}"
                )
            for lb in parsed:
                if not (0 <= lb < adapter_b.n_layers):
                    raise IndexError(f"Target layer {lb} out of range [0, {adapter_b.n_layers}) for {target_model_id}")
            return parsed
    else:
        parsed = [int(x) for x in layers_b_spec]
        if len(parsed) != len(layers_a):
            raise ValueError(
                f"Explicit layers_b={parsed} length != layers_a={list(layers_a)} for {target_model_id}"
            )
        return parsed

    # `auto`: check canonical locked registry when layers_a matches standard (16, 20)
    canon = TARGET_DEFAULT_LAYERS.get(target_model_id)
    if canon is not None and list(layers_a) == [16, 20] and all(0 <= lb < adapter_b.n_layers for lb in canon):
        return list(canon)

    # Exact proportional depth scaling (also reproduces 14,18 on 28L; 8,10 on 16L; 24,30 on 48L!)
    denom = max(1, int(n_layers_a))
    scaled = [
        min(adapter_b.n_layers - 1, max(0, int(round(float(la) / float(denom) * float(adapter_b.n_layers)))))
        for la in layers_a
    ]
    return scaled


# ===========================================================================
# 2. Unlabeled Calibration Corpora (`prose_only` & `mixed_60_20_20`) + Zero-Overlap Gate
# ===========================================================================

# Extra clean neutral prose fallback passages (used ONLY if WikiText-2 is offline and built-in 108
# passages have fewer than target tokens; strictly zero overlap with 24 concepts & _NEUTRAL_WIKI_PASSAGES).
_EXTRA_NEUTRAL_PROSE_FALLBACK: tuple[str, ...] = (
    "Tidal bores surge upriver inside funnel-shaped coastal bays whenever incoming spring tides encounter shallow outgoing river currents. Observers standing on grassy levees watch a single rolling wave crest advance steadily past marsh bends for miles inland.",
    "Granite millraces channeled cold hillside streams behind low stone weirs so village sawmills could operate cleanly across dry summer months. Timber sluice boards regulated headwater depth whenever sudden autumn downpours swelled upstream tributaries.",
    "Saddle makers cut thick vegetable-tanned hides along the firm spine strip so harness straps resist stretching under heavy wagon loads. Beeswax rubbed along burnished raw edges seals leather fibers neatly against winter sleet and road mud.",
    "Glacial erratics rest conspicuously atop smooth bedrock knolls far from their original highland quarries after retreating ice sheets melted away. Geologists match distinctive mineral bands inside these stranded boulders to trace prehistoric glacier flow paths.",
    "Saltmarsh cordgrass anchors shifting estuarine mudbanks with dense creeping rhizomes that trap fine suspended clay during every slack high tide. Gradually rising mudflats evolve into firm upper meadow zones colonized by glasswort and sea lavender.",
    "Wheelwrights heated forged iron tires over glowing elm-wood embers until thermal expansion let the metal hoop slip snugly around wooden felloes. Rapid cold-water quenching shrank the iron band tightly, drawing spokes and oak hub into rigid compression.",
    "Limestone pavements exposed across glaciated upland plateaus display wide flat clint slabs divided cleanly by deep vertical gryke fissures. Shaded crevices shelter delicate hart's-tongue ferns and woodland violets shielded from cold moorland gusts.",
    "Oyster fishermen once sailed shallow-draft skipjacks fitted with hinged centerboards across sheltered bays lined with submerged shell bars. Broad triangular sails generated steady pulling power at slow speeds without stirring fine bottom silt excessively.",
    "Traditional lime plaster combines slaked limestone putty, sharp washed river sand, and short animal fibers spread across split wooden laths. Breathable mineral walls release trapped indoor vapor gradually rather than flaking apart under seasonal frost.",
    "Mountain snowpacks act as natural high-altitude reservoirs that store winter precipitation steadily until warm late-spring sunshine triggers gradual snowmelt. Forested northern slopes shade lingering drifts longer, sustaining clear valley creeks well into August.",
    "Pewter smiths poured molten tin-copper alloys into hinged bronze molds dusted lightly with soot so castings released without sticking. Turning finished tankards on simple foot-treadle lathes produced bright satin bands along curved rims.",
    "Coastal kelp beds dampen incoming ocean swell energy before storm waves strike exposed gravel beaches and brittle sandstone headlands. Sheltered lee waters behind floating canopies nurture juvenile rockfish, abalone, and grazing sea snails.",
    "Haystacks built with gently flaring sides and steep conical crowns shed passing rainstorms neatly down outer thatch layers without spoiling dry fodder inside. Weighted straw ropes anchored over stone eaves kept strong autumn winds from lifting the cap.",
    "Tide mills impounded seawater inside broad coastal ponds through hinged flap gates that swung open naturally on every rising flood tide. Once the estuary ebbed below pond level, trapped water poured back seaward across sturdy oak paddles.",
    "Cider orchards planted along sloping loam ridges escape late spring valley frosts because heavy cold air drains downhill overnight toward lowland creeks. Deep-rooted standard trees withstand seasonal gales while yielding crisp tannic fruit every autumn.",
    "River locks pair mitered timber gates that angle slightly upstream so hydrostatic water pressure wedges vertical seams ever tighter against leakage. Small iron paddles set inside lower gate panels equalize chamber water levels smoothly before vessels pass.",
    "Loom weavers tension hundreds of parallel warp threads evenly across heavy maple beams before throwing wooden shuttles carrying spun weft yarns. Foot treadles lift alternating harness shafts smoothly, interlacing durable twill and herringbone patterns.",
    "Volcanic tuff formed from compacted ash falls carves cleanly with hand saws while still moist inside underground quarries yet hardens firmly once exposed to open air. Dry cellar vaults excavated directly into soft tuff beds keep stored root crops cool year-round.",
    "Estuarine mudskippers survive periodic low tides by trapping moist oxygenated water inside enlarged gill chambers while foraging across sunlit flats. Muscular pectoral fins propel these amphibious fish deftly between shallow burrow pools.",
    "Stone-lined icehouses dug deeply into shaded north-facing hillsides preserved winter pond blocks insulated inside thick layers of dry sawdust and oat straw. Narrow drain tiles beneath plank floors carried meltwater safely away so remaining ice stayed solid through summer.",
    "Shingle makers split straight-grained western red cedar bolts radially using curved froes and wooden mallets rather than crosscutting across natural wood fibers. Unbroken lengthwise grain channels rainwater rapidly down steep roofs without warping.",
    "Alluvial gold placers concentrate dense metallic flakes inside slow eddy pockets downstream from bedrock riffles and sharp gravel bars. Spring flood currents sort lighter quartz pebbles swiftly away while heavier grains settle deep along clay seams.",
    "Broom squires bundled dried sorghum panicles tightly around turned ash handles with waxed hemp twine stitched cleanly across fanned shoulders. Flat fan-shaped sweepers cleared rough flagstone kitchen floors without scattering fine hearth ash.",
    "Estuary ferries guided by submerged tension cables crossed fast tidal currents reliably even when thick coastal fog obscured both opposite landings. Deck winches hauled wooden hulls steadily along fixed paths without drifting sideways toward sandbars.",
)


# 52 rich, clean, generic unlabeled multi-language code/syntax passages (~24-34 whitespace tokens each).
# Round-robin interleaved across: Python, SQL, JSON, HTML/CSS, Rust, Go, JavaScript/TypeScript, C/C++, Bash/YAML.
# Strictly ZERO overlap (exact, substring, or 8-word shingle) with any of the 24 concepts in probe_rosetta_basis.py!
_GENERIC_CODE_CALIBRATION_PASSAGES: tuple[str, ...] = (
    # Round 1
    "def compute_ema_series(values: list[float], alpha: float) -> list[float]:\n    out = []\n    acc = values[0]\n    for v in values:\n        acc = alpha * v + (1.0 - alpha) * acc\n        out.append(acc)\n    return out",
    "SELECT depot_code, COUNT(parcel_no) AS shipped_cnt, ROUND(AVG(transit_days), 2) AS avg_days FROM freight_manifest WHERE dispatched_flag = 1 GROUP BY depot_code HAVING COUNT(parcel_no) >= 15 ORDER BY avg_days ASC;",
    "{\"pipeline\": \"ingest_v4\", \"workers\": 12, \"queue_depth\": 512, \"retry_policy\": {\"backoff_ms\": 250, \"max_attempts\": 5, \"jitter\": true}, \"sink\": \"parquet_lake\"}",
    "<section class=\"catalog-panel\" data-layout=\"grid\"><header class=\"panel-head\"><h2>Field Specimens</h2><p class=\"subtitle\">Filter botanical entries by elevation band and soil type.</p></header><div class=\"panel-body\"></div></section>",
    "pub fn clamp_histogram(bins: &[u64], ceiling: u64) -> Vec<u64> { bins.iter().map(|&cnt| if cnt > ceiling { ceiling } else { cnt }).collect() }",
    "func mergeIntervals(spans [][2]int) [][2]int { sort.Slice(spans, func(i, j int) bool { return spans[i][0] < spans[j][0] }); out := [][2]int{}; for _, s := range spans { if len(out) == 0 || out[len(out)-1][1] < s[0] { out = append(out, s) } else if s[1] > out[len(out)-1][1] { out[len(out)-1][1] = s[1] } }; return out }",
    "export function debounceCallback<T extends (...args: unknown[]) => void>(fn: T, waitMs: number): (...args: Parameters<T>) => void { let timer: number | undefined; return (...args) => { clearTimeout(timer); timer = setTimeout(() => fn(...args), waitMs); }; }",
    "template <typename T> std::vector<T> prefix_sums(const std::vector<T>& src) { std::vector<T> dst(src.size()); T running = T{0}; for (std::size_t i = 0; i < src.size(); ++i) { running += src[i]; dst[i] = running; } return dst; }",
    # Round 2
    "class TokenBucketLimiter:\n    def __init__(self, rate_per_sec: float, capacity: float) -> None:\n        self.rate = rate_per_sec\n        self.cap = capacity\n        self.tokens = capacity\n    def consume(self, cost: float, elapsed: float) -> bool:\n        self.tokens = min(self.cap, self.tokens + elapsed * self.rate)\n        if self.tokens < cost:\n            return False\n        self.tokens -= cost\n        return True",
    "WITH monthly_totals AS (SELECT branch_id, EXTRACT(MONTH FROM billed_on) AS mo, SUM(net_cents) AS rev FROM billing_ledger GROUP BY branch_id, EXTRACT(MONTH FROM billed_on)) SELECT branch_id, mo, rev FROM monthly_totals WHERE rev > 50000 ORDER BY rev DESC;",
    "{\"runtime\": {\"arch\": \"x86_64\", \"threads\": 8, \"numa_pinning\": false}, \"storage\": {\"wal_sync\": \"fdatasync\", \"segment_mb\": 64, \"compaction_ratio\": 0.35}}",
    "<form class=\"filter-bar\" method=\"get\" action=\"/inventory/search\"><label for=\"sku-query\">Part Number</label><input id=\"sku-query\" name=\"q\" type=\"text\" autocomplete=\"off\" /><button type=\"submit\">Lookup</button></form>",
    "struct RollingStats { count: usize, mean: f64, m2: f64 } impl RollingStats { fn push(&mut self, x: f64) { self.count += 1; let delta = x - self.mean; self.mean += delta / (self.count as f64); self.m2 += delta * (x - self.mean); } }",
    "func indexByKey(records []Record) map[string]Record { table := make(map[string]Record, len(records)); for _, rec := range records { if rec.Key != \"\" { table[rec.Key] = rec } }; return table }",
    "const groupByBucket = (rows, bucketFn) => rows.reduce((acc, row) => { const key = bucketFn(row); if (!acc[key]) acc[key] = []; acc[key].push(row); return acc; }, {});",
    "int binary_lower_bound(const int* arr, int n, int target) { int lo = 0, hi = n; while (lo < hi) { int mid = lo + (hi - lo) / 2; if (arr[mid] < target) lo = mid + 1; else hi = mid; } return lo; }",
    # Round 3
    "def run_length_encode(stream: list[str]) -> list[tuple[str, int]]:\n    if not stream:\n        return []\n    encoded = []\n    prev, count = stream[0], 1\n    for sym in stream[1:]:\n        if sym == prev:\n            count += 1\n        else:\n            encoded.append((prev, count))\n            prev, count = sym, 1\n    encoded.append((prev, count))\n    return encoded",
    "CREATE TABLE telemetry_buckets (bucket_id BIGINT PRIMARY KEY, host_label VARCHAR(48) NOT NULL, sample_cnt INTEGER DEFAULT 0, mean_latency DOUBLE PRECISION, p95_latency DOUBLE PRECISION);",
    "{\"mesh\": {\"vertices\": 14200, \"triangles\": 28396, \"normals_packed\": true}, \"material\": {\"roughness\": 0.42, \"metallic\": 0.05, \"albedo_hex\": \"#8d99ae\"}}",
    "<table class=\"matrix-grid\"><thead><tr><th>Stage</th><th>Duration</th><th>Status</th></tr></thead><tbody><tr><td>Compile</td><td>18s</td><td>Complete</td></tr><tr><td>Verify</td><td>9s</td><td>Complete</td></tr></tbody></table>",
    "fn levenshtein_row(prev: &[usize], a_ch: char, b_chars: &[char]) -> Vec<usize> { let mut curr = vec![prev[0] + 1; b_chars.len() + 1]; for (j, &bc) in b_chars.iter().enumerate() { let cost = usize::from(a_ch != bc); curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost); } curr }",
    "func readFixedLines(r io.Reader, limit int) ([]string, error) { sc := bufio.NewScanner(r); out := make([]string, 0, limit); for sc.Scan() && len(out) < limit { out = append(out, sc.Text()) }; return out, sc.Err() }",
    "async function fetchWithRetry(url: string, attempts: number): Promise<Response> { let lastErr: unknown; for (let i = 0; i < attempts; i += 1) { try { const res = await fetch(url); if (res.ok) return res; } catch (err) { lastErr = err; } } throw lastErr; }",
    "double trapezoidal_integral(const std::vector<double>& xs, const std::vector<double>& ys) { double area = 0.0; for (std::size_t i = 1; i < xs.size(); ++i) { area += 0.5 * (xs[i] - xs[i - 1]) * (ys[i] + ys[i - 1]); } return area; }",
    # Round 4
    "def top_k_frequencies(items: list[str], k: int) -> list[tuple[str, int]]:\n    freq: dict[str, int] = {}\n    for tok in items:\n        freq[tok] = freq.get(tok, 0) + 1\n    ranked = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))\n    return ranked[:k]",
    "SELECT s.station_code, w.rainfall_mm, w.gust_kph FROM weather_stations s LEFT JOIN hourly_readings w ON s.station_code = w.station_code WHERE w.recorded_hr >= 12 ORDER BY w.rainfall_mm DESC LIMIT 20;",
    "{\"workflow\": {\"name\": \"nightly_index\", \"concurrency\": 4, \"dry_run\": false}, \"steps\": [{\"id\": \"extract\", \"timeout_s\": 180}, {\"id\": \"merge\", \"timeout_s\": 420}]}",
    "<nav class=\"pager-bar\" aria-label=\"Results navigation\"><ol class=\"pager-list\"><li><a href=\"/page/1\">First</a></li><li><a href=\"/page/2\" aria-current=\"page\">Second</a></li><li><a href=\"/page/3\">Third</a></li></ol></nav>",
    "fn normalize_l2_inplace(vec: &mut [f32]) -> f32 { let norm = vec.iter().map(|x| x * x).sum::<f32>().sqrt(); if norm > 1e-12 { for x in vec.iter_mut() { *x /= norm; } } norm }",
    "func uniqueIntsPreserveOrder(nums []int) []int { seen := make(map[int]struct{}, len(nums)); res := make([]int, 0, len(nums)); for _, v := range nums { if _, ok := seen[v]; !ok { seen[v] = struct{}{}; res = append(res, v) } }; return res }",
    "interface CacheEntry<V> { value: V; expiresAt: number; } class TtlMap<K, V> { private store = new Map<K, CacheEntry<V>>(); set(k: K, v: V, ttlMs: number) { this.store.set(k, { value: v, expiresAt: Date.now() + ttlMs }); } }",
    "void transpose_square_matrix(float* mat, int n) { for (int r = 0; r < n; ++r) { for (int c = r + 1; c < n; ++c) { float tmp = mat[r * n + c]; mat[r * n + c] = mat[c * n + r]; mat[c * n + r] = tmp; } } }",
    # Round 5
    "def split_into_batches(seq: list[int], batch_len: int) -> list[list[int]]:\n    if batch_len <= 0:\n        raise ValueError('batch_len must be positive')\n    return [seq[pos : pos + batch_len] for pos in range(0, len(seq), batch_len)]",
    "UPDATE maintenance_orders SET assigned_crew = 'delta_team', priority_rank = 2 WHERE inspection_due < DATE '2026-06-01' AND completed_flag = FALSE;",
    "{\"circuit_breaker\": {\"failure_threshold\": 8, \"half_open_probes\": 2, \"cooldown_sec\": 45}, \"endpoints\": [\"rpc-01.internal\", \"rpc-02.internal\"]}",
    "<article class=\"release-note\"><header><h3>Version 2.4 Changelog</h3></header><ul><li>Reduced peak buffer allocation during streaming decode.</li><li>Added strict schema validation for manifest files.</li></ul></article>",
    "pub fn partition_slice<T, F: Fn(&T) -> bool>(items: Vec<T>, pred: F) -> (Vec<T>, Vec<T>) { let (mut yes, mut no) = (Vec::new(), Vec::new()); for it in items { if pred(&it) { yes.push(it); } else { no.push(it); } } (yes, no) }",
    "func computeChecksumHex(data []byte) string { sum := sha256.Sum256(data); return hex.EncodeToString(sum[:]) }",
    "function flattenDepth(input, maxDepth = 1) { const out = []; for (const item of input) { if (Array.isArray(item) && maxDepth > 0) out.push(...flattenDepth(item, maxDepth - 1)); else out.push(item); } return out; }",
    "#!/usr/bin/env bash\nset -euo pipefail\nSRC_DIR=\"${1:-build}\"\nfind \"$SRC_DIR\" -type f -name '*.log' -mtime +7 -print0 | xargs -0 -r gzip -9",
    # Round 6
    "def weighted_percentile(vals: list[float], wts: list[float], q: float) -> float:\n    pairs = sorted(zip(vals, wts))\n    total = sum(w for _, w in pairs)\n    cutoff = q * total\n    seen = 0.0\n    for v, w in pairs:\n        seen += w\n        if seen >= cutoff:\n            return v\n    return pairs[-1][0]",
    "SELECT machine_id, MAX(rpm_peak) AS top_rpm, MIN(oil_temp_c) AS min_temp FROM turbine_logs WHERE shift_code = 'night' GROUP BY machine_id HAVING MAX(rpm_peak) > 3200;",
    "{\"index_config\": {\"metric\": \"cosine\", \"ef_construction\": 200, \"m_links\": 16, \"quantized\": false}, \"shards\": [{\"id\": 0, \"docs\": 42000}, {\"id\": 1, \"docs\": 41850}]}",
    "<style>.card-shell { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1rem; padding: 1.25rem; border-radius: 8px; background: #f8fafc; }</style>",
    "enum ParseState { Idle, Header, Payload(usize), Done } fn advance_state(st: ParseState, byte_len: usize) -> ParseState { match st { ParseState::Idle => ParseState::Header, ParseState::Header => ParseState::Payload(byte_len), _ => ParseState::Done } }",
    "service:\n  name: telemetry-router\n  replicas: 3\n  ports:\n    - containerPort: 8080\n    - containerPort: 9090\n  env:\n    LOG_FORMAT: structured\n    FLUSH_INTERVAL_MS: 500",
    "const parseQueryString = (raw) => Object.fromEntries(raw.replace(/^\\?/, '').split('&').filter(Boolean).map((pair) => pair.split('=').map(decodeURIComponent)));",
    "CREATE INDEX idx_dispatch_route_window ON dispatch_events (route_code, scheduled_slot) WHERE cancelled_flag = FALSE;",
    # Round 7 (4 extra to reach 52 balanced passages)
    "def topological_layers(graph: dict[str, list[str]]) -> list[list[str]]:\n    indeg = {u: 0 for u in graph}\n    for nbrs in graph.values():\n        for v in nbrs:\n            indeg[v] = indeg.get(v, 0) + 1\n    frontier = sorted(u for u, d in indeg.items() if d == 0)\n    return [frontier]",
    "{\"telemetry_schema\": {\"version\": 3, \"compression\": \"zstd\", \"checksum\": \"crc32c\"}, \"retention\": {\"hot_hours\": 24, \"warm_days\": 14, \"cold_days\": 180}}",
    "<figure class=\"spark-card\"><svg viewBox=\"0 0 120 40\" role=\"img\" aria-label=\"Throughput trend\"><polyline fill=\"none\" stroke=\"#0f766e\" stroke-width=\"2\" points=\"0,32 30,24 60,26 90,14 120,8\" /></svg><figcaption>Hourly throughput</figcaption></figure>",
    "DELETE FROM stale_locks WHERE acquired_epoch < 1700000000 AND heartbeat_missed >= 3 AND owner_pid IS NOT NULL;",
)


# 52 rich, clean, generic unlabeled math passages (~24-34 whitespace tokens each).
# Round-robin interleaved across: algebra, calculus, linear algebra, probability/stats, ODE/Fourier, geometry/number theory.
# Strictly ZERO overlap (exact, substring, or 8-word shingle) with any of the 24 concepts in probe_rosetta_basis.py!
_GENERIC_MATH_CALIBRATION_PASSAGES: tuple[str, ...] = (
    # Round 1
    "Factor the cubic polynomial p(t) = t^3 - 6 t^2 + 11 t - 6 by checking p(1) = 0, obtaining (t - 1)(t - 2)(t - 3) = 0 with three distinct real roots.",
    "Evaluate the definite integral int_0^{pi/2} cos^2(u) du using the half-angle identity cos^2(u) = (1 + cos(2u)) / 2 to obtain pi / 4.",
    "Let B be an m-by-n real matrix with singular values sigma_1 >= sigma_2 >= ... >= sigma_r > 0; its Frobenius norm satisfies ||B||_F^2 = sum_{j=1}^r sigma_j^2.",
    "Suppose Z follows a standard normal distribution N(0, 1); then Y = mu + sigma * Z has mean E[Y] = mu, variance Var(Y) = sigma^2, and moment generating function exp(mu * s + 0.5 * sigma^2 * s^2).",
    "Consider the second-order homogeneous differential equation u''(t) + 4 u(t) = 0 with u(0) = 2 and u'(0) = 0; its unique solution is u(t) = 2 cos(2t).",
    "The Euclidean algorithm computes gcd(1071, 462) via 1071 = 2 * 462 + 147, 462 = 3 * 147 + 21, and 147 = 7 * 21 + 0, yielding greatest common divisor 21.",
    # Round 2
    "Solve the linear system 3x + 2y = 16 and 5x - 2y = 8 by adding both equations to obtain 8x = 24, giving x = 3 and y = 7/2.",
    "Using u-substitution with u = 1 + t^3 and du = 3 t^2 dt, the antiderivative of 3 t^2 / (1 + t^3) equals ln|1 + t^3| + C on any interval where t != -1.",
    "A real symmetric matrix H admits spectral decomposition H = V Lambda V^T where columns of V form an orthonormal eigenbasis and diagonal entries of Lambda are real eigenvalues.",
    "For binomial random variable K ~ Bin(n, p), the probability mass function equals C(n, k) p^k (1 - p)^(n - k) with expectation E[K] = n p and variance n p (1 - p).",
    "By the fundamental theorem of calculus, if F(x) = int_a^x h(s) ds for continuous h, then F'(x) = h(x) and int_a^b h(s) ds = F(b) - F(a).",
    "In an n-sided convex polygon, the interior angle sum equals (n - 2) * 180 degrees, so a regular octagon has each interior angle equal to 135 degrees.",
    # Round 3
    "Rationalize the denominator of 4 / (sqrt(7) - sqrt(3)) by multiplying top and bottom by sqrt(7) + sqrt(3), which simplifies cleanly to sqrt(7) + sqrt(3).",
    "Find the critical points of h(x) = x^3 - 12x + 5 by setting h'(x) = 3 x^2 - 12 = 0; since h''(-2) = -12 < 0 and h''(2) = 12 > 0, x = -2 is a local maximum and x = 2 is a local minimum.",
    "The operator norm ||M||_2 = sup_{||v||_2 = 1} ||M v||_2 equals the largest singular value sigma_max(M), and submultiplicativity gives ||M N||_2 <= ||M||_2 ||N||_2.",
    "Chebyshev's inequality bounds the tail deviation P(|X - mu| >= k sigma) <= 1 / k^2 for any distribution with finite mean mu and standard deviation sigma > 0.",
    "For the damped oscillator y'' + 2 zeta omega y' + omega^2 y = 0 with 0 < zeta < 1, the characteristic roots are -zeta omega +/- i omega sqrt(1 - zeta^2).",
    "By Bezout's identity, for any integers m and n not both zero, there exist integers r and s such that r m + s n = gcd(m, n).",
    # Round 4
    "Apply partial fraction decomposition to 5 / ((s - 1)(s + 4)) = A / (s - 1) + B / (s + 4); substituting s = 1 and s = -4 gives A = 1 and B = -1.",
    "Compute the directional derivative of f(x, y) = x^2 y + 3 y^3 along unit vector v = (3/5, 4/5) at point (1, 2) via D_v f = (2 x y)(3/5) + (x^2 + 9 y^2)(4/5).",
    "By the Woodbury matrix identity, (A + U C V)^(-1) = A^(-1) - A^(-1) U (C^(-1) + V A^(-1) U)^(-1) V A^(-1) whenever the required inverses exist.",
    "Let X_1, ..., X_n be independent exponential variables with rate lambda; their sample mean has mean 1 / lambda and variance 1 / (n lambda^2), while their sum follows Gamma(n, lambda).",
    "The discrete Fourier transform maps vector x of length N to X[k] = sum_{n=0}^{N-1} x[n] exp(-2 pi i k n / N), and dividing by sqrt(N) makes the transform unitary.",
    "Using the law of cosines in triangle ABC with sides a, b, c opposite angles A, B, C, we obtain c^2 = a^2 + b^2 - 2 a b cos(C).",
    # Round 5
    "Simplify the logarithmic expression 2 log_3(6) - log_3(4) = log_3(36) - log_3(4) = log_3(36 / 4) = log_3(9) = 2 using the power and quotient laws.",
    "Test convergence of the alternating p-series sum_{n=1}^inf (-1)^(n - 1) / n^p: it converges absolutely for p > 1, conditionally for 0 < p <= 1, and diverges for p <= 0.",
    "The Moore-Penrose pseudoinverse of full-column-rank matrix A is A^+ = (A^T A)^(-1) A^T, and the orthogonal projection onto col(A) equals P = A A^+.",
    "For bivariate random variables (U, V), the covariance equals Cov(U, V) = E[U V] - E[U] E[V], and the Pearson correlation rho = Cov(U, V) / (sigma_U sigma_V) lies in [-1, 1].",
    "Separate variables in dy/dt = k y (1 - y / K) to solve the logistic differential equation, obtaining y(t) = K / (1 + ((K - y_0) / y_0) exp(-k t)).",
    "Heron's formula computes the area of a triangle with side lengths a, b, c and semiperimeter s = (a + b + c) / 2 as Area = sqrt(s (s - a) (s - b) (s - c)).",
    # Round 6
    "Verify the sum of first n squares identity sum_{k=1}^n k^2 = n (n + 1) (2n + 1) / 6 by induction: adding (n + 1)^2 yields (n + 1)(n + 2)(2n + 3) / 6.",
    "Evaluate the improper integral int_1^inf x^(-3/2) dx = lim_{R -> inf} [-2 x^(-1/2)]_1^R = 0 - (-2) = 2, whereas int_1^inf x^(-1/2) dx diverges to infinity.",
    "Gershgorin's circle theorem guarantees every eigenvalue of square matrix A lies inside the union of closed disks centered at a_{ii} with radii R_i = sum_{j != i} |a_{ij}|.",
    "The Kullback-Leibler divergence D_KL(P || Q) = sum_i P(i) ln(P(i) / Q(i)) is always nonnegative by Gibbs' inequality and vanishes if and only if P equals Q.",
    "Solve the first-order linear equation y' + (1/x) y = x^2 for x > 0 using integrating factor mu(x) = x, yielding (x y)' = x^3 and y(x) = x^3 / 4 + C / x.",
    "The number of ways to partition k identical objects into m labeled nonnegative bins equals C(k + m - 1, m - 1) by the stars-and-bars bijection.",
    # Round 7
    "Expand the telescoping series sum_{k=1}^n (1 / (k (k + 1))) = sum_{k=1}^n (1/k - 1/(k + 1)) = 1 - 1 / (n + 1) = n / (n + 1), approaching 1 as n grows.",
    "Compute the Jacobian matrix of spherical coordinates (r, phi, theta) -> (r sin(phi) cos(theta), r sin(phi) sin(theta), r cos(phi)), whose determinant is r^2 sin(phi).",
    "For symmetric positive definite matrix K, the Rayleigh quotient R(v) = (v^T K v) / (v^T v) satisfies lambda_min(K) <= R(v) <= lambda_max(K) for every nonzero vector v.",
    "By the law of total variance, Var(Y) = E[Var(Y | X)] + Var(E[Y | X]), decomposing total variability into conditional within-group noise plus between-group signal.",
    "In cylindrical coordinates (rho, phi, z), the Laplacian of scalar function u equals (1/rho) d/drho (rho du/drho) + (1/rho^2) d^2u/dphi^2 + d^2u/dz^2.",
    "Euler's totient function phi(n) counts integers in {1, ..., n} coprime to n; for distinct primes p and q, phi(p q) = (p - 1)(q - 1).",
    # Round 8
    "Find all real solutions to |2x - 7| <= 5 by writing -5 <= 2x - 7 <= 5, adding 7 across all sides to get 2 <= 2x <= 12, and dividing by 2 to obtain 1 <= x <= 6.",
    "Use the power rule and quotient rule to differentiate r(t) = (t^2 + 3) / (t - 2), yielding r'(t) = (2t (t - 2) - (t^2 + 3)) / (t - 2)^2 = (t^2 - 4t - 3) / (t - 2)^2.",
    "Let P be an idempotent projection matrix satisfying P^2 = P; its eigenvalues can only equal 0 or 1, and its rank equals its trace tr(P).",
    "A geometric random variable G counting trials until the first success with probability p has P(G = k) = (1 - p)^(k - 1) p, mean 1 / p, and memoryless tail P(G > m + n | G > m) = P(G > n).",
    "By Parseval's relation for the discrete Fourier transform, sum_{n=0}^{N-1} |x[n]|^2 = (1 / N) sum_{k=0}^{N-1} |X[k]|^2, conserving signal energy across domains.",
    "The distance from point (x_0, y_0, z_0) to plane a x + b y + c z + d = 0 equals |a x_0 + b y_0 + c z_0 + d| / sqrt(a^2 + b^2 + c^2).",
    # Round 9 (4 extra to reach 52 balanced passages)
    "By Vieta's formulas for monic cubic x^3 + c_2 x^2 + c_1 x + c_0 = 0 with roots r_1, r_2, r_3, we have r_1 + r_2 + r_3 = -c_2, r_1 r_2 + r_2 r_3 + r_3 r_1 = c_1, and r_1 r_2 r_3 = -c_0.",
    "Apply Newton's method x_{n+1} = x_n - f(x_n) / f'(x_n) to f(x) = x^2 - S; each iteration updates x_{n+1} = 0.5 * (x_n + S / x_n) with quadratic convergence toward sqrt(S).",
    "For an invertible n-by-n matrix A, Cramer's rule expresses the j-th coordinate of A x = b as x_j = det(A_j) / det(A), where A_j replaces column j of A with b.",
    "Using Stirling's second kind recursion S(n, k) = k S(n - 1, k) + S(n - 1, k - 1), one counts partitions of an n-element set into k nonempty unlabeled subsets.",
)


def build_generic_code_calibration_corpus() -> list[str]:
    """Return 52 generic multi-language code/SQL/JSON/HTML calibration passages (unlabeled)."""
    return list(_GENERIC_CODE_CALIBRATION_PASSAGES)


def build_generic_math_calibration_corpus() -> list[str]:
    """Return 52 generic algebra/calculus/linear-algebra/probability calibration passages (unlabeled)."""
    return list(_GENERIC_MATH_CALIBRATION_PASSAGES)


def _word_shingles(text: str, k: int = 8) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9_]+", normalize_text_nfkc(text).lower())
    if len(words) < k:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def assert_zero_corpus_overlap_v2(
    concept_corpus: Mapping[str, Any],
    prose_passages: Sequence[str],
    code_passages: Sequence[str] = (),
    math_passages: Sequence[str] = (),
    *,
    shingle_k: int = 8,
) -> dict[str, Any]:
    """Strict disjointness gate (immune to `python -O`) across all Track A corpora.

    Verifies:
      1. Zero internal duplicates within each pool.
      2. Zero exact normalized-string overlap across ANY pair of pools.
      3. Zero substring containment between any concept snippet (`A_discover` + `B_eval`) and
         any calibration passage (`prose`, `code`, `math`).
      4. Zero `shingle_k`-word shingle overlap between any concept snippet and any calibration passage.
    """
    pools: dict[str, list[str]] = {
        "A_discover": list(concept_corpus["A_discover_texts"]),
        "B_eval": list(concept_corpus["B_eval_texts"]),
        "cal_prose": list(prose_passages),
        "cal_code": list(code_passages),
        "cal_math": list(math_passages),
    }

    norm_sets: dict[str, set[str]] = {}
    for name, texts in pools.items():
        norm_list = [normalize_text_nfkc(t).lower().strip() for t in texts]
        nset = set(norm_list)
        if len(nset) != len(norm_list):
            raise AssertionError(f"Duplicate entry detected inside pool '{name}'")
        norm_sets[name] = nset

    pool_names = list(pools.keys())
    for i in range(len(pool_names)):
        for j in range(i + 1, len(pool_names)):
            n1, n2 = pool_names[i], pool_names[j]
            inter = norm_sets[n1] & norm_sets[n2]
            if inter:
                raise AssertionError(f"Exact corpus overlap between '{n1}' and '{n2}': {list(inter)[:3]}")

    concept_norm = sorted(norm_sets["A_discover"] | norm_sets["B_eval"])
    cal_norm = sorted(norm_sets["cal_prose"] | norm_sets["cal_code"] | norm_sets["cal_math"])

    # Substring containment check
    for c_txt in concept_norm:
        if len(c_txt) < 16:
            continue
        for cal_txt in cal_norm:
            if c_txt in cal_txt or (len(cal_txt) >= 16 and cal_txt in c_txt):
                raise AssertionError(
                    f"Substring overlap violation between concept snippet and calibration passage: "
                    f"{c_txt[:80]!r} vs {cal_txt[:80]!r}"
                )

    # Shingle overlap check between concept snippets and calibration passages
    concept_shingles: set[tuple[str, ...]] = set()
    for t in concept_norm:
        concept_shingles |= _word_shingles(t, k=shingle_k)

    for cal_pool_name in ("cal_prose", "cal_code", "cal_math"):
        for t in pools[cal_pool_name]:
            sh = _word_shingles(t, k=shingle_k)
            shared = concept_shingles & sh
            if shared:
                sample = " ".join(next(iter(shared)))
                raise AssertionError(
                    f"{shingle_k}-word shingle overlap between concepts and '{cal_pool_name}': {sample!r}"
                )

    return {
        "passed": True,
        "shingle_k": int(shingle_k),
        "counts": {k: len(v) for k, v in pools.items()},
    }


def build_calibration_pools(
    *,
    regimes: Sequence[str],
    n_fit: int = 3600,
    dryrun_synthetic: bool = False,
    seed: int = 42,
    concept_corpus: Mapping[str, Any],
) -> dict[str, Any]:
    """Load & strictly verify the unlabeled calibration passage pools (`prose`, `code`, `math`)."""
    req_regimes = [str(r).strip() for r in regimes]
    for r in req_regimes:
        if r not in CALIBRATION_REGIMES:
            raise ValueError(f"Unknown calibration regime {r!r}; expected subset of {CALIBRATION_REGIMES}")

    forbidden = list(concept_corpus["A_discover_texts"]) + list(concept_corpus["B_eval_texts"])
    prose_passages, prose_src = load_neutral_calibration_corpus(
        target_tokens=int(n_fit),
        dryrun_synthetic=bool(dryrun_synthetic),
        seed=int(seed),
        forbidden_texts=forbidden,
    )

    # If WikiText-2 was unavailable offline on a full run and prose_only needs >= 3,600 tokens,
    # append clean built-in fallback prose passages so N_fit=3,600 is still met cleanly.
    prose_words = sum(max(0, len(p.split()) - 1) for p in prose_passages)
    if (not dryrun_synthetic) and prose_words < int(math.ceil(float(n_fit) * 1.15)):
        seen_p = {normalize_text_nfkc(p).lower() for p in prose_passages}
        added_fb = 0
        for extra in _EXTRA_NEUTRAL_PROSE_FALLBACK:
            norm_e = normalize_text_nfkc(extra).lower()
            if norm_e not in seen_p:
                prose_passages.append(extra)
                seen_p.add(norm_e)
                added_fb += 1
        if added_fb > 0:
            prose_src = f"{prose_src}+builtin_fallback(+{added_fb})"

    code_passages = build_generic_code_calibration_corpus()
    math_passages = build_generic_math_calibration_corpus()

    # ALWAYS verify zero overlap on the FULL corpora before any dryrun slicing!
    overlap_report = assert_zero_corpus_overlap_v2(
        concept_corpus, prose_passages, code_passages, math_passages
    )

    pools: dict[str, list[str]] = {"prose": prose_passages}
    if "mixed_60_20_20" in req_regimes:
        pools["code"] = code_passages
        pools["math"] = math_passages

    return {
        "regimes": req_regimes,
        "pools": pools,
        "prose_source": prose_src,
        "overlap_report": overlap_report,
    }


def compute_regime_token_quotas(regime: str, n_fit: int) -> dict[str, int]:
    """Compute exact per-pool aligned token quotas for `prose_only` or `mixed_60_20_20`."""
    n_tot = int(n_fit)
    if n_tot < 10:
        raise ValueError(f"n_fit must be >= 10, got {n_tot}")
    if regime == "prose_only":
        return {"prose": n_tot}
    if regime == "mixed_60_20_20":
        n_prose = int(round(0.60 * n_tot))
        n_code = int(round(0.20 * n_tot))
        n_math = n_tot - n_prose - n_code
        if n_prose <= 0 or n_code <= 0 or n_math <= 0:
            raise ValueError(f"n_fit={n_tot} too small for non-empty 60/20/20 quotas")
        return {"prose": n_prose, "code": n_code, "math": n_math}
    raise ValueError(f"Unsupported calibration regime {regime!r}")


def _align_single_pool_with_source_index(
    passages: Sequence[str],
    tok_a: Any,
    tok_b: Any,
    *,
    source_pool_map: Mapping[tuple[int, int], int] | None = None,
    max_pairs: int,
) -> dict[str, Any]:
    """Align word-end tokens across `(tok_a, tok_b)` for one pool, tracking exact passage & Source A rows."""
    ids_a_list: list[list[int]] = []
    ids_b_list: list[list[int]] = []
    pos_a_by_text: list[list[int]] = []
    pos_b_by_text: list[list[int]] = []
    passage_indices: list[int] = []
    source_rows: list[int] = []
    total_pairs = 0

    for p_idx, txt in enumerate(passages):
        if total_pairs >= max_pairs:
            break
        matches = list(re.finditer(r"\S+", txt))
        if len(matches) < 3:
            continue
        word_ends = [m.end() for m in matches[1:]]
        ids_a, map_a = _map_word_end_to_token_indices(tok_a, txt, word_ends)
        ids_b, map_b = _map_word_end_to_token_indices(tok_b, txt, word_ends)

        pa: list[int] = []
        pb: list[int] = []
        p_rows: list[int] = []
        seen_pair: set[tuple[int, int]] = set()
        for w_end in word_ends:
            if total_pairs >= max_pairs:
                break
            ta = map_a.get(w_end)
            tb = map_b.get(w_end)
            if ta is None or tb is None:
                continue
            if (ta == 0 and len(ids_a) > 1) or (tb == 0 and len(ids_b) > 1):
                continue
            if source_pool_map is not None:
                s_row = source_pool_map.get((p_idx, ta))
                if s_row is None:
                    continue
            else:
                s_row = -1
            key = (ta, tb)
            if key in seen_pair:
                continue
            seen_pair.add(key)
            pa.append(int(ta))
            pb.append(int(tb))
            p_rows.append(int(s_row))
            total_pairs += 1

        if pa:
            ids_a_list.append(ids_a)
            ids_b_list.append(ids_b)
            pos_a_by_text.append(pa)
            pos_b_by_text.append(pb)
            passage_indices.append(int(p_idx))
            source_rows.extend(p_rows)

    return {
        "n_pairs": int(total_pairs),
        "ids_a": ids_a_list,
        "ids_b": ids_b_list,
        "pos_a": pos_a_by_text,
        "pos_b": pos_b_by_text,
        "passage_indices": passage_indices,
        "source_rows": source_rows,
    }


def align_calibration_regime(
    regime: str,
    pools: Mapping[str, Sequence[str]],
    tok_a: Any,
    tok_b: Any,
    *,
    n_fit: int = 3600,
    source_pool_maps: Mapping[str, Mapping[tuple[int, int], int]] | None = None,
) -> dict[str, Any]:
    """Align unlabeled calibration tokens for `prose_only` or `mixed_60_20_20` at exact target quotas."""
    quotas = compute_regime_token_quotas(regime, n_fit)
    per_pool: dict[str, dict[str, Any]] = {}
    pool_counts: dict[str, int] = {}
    total_pairs = 0

    for pname, quota in quotas.items():
        if pname not in pools:
            raise ValueError(f"Calibration pool {pname!r} missing for regime {regime!r}")
        s_map = source_pool_maps.get(pname) if source_pool_maps is not None else None
        aligned = _align_single_pool_with_source_index(
            pools[pname], tok_a, tok_b, source_pool_map=s_map, max_pairs=quota
        )
        per_pool[pname] = aligned
        pool_counts[pname] = int(aligned["n_pairs"])
        total_pairs += int(aligned["n_pairs"])

    if total_pairs < min(32, int(n_fit)):
        raise RuntimeError(
            f"Calibration regime {regime!r} aligned only {total_pairs} pairs (requested {n_fit}; per_pool={pool_counts})"
        )
    if regime == "mixed_60_20_20":
        for pname, q in quotas.items():
            if pool_counts[pname] <= 0:
                raise RuntimeError(f"mixed_60_20_20 pool {pname!r} aligned 0 tokens (quota={q})")

    pool_fracs = {pname: float(cnt / max(1, total_pairs)) for pname, cnt in pool_counts.items()}
    return {
        "regime": regime,
        "n_fit_requested": int(n_fit),
        "n_pairs": int(total_pairs),
        "quotas": dict(quotas),
        "pool_counts": pool_counts,
        "pool_fracs": pool_fracs,
        "per_pool": per_pool,
    }


# ===========================================================================
# 3. Unified Dense + MoE (`module_list` & `fused_3d`) Weights, Router & Hooks
# ===========================================================================


def _should_norm_topk_prob(spec: LayerSpec) -> bool:
    """Resolve effective `norm_topk_prob` across HF transformers 4.x/5.x and SyntheticMoeBlock."""
    if bool(spec.norm_topk_prob):
        return True
    if bool(getattr(spec.mlp_block, "norm_topk_prob", False)):
        return True
    if spec.router is not None and bool(getattr(spec.router, "norm_topk_prob", False)):
        return True
    if "syntheticmoe" in type(spec.mlp_block).__name__.lower():
        return True
    return False


@torch.no_grad()
def extract_mlp_spec_weights_fp32_v2(
    adapter: ModelAdapter,
    layer_idx: int,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Extract unified fp32 Dense or MoE (`module_list` & `fused_3d`) weights, handling OLMoE & Qwen3-MoE."""
    spec = adapter.get_layer(layer_idx)
    if spec.pre_mlp_norm is not None:
        norm_w, norm_eps, _ = get_effective_rmsnorm_weight_fp32(spec.pre_mlp_norm)
    else:
        norm_w = torch.ones(spec.d_model, dtype=torch.float32)
        norm_eps = 1e-6

    tgt_dev = torch.device(device) if device is not None else norm_w.device
    norm_w = norm_w.to(device=tgt_dev, dtype=torch.float32)

    if spec.dense_mlp is not None:
        mlp = spec.dense_mlp
        w_gate = mlp.gate_proj.weight.detach().to(device=tgt_dev, dtype=torch.float32)  # [D, d]
        b_gate = (
            mlp.gate_proj.bias.detach().to(device=tgt_dev, dtype=torch.float32)
            if mlp.gate_proj.bias is not None
            else None
        )
        w_up = mlp.up_proj.weight.detach().to(device=tgt_dev, dtype=torch.float32)  # [D, d]
        b_up = (
            mlp.up_proj.bias.detach().to(device=tgt_dev, dtype=torch.float32)
            if mlp.up_proj.bias is not None
            else None
        )
        w_down = mlp.down_proj.weight.detach().to(device=tgt_dev, dtype=torch.float32)  # [d, D]
        w_gate_eff = w_gate * norm_w.unsqueeze(0)
        return {
            "kind": "dense",
            "experts_format": "none",
            "d_model": int(spec.d_model),
            "d_total": int(w_down.shape[1]),
            "num_experts": 1,
            "top_k": 1,
            "d_exp": int(w_down.shape[1]),
            "moe_sparsity_p0": 1.0,
            "norm_topk_prob": False,
            "act_name": spec.act_name,
            "norm_w": norm_w,
            "norm_eps": float(norm_eps),
            "W_gate": w_gate,
            "b_gate": b_gate,
            "W_up": w_up,
            "b_up": b_up,
            "W_down": w_down,
            "W_gate_eff": w_gate_eff,
        }

    if spec.is_moe and spec.experts is not None and spec.router is not None:
        n_exp = int(spec.num_experts or 0)
        d_exp = int(spec.d_exp or 0)
        d_model = int(spec.d_model)
        d_total = n_exp * d_exp
        if spec.experts_format == "fused_3d":
            gu_raw = spec.experts.gate_up_proj.detach().to(device=tgt_dev, dtype=torch.float32)
            dn_raw = spec.experts.down_proj.detach().to(device=tgt_dev, dtype=torch.float32)
            # Support both standard [E, 2*d_exp, d_model] and transposed [E, d_model, 2*d_exp]
            if gu_raw.shape[1] == 2 * d_exp and gu_raw.shape[2] == d_model:
                gu = gu_raw
            elif gu_raw.shape[1] == d_model and gu_raw.shape[2] == 2 * d_exp:
                gu = gu_raw.transpose(1, 2).contiguous()
            else:
                raise ValueError(
                    f"Layer {layer_idx} fused gate_up_proj shape {tuple(gu_raw.shape)} incompatible "
                    f"with (E={n_exp}, 2*d_exp={2*d_exp}, d_model={d_model})"
                )
            if dn_raw.shape[1] == d_model and dn_raw.shape[2] == d_exp:
                w_down_e = dn_raw
            elif dn_raw.shape[1] == d_exp and dn_raw.shape[2] == d_model:
                w_down_e = dn_raw.transpose(1, 2).contiguous()
            else:
                raise ValueError(
                    f"Layer {layer_idx} fused down_proj shape {tuple(dn_raw.shape)} incompatible "
                    f"with (E={n_exp}, d_model={d_model}, d_exp={d_exp})"
                )
            w_gate_e = gu[:, :d_exp, :].contiguous()  # [E, d_exp, d]
            w_up_e = gu[:, d_exp:, :].contiguous()  # [E, d_exp, d]
            b_gate_e = None
            b_up_e = None
        elif spec.experts_format == "module_list":
            w_gate_e = torch.stack(
                [spec.experts[e].gate_proj.weight.detach().to(device=tgt_dev, dtype=torch.float32) for e in range(n_exp)],
                dim=0,
            )
            w_up_e = torch.stack(
                [spec.experts[e].up_proj.weight.detach().to(device=tgt_dev, dtype=torch.float32) for e in range(n_exp)],
                dim=0,
            )
            w_down_e = torch.stack(
                [spec.experts[e].down_proj.weight.detach().to(device=tgt_dev, dtype=torch.float32) for e in range(n_exp)],
                dim=0,
            )
            b_gate_e = (
                torch.stack(
                    [spec.experts[e].gate_proj.bias.detach().to(device=tgt_dev, dtype=torch.float32) for e in range(n_exp)],
                    dim=0,
                )
                if spec.experts[0].gate_proj.bias is not None
                else None
            )
            b_up_e = (
                torch.stack(
                    [spec.experts[e].up_proj.bias.detach().to(device=tgt_dev, dtype=torch.float32) for e in range(n_exp)],
                    dim=0,
                )
                if spec.experts[0].up_proj.bias is not None
                else None
            )
        else:
            raise ValueError(f"Unsupported MoE experts_format={spec.experts_format!r} at layer {layer_idx}")

        w_down_flat = w_down_e.permute(1, 0, 2).reshape(d_model, d_total).contiguous()
        w_gate_flat = w_gate_e.reshape(d_total, d_model).contiguous()
        w_gate_eff = w_gate_flat * norm_w.unsqueeze(0)

        router_w = (
            spec.router.weight.detach().to(device=tgt_dev, dtype=torch.float32)
            if hasattr(spec.router, "weight") and spec.router.weight is not None
            else None
        )
        router_b = (
            spec.router.bias.detach().to(device=tgt_dev, dtype=torch.float32)
            if hasattr(spec.router, "bias") and spec.router.bias is not None
            else None
        )
        top_k = int(spec.top_k or 8)
        eff_norm_topk = _should_norm_topk_prob(spec)
        return {
            "kind": "moe",
            "experts_format": str(spec.experts_format),
            "d_model": d_model,
            "d_total": int(d_total),
            "num_experts": n_exp,
            "d_exp": d_exp,
            "top_k": top_k,
            "moe_sparsity_p0": float(top_k) / float(max(1, n_exp)),
            "norm_topk_prob": bool(eff_norm_topk),
            "act_name": spec.act_name,
            "norm_w": norm_w,
            "norm_eps": float(norm_eps),
            "W_gate_e": w_gate_e,
            "b_gate_e": b_gate_e,
            "W_up_e": w_up_e,
            "b_up_e": b_up_e,
            "W_down_e": w_down_e,
            "W_down": w_down_flat,
            "W_gate_eff": w_gate_eff,
            "router_w": router_w,
            "router_b": router_b,
            "router_mod": spec.router,
        }

    raise ValueError(f"Unsupported layer kind={spec.kind!r} at layer {layer_idx}")


@torch.no_grad()
def eval_moe_router_fp32(
    weights: Mapping[str, Any],
    u_normed: torch.Tensor,  # [N, d_model] post-RMSNorm fp32 on device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact fp32 MoE routing `(topk_w, topk_idx, router_probs)` respecting `norm_topk_prob`."""
    dev = u_normed.device
    n_exp = int(weights["num_experts"])
    top_k = min(int(weights["top_k"]), n_exp)

    if weights.get("router_w") is not None:
        r_logits = F.linear(u_normed, weights["router_w"], weights.get("router_b"))
        r_probs = F.softmax(r_logits, dim=-1)
        topk_w, topk_idx = torch.topk(r_probs, k=top_k, dim=-1)
        if bool(weights["norm_topk_prob"]):
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return topk_w, topk_idx, r_probs

    r_mod = weights["router_mod"]
    r_dev = next(r_mod.parameters()).device
    r_dtype = next(r_mod.parameters()).dtype
    r_out = r_mod(u_normed.to(device=r_dev, dtype=r_dtype))
    if isinstance(r_out, tuple) and len(r_out) >= 3:
        r_logits = r_out[0].detach().to(dev, torch.float32)
        r_probs = F.softmax(r_logits, dim=-1)
        t1, t2 = r_out[1], r_out[2]
        if t2.dtype in (torch.int64, torch.int32):
            topk_w, topk_idx = t1.detach().to(dev, torch.float32), t2.detach().to(dev, torch.long)
        else:
            topk_idx, topk_w = t1.detach().to(dev, torch.long), t2.detach().to(dev, torch.float32)
        return topk_w, topk_idx, r_probs

    r_logits = (r_out[0] if isinstance(r_out, tuple) else r_out).detach().to(dev, torch.float32)
    r_probs = F.softmax(r_logits, dim=-1)
    topk_w, topk_idx = torch.topk(r_probs, k=top_k, dim=-1)
    if bool(weights["norm_topk_prob"]):
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return topk_w, topk_idx, r_probs


@torch.no_grad()
def eval_mlp_on_pre_mlp_residuals_fp32_v2(
    weights: Mapping[str, Any],
    h_pre_mlp: torch.Tensor,
    *,
    return_routed_mask: bool = False,
    return_router_info: bool = False,
) -> Any:
    """Evaluate frozen Dense or MoE post-gating neuron activations directly from pre-MLP residuals in fp32."""
    dev = weights["norm_w"].device
    u = apply_rmsnorm_fp32(h_pre_mlp.to(device=dev, dtype=torch.float32), weights["norm_w"], weights["norm_eps"])

    if weights["kind"] == "dense":
        gate = F.linear(u, weights["W_gate"], weights.get("b_gate"))
        up = F.linear(u, weights["W_up"], weights.get("b_up"))
        acts = apply_activation_fp32(gate, weights["act_name"]) * up
        if return_routed_mask and return_router_info:
            return acts, torch.ones_like(acts, dtype=torch.bool), None
        if return_routed_mask:
            return acts, torch.ones_like(acts, dtype=torch.bool)
        if return_router_info:
            return acts, None
        return acts

    n_tok = int(u.shape[0])
    n_exp = int(weights["num_experts"])
    d_exp = int(weights["d_exp"])
    topk_w, topk_idx, r_probs = eval_moe_router_fp32(weights, u)

    out = torch.zeros((n_tok, n_exp, d_exp), device=dev, dtype=torch.float32)
    w_gate_e = weights["W_gate_e"]
    w_up_e = weights["W_up_e"]
    b_gate_e = weights.get("b_gate_e")
    b_up_e = weights.get("b_up_e")
    act_name = weights["act_name"]

    for e in torch.unique(topk_idx).tolist():
        e_i = int(e)
        mask = topk_idx == e_i
        rows, cols = torch.nonzero(mask, as_tuple=True)
        u_sub = u.index_select(0, rows.to(u.device))
        bg = None if b_gate_e is None else b_gate_e[e_i]
        bu = None if b_up_e is None else b_up_e[e_i]
        g_e = F.linear(u_sub, w_gate_e[e_i], bg)
        up_e = F.linear(u_sub, w_up_e[e_i], bu)
        a_e = apply_activation_fp32(g_e, act_name) * up_e
        out[rows, e_i, :] = a_e * topk_w[rows, cols].unsqueeze(-1)

    flat_out = out.reshape(n_tok, n_exp * d_exp)
    router_info = {"topk_idx": topk_idx, "topk_w": topk_w, "router_probs": r_probs}
    if return_routed_mask:
        routed_exp = torch.zeros((n_tok, n_exp), device=dev, dtype=torch.bool)
        routed_exp.scatter_(1, topk_idx, True)
        routed_mask = routed_exp.unsqueeze(-1).expand(n_tok, n_exp, d_exp).reshape(n_tok, n_exp * d_exp)
        if return_router_info:
            return flat_out, routed_mask, router_info
        return flat_out, routed_mask
    if return_router_info:
        return flat_out, router_info
    return flat_out


class ZeroAblateNeuronsHookV2:
    """fp32 neuron zero-ablation hook for Dense, `module_list` MoE, AND `fused_3d` MoE.

    - Dense & `module_list` MoE: bit-exact pre-hook zeroing of `down_proj` inputs in fp32.
    - `fused_3d` MoE: exact fp32 recomputed subtraction of selected neurons using the model's own
      captured `(hidden_states, top_k_index, top_k_weights)` (empty-set is bit-exact 0.0 diff).

    Separately tracks:
      - `fired_count`: number of forward passes through the hooked layer (always > 0 once invoked,
        even when `neuron_indices` is empty for the Gate-3 self-check OR when 0 tokens route into
        an ablated MoE expert!).
      - `routed_hit_count`: exact number of active (non-pad when `set_active_mask` is set) token-expert
        executions where an ablated neuron set was actually routed/applied (always 0 when empty!).
      - `expert_call_count`: number of expert-batch invocations ablated (equals `fired_count` on
        non-empty Dense).
    """

    def __init__(
        self,
        model: nn.Module | ModelAdapter,
        layer_idx: int,
        neuron_indices: Sequence[int] | torch.Tensor,
        *,
        mlp_weights: Mapping[str, Any] | None = None,
        require_fired: bool = True,
    ) -> None:
        self.adapter = _ensure_adapter(model)
        self.layer_idx = int(layer_idx)
        idx_t = (
            neuron_indices.detach().long().cpu().reshape(-1)
            if isinstance(neuron_indices, torch.Tensor)
            else torch.tensor([int(i) for i in neuron_indices], dtype=torch.long)
        )
        self.neuron_indices = torch.unique(idx_t, sorted=True)
        self.mlp_weights = mlp_weights
        self.require_fired = bool(require_fired)
        self.fired_count: int = 0
        self.routed_hit_count: int = 0
        self.expert_call_count: int = 0
        self._active_mask: torch.Tensor | None = None
        self._handles: list[Any] = []

    def set_active_mask(self, attn_mask: torch.Tensor | None) -> None:
        """Optionally supply the current batch's `[B, T]` attention mask so pad rows are excluded from `routed_hit_count`."""
        self._active_mask = attn_mask.detach().bool() if attn_mask is not None else None

    def assert_fired(self) -> None:
        """Fail loudly if the hook never fired during forward execution."""
        if self.fired_count <= 0:
            raise AssertionError(
                f"ZeroAblateNeuronsHookV2 at layer {self.layer_idx} never fired (fired_count={self.fired_count})"
            )

    def attach(self) -> "ZeroAblateNeuronsHookV2":
        if self._handles:
            raise RuntimeError("ZeroAblateNeuronsHookV2 already attached")
        self.fired_count = 0
        self.routed_hit_count = 0
        self.expert_call_count = 0
        spec = self.adapter.get_layer(self.layer_idx)

        if spec.dense_mlp is not None:
            def _dense_pre(
                mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
            ) -> tuple[tuple[Any, ...], dict[str, Any]]:
                if len(args) >= 1 and isinstance(args[0], torch.Tensor):
                    a_in = args[0]
                    self.fired_count += 1
                    if self.neuron_indices.numel() == 0:
                        a_mod = a_in.float().to(a_in.dtype)
                        return (a_mod, *args[1:]), kwargs
                    a_mod = a_in.float().clone()
                    idx_dev = self.neuron_indices.to(device=a_mod.device)
                    a_mod.index_fill_(-1, idx_dev, 0.0)
                    if self._active_mask is not None and self._active_mask.numel() == int(a_in.reshape(-1, a_in.shape[-1]).shape[0]):
                        n_toks = int(self._active_mask.sum().item())
                    else:
                        n_toks = int(a_in.reshape(-1, a_in.shape[-1]).shape[0])
                    self.routed_hit_count += n_toks
                    self.expert_call_count += 1
                    return (a_mod.to(a_in.dtype), *args[1:]), kwargs
                if "input" in kwargs and isinstance(kwargs["input"], torch.Tensor):
                    a_in = kwargs["input"]
                    self.fired_count += 1
                    if self.neuron_indices.numel() == 0:
                        new_kw = dict(kwargs)
                        new_kw["input"] = a_in.float().to(a_in.dtype)
                        return args, new_kw
                    a_mod = a_in.float().clone()
                    idx_dev = self.neuron_indices.to(device=a_mod.device)
                    a_mod.index_fill_(-1, idx_dev, 0.0)
                    if self._active_mask is not None and self._active_mask.numel() == int(a_in.reshape(-1, a_in.shape[-1]).shape[0]):
                        n_toks = int(self._active_mask.sum().item())
                    else:
                        n_toks = int(a_in.reshape(-1, a_in.shape[-1]).shape[0])
                    self.routed_hit_count += n_toks
                    self.expert_call_count += 1
                    new_kw = dict(kwargs)
                    new_kw["input"] = a_mod.to(a_in.dtype)
                    return args, new_kw
                raise RuntimeError(
                    f"ZeroAblateNeuronsHookV2 dense pre-hook at layer {self.layer_idx} received unexpected "
                    f"args={[type(a).__name__ for a in args]} kwargs={sorted(kwargs.keys())}"
                )

            self._handles.append(spec.dense_mlp.down_proj.register_forward_pre_hook(_dense_pre, with_kwargs=True))
            return self

        if spec.is_moe:
            weights = self.mlp_weights or extract_mlp_spec_weights_fp32_v2(
                self.adapter, self.layer_idx, device=_get_input_device(self.adapter)
            )
            d_exp = int(weights["d_exp"])
            by_exp: dict[int, list[int]] = defaultdict(list)
            for flat_id in self.neuron_indices.tolist():
                by_exp[int(flat_id) // d_exp].append(int(flat_id) % d_exp)
            by_exp_t = {e: torch.tensor(ms, dtype=torch.long) for e, ms in by_exp.items()}

            # Exact bit-for-bit pre-hook path for ModuleList MoE (OLMoE 4.x, SyntheticMoeBlock)
            if spec.experts_format == "module_list" and spec.experts is not None:
                def _mlp_block_fire(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                    self.fired_count += 1

                self._handles.append(spec.mlp_block.register_forward_pre_hook(_mlp_block_fire, with_kwargs=True))

                for e_i, m_idx_cpu in by_exp_t.items():
                    exp_mod = spec.experts[int(e_i)]  # type: ignore[index]

                    def _make_exp_pre(
                        idx_local: torch.Tensor,
                    ) -> Callable[..., tuple[tuple[Any, ...], dict[str, Any]]]:
                        def _exp_pre(
                            mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
                        ) -> tuple[tuple[Any, ...], dict[str, Any]]:
                            if len(args) >= 1 and isinstance(args[0], torch.Tensor):
                                a_in = args[0]
                                a_mod = a_in.float().clone()
                                a_mod.index_fill_(-1, idx_local.to(device=a_mod.device), 0.0)
                                n_toks = int(a_in.reshape(-1, a_in.shape[-1]).shape[0])
                                self.routed_hit_count += n_toks
                                self.expert_call_count += 1
                                return (a_mod.to(a_in.dtype), *args[1:]), kwargs
                            if "input" in kwargs and isinstance(kwargs["input"], torch.Tensor):
                                a_in = kwargs["input"]
                                a_mod = a_in.float().clone()
                                a_mod.index_fill_(-1, idx_local.to(device=a_mod.device), 0.0)
                                n_toks = int(a_in.reshape(-1, a_in.shape[-1]).shape[0])
                                self.routed_hit_count += n_toks
                                self.expert_call_count += 1
                                new_kw = dict(kwargs)
                                new_kw["input"] = a_mod.to(a_in.dtype)
                                return args, new_kw
                            raise RuntimeError(
                                f"ZeroAblateNeuronsHookV2 module_list pre-hook at layer {self.layer_idx} "
                                f"received unexpected args={[type(a).__name__ for a in args]} "
                                f"kwargs={sorted(kwargs.keys())}"
                            )

                        return _exp_pre

                    self._handles.append(
                        exp_mod.down_proj.register_forward_pre_hook(_make_exp_pre(m_idx_cpu), with_kwargs=True)
                    )
                return self

            # Exact fused_3d MoE path (Qwen3Moe & OLMoE transformers 5.x): capture exact
            # (hidden_states, top_k_index, top_k_weights) passed into `spec.experts`.
            if spec.experts_format == "fused_3d" and spec.experts is not None:
                captured_args: dict[str, torch.Tensor] = {}
                int_dtypes = (torch.int64, torch.int32, torch.int16, torch.uint8)

                def _fused_pre(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                    h_arg = (
                        args[0]
                        if (len(args) >= 1 and isinstance(args[0], torch.Tensor))
                        else kwargs.get("hidden_states")
                    )
                    idx_arg: torch.Tensor | None = None
                    w_arg: torch.Tensor | None = None

                    if len(args) >= 3 and isinstance(args[1], torch.Tensor) and isinstance(args[2], torch.Tensor):
                        if args[1].dtype in int_dtypes and args[2].is_floating_point():
                            idx_arg, w_arg = args[1], args[2]
                        elif args[2].dtype in int_dtypes and args[1].is_floating_point():
                            w_arg, idx_arg = args[1], args[2]

                    if idx_arg is None:
                        for k_name in (
                            "top_k_index",
                            "selected_experts",
                            "router_indices",
                            "topk_idx",
                            "expert_indices",
                        ):
                            cand = kwargs.get(k_name)
                            if isinstance(cand, torch.Tensor):
                                idx_arg = cand
                                break
                        if (
                            idx_arg is None
                            and len(args) >= 2
                            and isinstance(args[1], torch.Tensor)
                            and args[1].dtype in int_dtypes
                        ):
                            idx_arg = args[1]

                    if w_arg is None:
                        for k_name in (
                            "top_k_weights",
                            "routing_weights",
                            "router_weights",
                            "topk_weights",
                            "expert_weights",
                        ):
                            cand = kwargs.get(k_name)
                            if isinstance(cand, torch.Tensor):
                                w_arg = cand
                                break
                        if (
                            w_arg is None
                            and len(args) >= 2
                            and isinstance(args[1], torch.Tensor)
                            and args[1].is_floating_point()
                        ):
                            w_arg = args[1]

                    if not (
                        isinstance(h_arg, torch.Tensor)
                        and isinstance(idx_arg, torch.Tensor)
                        and isinstance(w_arg, torch.Tensor)
                    ):
                        raise RuntimeError(
                            f"ZeroAblateNeuronsHookV2 fused_3d pre-hook at layer {self.layer_idx} could not resolve "
                            f"(hidden_states, top_k_index, top_k_weights) from "
                            f"args={[type(a).__name__ for a in args]} kwargs={sorted(kwargs.keys())}"
                        )
                    captured_args["h"] = h_arg.detach()
                    captured_args["idx"] = idx_arg.detach()
                    captured_args["w"] = w_arg.detach()

                def _fused_post(mod: nn.Module, inp: Any, out: Any) -> Any:
                    if "h" not in captured_args:
                        raise RuntimeError(
                            f"ZeroAblateNeuronsHookV2 fused_3d post-hook ran at layer {self.layer_idx} "
                            f"without captured pre-hook arguments"
                        )
                    out_t = out[0] if isinstance(out, tuple) else out
                    dev = out_t.device
                    orig_dtype = out_t.dtype
                    orig_shape = out_t.shape
                    u_flat = captured_args["h"].to(device=dev, dtype=torch.float32).reshape(-1, weights["d_model"])
                    topk_idx_raw = captured_args["idx"].to(device=dev, dtype=torch.long)
                    topk_w_raw = captured_args["w"].to(device=dev, dtype=torch.float32)
                    topk_idx = topk_idx_raw.reshape(-1, topk_idx_raw.shape[-1])
                    topk_w = topk_w_raw.reshape(-1, topk_w_raw.shape[-1])

                    subtract = torch.zeros_like(u_flat)
                    active_flat: torch.Tensor | None = None
                    if self._active_mask is not None and int(self._active_mask.numel()) == int(u_flat.shape[0]):
                        active_flat = self._active_mask.reshape(-1).to(device=dev)
                    for e_i, m_idx_cpu in by_exp_t.items():
                        mask = topk_idx == e_i
                        if not bool(mask.any().item()):
                            continue
                        rows, cols = torch.nonzero(mask, as_tuple=True)
                        u_sub = u_flat.index_select(0, rows)
                        w_g_e = weights["W_gate_e"][e_i]
                        w_u_e = weights["W_up_e"][e_i]
                        w_d_e = weights["W_down_e"][e_i]
                        wg = w_g_e.index_select(0, m_idx_cpu.to(device=w_g_e.device)).to(dev)
                        wu = w_u_e.index_select(0, m_idx_cpu.to(device=w_u_e.device)).to(dev)
                        wd = w_d_e.index_select(1, m_idx_cpu.to(device=w_d_e.device)).to(dev)
                        a_sub = apply_activation_fp32(F.linear(u_sub, wg), weights["act_name"]) * F.linear(u_sub, wu)
                        a_sub = a_sub * topk_w[rows, cols].unsqueeze(-1)
                        subtract.index_add_(0, rows, a_sub @ wd.transpose(0, 1))
                        if active_flat is not None:
                            self.routed_hit_count += int(active_flat.index_select(0, rows).sum().item())
                        else:
                            self.routed_hit_count += int(rows.numel())
                        self.expert_call_count += 1

                    captured_args.clear()
                    self.fired_count += 1
                    new_out = (out_t.float() - subtract.reshape(orig_shape)).to(orig_dtype)
                    return (new_out, *out[1:]) if isinstance(out, tuple) else new_out

                self._handles.append(spec.experts.register_forward_pre_hook(_fused_pre, with_kwargs=True))
                self._handles.append(spec.experts.register_forward_hook(_fused_post))
                return self

            raise ValueError(f"Unsupported MoE experts_format={spec.experts_format!r} for ZeroAblateNeuronsHookV2")

        raise ValueError(f"ZeroAblateNeuronsHookV2 unsupported layer kind {spec.kind!r}")

    def remove(self) -> None:
        for h in reversed(self._handles):
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "ZeroAblateNeuronsHookV2":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()
        if exc_type is None and self.require_fired:
            self.assert_fired()


# ===========================================================================
# 4. Statistical Helpers, ROSETTA-v2 Scoring & MoE Expert-Routing Overlap
# ===========================================================================


def safe_wilcoxon_signed_rank(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank test (`x - y`), safely handling all-zero differences & JSON finiteness."""
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    if xa.shape != ya.shape:
        raise ValueError(f"Wilcoxon inputs shape mismatch: {xa.shape} vs {ya.shape}")
    if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))):
        raise ValueError("Wilcoxon inputs contain NaN or Inf")
    n = int(xa.shape[0])
    if n < 2:
        return {
            "n_pairs": n,
            "n_nonzero": 0,
            "mean_diff": float(np.mean(xa - ya)) if n > 0 else 0.0,
            "median_diff": float(np.median(xa - ya)) if n > 0 else 0.0,
            "stat": None,
            "p_two_sided": None,
            "p_greater": None,
        }

    diff = xa - ya
    nz = diff[np.abs(diff) > 1e-15]
    n_nz = int(nz.shape[0])
    mean_d = float(np.mean(diff))
    med_d = float(np.median(diff))
    if n_nz == 0:
        return {
            "n_pairs": n,
            "n_nonzero": 0,
            "mean_diff": mean_d,
            "median_diff": med_d,
            "stat": 0.0,
            "p_two_sided": 1.0,
            "p_greater": 1.0,
        }

    res_two = wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
    res_gt = wilcoxon(nz, alternative="greater", zero_method="wilcox")
    return {
        "n_pairs": n,
        "n_nonzero": n_nz,
        "mean_diff": mean_d,
        "median_diff": med_d,
        "stat": _finite_or_none(res_two.statistic),
        "p_two_sided": _finite_or_none(res_two.pvalue),
        "p_greater": _finite_or_none(res_gt.pvalue),
    }


@torch.no_grad()
def compute_prose_hub_experts(
    b_weights: Mapping[str, Any],
    z_b_prose: torch.Tensor,  # [N, d_B]
    *,
    top_n: int | None = None,
) -> dict[str, Any]:
    """Identify neutral-prose hub experts strictly from unlabeled prose routing frequencies."""
    if str(b_weights.get("kind", "dense")) != "moe":
        return {"is_moe": False, "hub_expert_ids": [], "routing_freq": []}

    dev = b_weights["norm_w"].device
    n_exp = int(b_weights["num_experts"])
    top_k = int(b_weights["top_k"])
    u = apply_rmsnorm_fp32(z_b_prose.to(device=dev, dtype=torch.float32), b_weights["norm_w"], b_weights["norm_eps"])
    _, topk_idx, _ = eval_moe_router_fp32(b_weights, u)

    counts = torch.zeros(n_exp, device=dev, dtype=torch.float32)
    ones = torch.ones_like(topk_idx, dtype=torch.float32)
    counts.scatter_add_(0, topk_idx.reshape(-1), ones.reshape(-1))
    freqs = (counts / float(max(1, int(u.shape[0])))).detach().cpu()

    k_hub = int(top_n) if top_n is not None else max(1, min(top_k, max(1, n_exp // 4)))
    k_hub = min(k_hub, n_exp)
    top_vals, top_ids = torch.topk(freqs, k=k_hub, largest=True)
    return {
        "is_moe": True,
        "n_prose_tokens": int(u.shape[0]),
        "k_hub": int(k_hub),
        "uniform_expected_freq": float(top_k) / float(max(1, n_exp)),
        "hub_expert_ids": [int(e) for e in top_ids.tolist()],
        "hub_expert_freqs": [round(float(v), 5) for v in top_vals.tolist()],
        "max_routing_freq": float(freqs.max().item()),
        "routing_freq": [float(v) for v in freqs.tolist()],
    }


@torch.no_grad()
def score_rosetta_v2_methods(
    *,
    prototypes_A: torch.Tensor,  # [K, d_A]
    w_down_A_unit: torch.Tensor,  # [d_A]
    w_gate_eff_A_unit: torch.Tensor,  # [d_A]
    anchor_neutral_act_A: torch.Tensor,  # [N_fit]
    proc_map: ProcrustesMap,
    rand_R: torch.Tensor,  # [d_B, d_A]
    b_weights: Mapping[str, Any],
    b_neutral_mean: torch.Tensor,  # [D_B]
    b_neutral_std: torch.Tensor,  # [D_B]
    b_neutral_acts_centered_norm: torch.Tensor,  # [N_fit, D_B]
    b_w_down_unit: torch.Tensor,  # [d_B, D_B]
    b_w_gate_eff_unit: torch.Tensor,  # [D_B, d_B]
    return_aux: bool = False,
) -> dict[str, torch.Tensor] | tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Score EVERY neuron m in Model B with ZERO concept-corpus forward passes on B.

    Methods:
      - `rosetta_atlas_k8`      : order_stat(delta_proto) * max(0, cos(w_down_B, R w_down_A))
      - `rosetta_z_standardized`: order_stat((a_b - mu_bg) / std_bg.clamp_min(1e-2)) * max(0, cos_down)
      - `rosetta_gate_cone_only`: order_stat(delta_proto)
      - `centroid_k1`           : delta_centroid * max(0, cos_down)
      - `static_w_down`         : cos(w_down_B, R w_down_A)
      - `static_w_gate`         : cos(w_gate_eff_B, R w_gate_eff_A)
      - `dravid_neutral_corr`   : Pearson correlation on N_fit aligned unlabeled tokens
      - `shuffled_r`            : rosetta_atlas_k8 using Haar-random orthogonal `rand_R`
    """
    dev = b_weights["norm_w"].device
    is_moe = str(b_weights.get("kind", "dense")) == "moe"
    protos = prototypes_A.to(device=dev, dtype=torch.float32)  # [K, d_A]
    R_dev = proc_map.R.to(device=dev, dtype=torch.float32)  # [d_B, d_A]
    mu_bg = b_neutral_mean.to(device=dev, dtype=torch.float32)  # [D_B]
    std_bg = b_neutral_std.to(device=dev, dtype=torch.float32).clamp_min(1e-2)  # [D_B]

    def _compute_order_stats(
        h_b_pts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if is_moe:
            a_b, routed, r_info = eval_mlp_on_pre_mlp_residuals_fp32_v2(
                b_weights, h_b_pts, return_routed_mask=True, return_router_info=True
            )
            raw_diff = a_b - mu_bg.unsqueeze(0)
            delta = torch.where(routed, raw_diff, torch.zeros_like(a_b))
            delta_z = torch.where(routed, raw_diff / std_bg.unsqueeze(0), torch.zeros_like(a_b))
            sorted_desc, _ = torch.sort(delta, dim=0, descending=True)
            sorted_desc_z, _ = torch.sort(delta_z, dim=0, descending=True)
            moe_ord_idx = max(1, int(sorted_desc.shape[0]) // 2) - 1
            mean_rprob = r_info["router_probs"].mean(dim=0).detach().cpu() if r_info is not None else None
            return sorted_desc[moe_ord_idx], sorted_desc_z[moe_ord_idx], mean_rprob

        a_b = eval_mlp_on_pre_mlp_residuals_fp32_v2(b_weights, h_b_pts)
        raw_diff = a_b - mu_bg.unsqueeze(0)
        delta_z = raw_diff / std_bg.unsqueeze(0)
        sorted_asc, _ = torch.sort(raw_diff, dim=0)
        sorted_asc_z, _ = torch.sort(delta_z, dim=0)
        ord_idx = 1 if sorted_asc.shape[0] >= 2 else 0
        return sorted_asc[ord_idx], sorted_asc_z[ord_idx], None

    # 1. Push K=8 prototypes through Procrustes map (exact spread-matched push mode)
    h_B_protos = map_key(protos, proc_map, mode="push")  # [K, d_B]
    order_stat, order_stat_z, proto_rprobs = _compute_order_stats(h_B_protos)

    # 2. Write-vector cosine: cos(w_down_B[:, m], R @ w_down_A)
    w_down_A_proj = F.normalize(R_dev @ w_down_A_unit.to(dev, torch.float32), dim=0, eps=1e-12)
    cos_down = (w_down_A_proj.unsqueeze(0) @ b_w_down_unit.to(dev, torch.float32)).squeeze(0)  # [D_B]
    pos_cos_down = cos_down.clamp_min(0.0)

    score_rosetta_k8 = order_stat.clamp_min(0.0) * pos_cos_down + 1e-9 * order_stat
    score_rosetta_z = order_stat_z.clamp_min(0.0) * pos_cos_down + 1e-9 * order_stat_z
    score_gate_cone = order_stat

    # 3. Static weight baselines
    score_static_down = cos_down
    w_gate_A_proj = F.normalize(R_dev @ w_gate_eff_A_unit.to(dev, torch.float32), dim=0, eps=1e-12)
    score_static_gate = b_w_gate_eff_unit.to(dev, torch.float32) @ w_gate_A_proj  # [D_B]

    # 4. Centroid K=1 baseline
    centroid_A = protos.mean(dim=0, keepdim=True)  # [1, d_A]
    h_B_centroid = map_key(centroid_A, proc_map, mode="push")
    centroid_rprobs: torch.Tensor | None = None
    if is_moe:
        a_B_c_raw, routed_c, r_info_c = eval_mlp_on_pre_mlp_residuals_fp32_v2(
            b_weights, h_B_centroid, return_routed_mask=True, return_router_info=True
        )
        delta_centroid = torch.where(
            routed_c.squeeze(0), a_B_c_raw.squeeze(0) - mu_bg, torch.zeros_like(mu_bg)
        )
        centroid_rprobs = r_info_c["router_probs"].mean(dim=0).detach().cpu() if r_info_c is not None else None
    else:
        a_B_c_raw = eval_mlp_on_pre_mlp_residuals_fp32_v2(b_weights, h_B_centroid)
        delta_centroid = a_B_c_raw.squeeze(0) - mu_bg
    score_centroid_k1 = delta_centroid.clamp_min(0.0) * pos_cos_down + 1e-9 * delta_centroid

    # 5. Dravid-style unlabeled correlation baseline
    a_n = anchor_neutral_act_A.to(device=b_neutral_acts_centered_norm.device, dtype=torch.float32)
    a_n_c = a_n - a_n.mean()
    a_n_norm = torch.linalg.norm(a_n_c)
    if float(a_n_norm.item()) > 1e-8:
        a_n_u = a_n_c / a_n_norm
        score_dravid = (a_n_u.unsqueeze(0) @ b_neutral_acts_centered_norm).squeeze(0)
    else:
        score_dravid = torch.zeros(b_neutral_acts_centered_norm.shape[1], dtype=torch.float32)

    # 6. Shuffled-R (Haar-random orthogonal control)
    rand_R_dev = rand_R.to(device=dev, dtype=torch.float32)
    rand_map = ProcrustesMap(
        R=rand_R_dev,
        mu_A=proc_map.mu_A.to(dev),
        mu_B=proc_map.mu_B.to(dev),
        s_pk=proc_map.s_pk,
        s_pull=proc_map.s_pull,
        s_push=proc_map.s_push,
        d_A=proc_map.d_A,
        d_B=proc_map.d_B,
        n_train=proc_map.n_train,
        rank=proc_map.rank,
        kind="random_orth",
    )
    h_B_rand = map_key(protos, rand_map, mode="push")
    order_stat_rand, _, rand_rprobs = _compute_order_stats(h_B_rand)
    w_down_rand_proj = F.normalize(rand_R_dev @ w_down_A_unit.to(dev, torch.float32), dim=0, eps=1e-12)
    cos_down_rand = (w_down_rand_proj.unsqueeze(0) @ b_w_down_unit.to(dev, torch.float32)).squeeze(0)
    score_shuffled_r = order_stat_rand.clamp_min(0.0) * cos_down_rand.clamp_min(0.0) + 1e-9 * order_stat_rand

    scores_out = {
        "rosetta_atlas_k8": score_rosetta_k8.detach().cpu(),
        "rosetta_z_standardized": score_rosetta_z.detach().cpu(),
        "rosetta_gate_cone_only": score_gate_cone.detach().cpu(),
        "centroid_k1": score_centroid_k1.detach().cpu(),
        "static_w_down": score_static_down.detach().cpu(),
        "static_w_gate": score_static_gate.detach().cpu(),
        "dravid_neutral_corr": score_dravid.detach().cpu(),
        "shuffled_r": score_shuffled_r.detach().cpu(),
    }
    if not return_aux:
        return scores_out
    aux = {
        "proto_router_probs": proto_rprobs,
        "centroid_router_probs": centroid_rprobs,
        "rand_router_probs": rand_rprobs,
    }
    return scores_out, aux


def compute_moe_expert_overlap(
    method_scores: torch.Tensor,  # [E * d_exp]
    oracle_scores: torch.Tensor,  # [E * d_exp]
    top5_neurons: Sequence[int],
    *,
    num_experts: int,
    d_exp: int,
    prose_hub_experts: Sequence[int],
    k_exp: int = 8,
    tiebreak_router_probs: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Compute exact MoE expert-routing overlap against `oracle_b_native` & prose-hub exposure."""
    e_cnt = int(num_experts)
    k_eff = min(int(k_exp), e_cnt)

    def _rank_experts(sc_flat: torch.Tensor, r_probs: torch.Tensor | None) -> list[int]:
        sc_2d = sc_flat.detach().float().cpu().view(e_cnt, int(d_exp))
        exp_max = sc_2d.max(dim=-1).values
        if r_probs is not None and r_probs.numel() == e_cnt:
            # Tiny tie-breaker strictly among zero-scored / unrouted experts using actual router probs
            exp_rank_score = exp_max + 1e-12 * r_probs.detach().float().cpu()
        else:
            exp_rank_score = exp_max + 1e-12 * sc_2d.mean(dim=-1)
        return [int(x) for x in torch.topk(exp_rank_score, k=k_eff, largest=True).indices.tolist()]

    oracle_top8 = _rank_experts(oracle_scores, None)
    method_top8 = _rank_experts(method_scores, tiebreak_router_probs)

    s_ora = set(oracle_top8)
    s_met = set(method_top8)
    union_sz = len(s_ora | s_met)
    jacc = float(len(s_ora & s_met) / union_sz) if union_sz > 0 else 0.0

    top5_exp = [int(n) // int(d_exp) for n in top5_neurons]
    top5_local = [int(n) % int(d_exp) for n in top5_neurons]
    top1_exp = top5_exp[0] if top5_exp else method_top8[0]
    oracle_top1 = int(torch.argmax(oracle_scores).item()) // int(d_exp)

    hub_set = {int(e) for e in prose_hub_experts}
    frac_hub = float(np.mean([1.0 if e in hub_set else 0.0 for e in top5_exp])) if top5_exp else 0.0

    return {
        "top5_experts_B": top5_exp,
        "top5_local_neurons_B": top5_local,
        "top8_experts_B": method_top8,
        "oracle_top8_experts_B": oracle_top8,
        "top8_expert_jaccard": jacc,
        "top1_expert_hit_rate": 1.0 if top1_exp == oracle_top1 else 0.0,
        "top1_in_oracle_top8_rate": 1.0 if top1_exp in s_ora else 0.0,
        "frac_ported_in_prose_hub_experts": frac_hub,
    }


# ===========================================================================
# 5. Exact Identical-Batch Causal Ablation & Gate-3 Self-Check
# ===========================================================================


def build_canonical_padded_batches(
    tokenizer: Any,
    texts: Sequence[str],
    *,
    device: torch.device,
    batch_size: int = 33,
) -> list[dict[str, Any]]:
    """Build ONE frozen list of `(inp, attn, orig_lens)` tensors reused by clean + ALL ablated methods."""
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    encoded = [list(tokenizer(t, add_special_tokens=True)["input_ids"]) for t in texts]
    bs = max(1, int(batch_size))
    batches: list[dict[str, Any]] = []
    for start in range(0, len(encoded), bs):
        batch_ids = encoded[start : min(len(encoded), start + bs)]
        b_sz = len(batch_ids)
        orig_lens = [len(ids) for ids in batch_ids]
        max_len = max(orig_lens)
        inp = torch.full((b_sz, max_len), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((b_sz, max_len), dtype=torch.long, device=device)
        for bi, ids in enumerate(batch_ids):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            attn[bi, : len(ids)] = 1
        batches.append({"inp": inp, "attn": attn, "orig_lens": orig_lens})
    return batches


@torch.no_grad()
def compute_mean_next_token_logprob_from_batches(
    model: nn.Module,
    batches: Sequence[Mapping[str, Any]],
    *,
    hook: Any | None = None,
) -> list[float]:
    """Compute exact fp32 mean next-token log-prob over content tokens `t >= 1` on frozen canonical batches."""
    out_lps: list[float] = []
    if hook is not None:
        hook.attach()
    try:
        for batch in batches:
            inp = batch["inp"]
            attn = batch["attn"]
            orig_lens = batch["orig_lens"]
            if hook is not None and hasattr(hook, "set_active_mask"):
                hook.set_active_mask(attn)
            out = _forward_with_optional_kwargs(model, inp, attention_mask=attn, use_cache=False)
            logits = _extract_logits_from_output(out)
            for bi, slen in enumerate(orig_lens):
                if slen < 2:
                    out_lps.append(0.0)
                    continue
                t0 = 1 if slen > 2 else 0
                pred_logits = logits[bi, t0 : slen - 1, :].float()
                targets = inp[bi, t0 + 1 : slen].to(pred_logits.device)
                log_probs = F.log_softmax(pred_logits, dim=-1)
                tok_lps = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                out_lps.append(float(tok_lps.mean().item()))
        if hook is not None and len(batches) > 0 and hasattr(hook, "assert_fired"):
            hook.assert_fired()
    finally:
        if hook is not None:
            hook.remove()
    return out_lps


@torch.no_grad()
def run_gate3_empty_ablation_self_check(
    model: nn.Module,
    adapter: ModelAdapter,
    layer_idx: int,
    batches: Sequence[Mapping[str, Any]],
    *,
    b_weights: Mapping[str, Any],
    clean_lps: Sequence[float] | None = None,
    tol: float = 1e-5,
) -> dict[str, Any]:
    """Gate-3 runtime self-check: empty-set ablation on IDENTICAL batches must match clean within `tol`."""
    ref_lps = (
        list(clean_lps)
        if clean_lps is not None
        else compute_mean_next_token_logprob_from_batches(model, batches, hook=None)
    )
    empty_hook = ZeroAblateNeuronsHookV2(
        adapter, layer_idx, [], mlp_weights=b_weights, require_fired=True
    )
    empty_lps = compute_mean_next_token_logprob_from_batches(model, batches, hook=empty_hook)
    if len(ref_lps) != len(empty_lps):
        raise AssertionError(f"Gate-3 length mismatch: clean={len(ref_lps)} vs empty_hook={len(empty_lps)}")
    diffs = [abs(float(a) - float(b)) for a, b in zip(ref_lps, empty_lps)]
    max_diff = max(diffs) if diffs else 0.0
    if empty_hook.fired_count != len(batches):
        raise AssertionError(
            f"Gate-3 empty hook fired_count={empty_hook.fired_count} != n_batches={len(batches)}"
        )
    if empty_hook.routed_hit_count != 0:
        raise AssertionError(
            f"Gate-3 empty hook must have routed_hit_count == 0, got {empty_hook.routed_hit_count}"
        )
    if (not math.isfinite(max_diff)) or max_diff > float(tol):
        raise AssertionError(
            f"Gate-3 identical-batch empty-ablation check FAILED at layer {layer_idx}: "
            f"max_abs_diff={max_diff:.3e} > tol={tol:.3e}"
        )
    return {
        "passed": True,
        "layer_idx": int(layer_idx),
        "max_abs_diff": float(max_diff),
        "tol": float(tol),
        "hook_fired_count": int(empty_hook.fired_count),
        "routed_hit_count": int(empty_hook.routed_hit_count),
    }


# ===========================================================================
# 6. Stage 1 (Source A, Target-Agnostic Cacheable) & Stage 2 (Multi-Target B)
# ===========================================================================


@torch.no_grad()
def _scan_concept_snippets_max_acts_v2(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    layers: Sequence[int],
    *,
    capture_peak_pre_mlp: bool = False,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Run one forward pass over concept snippets, returning max post-gating activations per snippet."""
    adapter = _ensure_adapter(model)
    in_dev = _get_input_device(adapter)
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    layer_list = sorted({int(l) for l in layers})
    mlp_weights = {l: extract_mlp_spec_weights_fp32_v2(adapter, l, device=in_dev) for l in layer_list}

    encoded = [list(tokenizer(t, add_special_tokens=True)["input_ids"]) for t in texts]
    n_texts = len(texts)

    max_acts: dict[int, list[torch.Tensor]] = {l: [] for l in layer_list}
    argmax_pos: dict[int, list[torch.Tensor]] = {l: [] for l in layer_list}
    pre_mlp_per_snippet: dict[int, list[torch.Tensor]] = {l: [] for l in layer_list}

    for start in range(0, n_texts, batch_size):
        end = min(n_texts, start + batch_size)
        batch_ids = encoded[start:end]
        b_sz = len(batch_ids)
        orig_lens = [len(ids) for ids in batch_ids]
        max_len = max(orig_lens)

        inp = torch.full((b_sz, max_len), pad_id, dtype=torch.long, device=in_dev)
        attn = torch.zeros((b_sz, max_len), dtype=torch.long, device=in_dev)
        for bi, ids in enumerate(batch_ids):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=in_dev)
            attn[bi, : len(ids)] = 1

        cap = ResidualCaptureHook(adapter, layers=layer_list, site="pre_mlp", positions=None, to_cpu=False)
        with cap:
            _forward_with_optional_kwargs(model, inp, attention_mask=attn, use_cache=False)

        for l_idx in layer_list:
            h_full = cap.captured[l_idx]  # [B, T, d]
            w_l = mlp_weights[l_idx]
            for bi, slen in enumerate(orig_lens):
                t_start = 1 if slen > 1 else 0
                h_seq = h_full[bi, t_start:slen, :]
                a_seq = eval_mlp_on_pre_mlp_residuals_fp32_v2(w_l, h_seq)
                mx_vals, mx_idx = a_seq.max(dim=0)
                max_acts[l_idx].append(mx_vals.detach().cpu())
                argmax_pos[l_idx].append((mx_idx + t_start).detach().cpu().to(torch.int16))
                if capture_peak_pre_mlp:
                    pre_mlp_per_snippet[l_idx].append(h_full[bi, :slen, :].detach().float().cpu())

    return {
        "max_acts": {l: torch.stack(v, dim=0) for l, v in max_acts.items()},
        "argmax_pos": {l: torch.stack(v, dim=0) for l, v in argmax_pos.items()},
        "pre_mlp_per_snippet": pre_mlp_per_snippet if capture_peak_pre_mlp else {},
    }


@torch.no_grad()
def _capture_source_a_pool_word_ends(
    model_a: nn.Module,
    tok_a: Any,
    passages: Sequence[str],
    *,
    layers_a: Sequence[int],
    anchor_ids_by_layer: Mapping[int, Sequence[int]],
    batch_size: int = 16,
) -> dict[str, Any]:
    """Capture Source A `pre_mlp` and anchor-neuron acts at ALL valid word-end tokens of one pool.

    Target-agnostic: any Target B tokenizer can later index `(passage_idx, tok_idx_a)` in O(1)
    without ever reloading Source A!
    """
    adapter = _ensure_adapter(model_a)
    in_dev = _get_input_device(adapter)
    pad_id = int(getattr(tok_a, "pad_token_id", 0) or 0)
    layer_list = sorted({int(l) for l in layers_a})
    mlp_weights = {l: extract_mlp_spec_weights_fp32_v2(adapter, l, device=in_dev) for l in layer_list}
    anchor_idx_t = {
        l: torch.tensor([int(i) for i in anchor_ids_by_layer[l]], dtype=torch.long, device=in_dev)
        for l in layer_list
    }

    encoded_rows: list[tuple[int, list[int], list[int]]] = []
    pos_to_row: dict[tuple[int, int], int] = {}
    cur_row = 0
    for p_idx, txt in enumerate(passages):
        matches = list(re.finditer(r"\S+", txt))
        if len(matches) < 3:
            continue
        word_ends = [m.end() for m in matches[1:]]
        ids_a, map_a = _map_word_end_to_token_indices(tok_a, txt, word_ends)
        valid_ta = sorted({int(ta) for ta in map_a.values() if not (ta == 0 and len(ids_a) > 1)})
        if not valid_ta:
            continue
        for ta in valid_ta:
            pos_to_row[(int(p_idx), int(ta))] = cur_row
            cur_row += 1
        encoded_rows.append((int(p_idx), ids_a, valid_ta))

    pre_chunks: dict[int, list[torch.Tensor]] = {l: [] for l in layer_list}
    act_chunks: dict[int, list[torch.Tensor]] = {l: [] for l in layer_list}

    for start in range(0, len(encoded_rows), batch_size):
        batch = encoded_rows[start : min(len(encoded_rows), start + batch_size)]
        b_sz = len(batch)
        max_len = max(len(ids) for _, ids, _ in batch)
        inp = torch.full((b_sz, max_len), pad_id, dtype=torch.long, device=in_dev)
        attn = torch.zeros((b_sz, max_len), dtype=torch.long, device=in_dev)
        for bi, (_, ids, _) in enumerate(batch):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=in_dev)
            attn[bi, : len(ids)] = 1

        cap = ResidualCaptureHook(adapter, layers=layer_list, site="pre_mlp", positions=None, to_cpu=False)
        with cap:
            _forward_with_optional_kwargs(model_a, inp, attention_mask=attn, use_cache=False)

        for l_idx in layer_list:
            h_full = cap.captured[l_idx]  # [B, T, d_A]
            sel_rows = []
            for bi, (_, _, valid_ta) in enumerate(batch):
                p_t = torch.tensor(valid_ta, dtype=torch.long, device=h_full.device)
                sel_rows.append(h_full[bi].index_select(0, p_t))
            h_sel = torch.cat(sel_rows, dim=0)  # [M, d_A]
            pre_chunks[l_idx].append(h_sel.detach().cpu().float())

            # Evaluate ONLY the discovered anchor neurons (tiny [M, <=72] tensor!)
            w_l = mlp_weights[l_idx]
            idx_a = anchor_idx_t[l_idx]
            u_sel = apply_rmsnorm_fp32(h_sel, w_l["norm_w"], w_l["norm_eps"])
            if w_l["kind"] == "dense":
                wg_sub = w_l["W_gate"].index_select(0, idx_a)
                wu_sub = w_l["W_up"].index_select(0, idx_a)
                bg_sub = None if w_l.get("b_gate") is None else w_l["b_gate"].index_select(0, idx_a)
                bu_sub = None if w_l.get("b_up") is None else w_l["b_up"].index_select(0, idx_a)
                a_sub = apply_activation_fp32(F.linear(u_sel, wg_sub, bg_sub), w_l["act_name"]) * F.linear(
                    u_sel, wu_sub, bu_sub
                )
            else:
                a_full = eval_mlp_on_pre_mlp_residuals_fp32_v2(w_l, h_sel)
                a_sub = a_full.index_select(1, idx_a)
            act_chunks[l_idx].append(a_sub.detach().cpu().float())

    return {
        "n_rows": int(cur_row),
        "pos_to_row": pos_to_row,
        "pre_mlp": {l: torch.cat(v, dim=0) for l, v in pre_chunks.items()},
        "anchor_acts": {l: torch.cat(v, dim=0) for l, v in act_chunks.items()},
    }


@torch.no_grad()
def run_source_a_stage(
    model_a: nn.Module,
    tok_a: Any,
    *,
    model_a_id: str,
    concept_corpus: Mapping[str, Any],
    cal_pools: Mapping[str, Sequence[str]],
    layers_a: Sequence[int],
    top_n_anchors: int = 3,
    k_prototypes: int = 8,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Stage 1: Target-agnostic Source A anchor discovery + calibration pool extraction (run ONCE!)."""
    adapter_a = _ensure_adapter(model_a)
    layer_list = sorted({int(l) for l in layers_a})

    # 1. Concept discovery scan on A_discover (480 snippets, ONE pass!)
    scan_a = _scan_concept_snippets_max_acts_v2(
        model_a,
        tok_a,
        concept_corpus["A_discover_texts"],
        layer_list,
        capture_peak_pre_mlp=True,
        batch_size=batch_size,
    )

    # 2. Identify top-3 monosemantic anchor neurons per concept FIRST so calibration pool capture
    #    stores ONLY those <=72 anchor columns per layer!
    discovered_ids_by_layer: dict[int, dict[str, list[tuple[int, float, float]]]] = {}
    unique_anchor_ids_by_layer: dict[int, list[int]] = {}
    for l_idx in layer_list:
        max_mat = scan_a["max_acts"][l_idx]  # [N_a, D_A]
        discovered_ids_by_layer[l_idx] = {}
        uniq_set: set[int] = set()
        for cname in concept_corpus["concepts"]:
            idx_spec = concept_corpus["A_discover_indices"][cname]
            pos_idx = idx_spec["pos"]
            neg_idx = idx_spec["neg"]
            all_idx = pos_idx + neg_idx
            labels = np.array([1] * len(pos_idx) + [0] * len(neg_idx), dtype=np.int64)

            aurocs = vectorized_auroc_fp32(max_mat[all_idx], labels)
            pos_mean = max_mat[pos_idx].mean(dim=0)
            neg_mean = max_mat[neg_idx].mean(dim=0)
            neg_std = max_mat[neg_idx].std(dim=0).clamp_min(1e-2)
            z_margin = (pos_mean - neg_mean) / neg_std
            rank_score = aurocs + 1e-4 * torch.tanh(z_margin / 10.0)
            top_neurons = torch.topk(
                rank_score, k=min(int(top_n_anchors), int(aurocs.shape[0])), largest=True
            ).indices.tolist()

            entries = [(int(n), float(aurocs[int(n)].item()), float(z_margin[int(n)].item())) for n in top_neurons]
            discovered_ids_by_layer[l_idx][cname] = entries
            uniq_set.update(n for n, _, _ in entries)
        unique_anchor_ids_by_layer[l_idx] = sorted(uniq_set)

    # 3. Capture Source A word-end states & anchor acts on each calibration pool (`prose`, `code`, `math`) ONCE!
    pool_captures: dict[str, dict[str, Any]] = {}
    for pname, passages in cal_pools.items():
        pool_captures[pname] = _capture_source_a_pool_word_ends(
            model_a,
            tok_a,
            passages,
            layers_a=layer_list,
            anchor_ids_by_layer=unique_anchor_ids_by_layer,
            batch_size=batch_size,
        )

    # 4. Build final anchor bundles using prose-centered diverse greedy prototype selection (identical across all targets/regimes!)
    anchors_by_layer: dict[int, dict[str, list[dict[str, Any]]]] = {}
    summary_a_auroc: dict[int, dict[str, float]] = {}
    anchor_id_to_col: dict[int, dict[int, int]] = {
        l: {nid: ci for ci, nid in enumerate(unique_anchor_ids_by_layer[l])} for l in layer_list
    }

    for l_idx in layer_list:
        w_a = extract_mlp_spec_weights_fp32_v2(adapter_a, l_idx, device="cpu")
        w_down_u = F.normalize(w_a["W_down"], dim=0, eps=1e-12)  # [d_A, D_A]
        w_gate_u = F.normalize(w_a["W_gate_eff"], dim=-1, eps=1e-12)  # [D_A, d_A]
        mu_a = pool_captures["prose"]["pre_mlp"][l_idx].mean(dim=0)  # [d_A]
        max_mat = scan_a["max_acts"][l_idx]
        arg_mat = scan_a["argmax_pos"][l_idx]
        pre_snips = scan_a["pre_mlp_per_snippet"][l_idx]

        anchors_by_layer[l_idx] = {}
        layer_aurocs: list[float] = []
        for cname in concept_corpus["concepts"]:
            pos_idx = concept_corpus["A_discover_indices"][cname]["pos"]
            concept_entries: list[dict[str, Any]] = []
            for n_int, auroc_val, zm_val in discovered_ids_by_layer[l_idx][cname]:
                layer_aurocs.append(auroc_val)
                cand_h_list = []
                cand_a_list = []
                for s_i in pos_idx:
                    t_star = int(arg_mat[s_i, n_int].item())
                    cand_h_list.append(pre_snips[s_i][t_star].float())
                    cand_a_list.append(float(max_mat[s_i, n_int].item()))
                cand_h = torch.stack(cand_h_list, dim=0)
                cand_a = torch.tensor(cand_a_list, dtype=torch.float32)
                protos, sel_rel_idx = select_diverse_prototypes_greedy(
                    cand_h, cand_a, mu_a, k=int(k_prototypes)
                )
                concept_entries.append(
                    {
                        "concept": cname,
                        "neuron_id_A": int(n_int),
                        "anchor_col_idx": int(anchor_id_to_col[l_idx][n_int]),
                        "auroc_A_discover": float(auroc_val),
                        "z_margin_A_discover": float(zm_val),
                        "prototypes_A": protos,  # [K, d_A] fp32 CPU
                        "selected_pos_offsets": sel_rel_idx,
                        "w_down_A_unit": w_down_u[:, n_int].clone(),
                        "w_gate_eff_A_unit": w_gate_u[n_int, :].clone(),
                    }
                )
            anchors_by_layer[l_idx][cname] = concept_entries

        summary_a_auroc[l_idx] = {
            "mean_anchor_auroc": float(np.mean(layer_aurocs)) if layer_aurocs else 0.0,
            "median_anchor_auroc": float(np.median(layer_aurocs)) if layer_aurocs else 0.0,
            "min_anchor_auroc": float(np.min(layer_aurocs)) if layer_aurocs else 0.0,
            "n_anchors": len(layer_aurocs),
        }

    return {
        "model_a_id": str(model_a_id),
        "n_layers_a": int(adapter_a.n_layers),
        "d_model_a": int(adapter_a.d_model),
        "layers_a": list(layer_list),
        "concepts": list(concept_corpus["concepts"]),
        "unique_anchor_ids_by_layer": unique_anchor_ids_by_layer,
        "anchors_by_layer": anchors_by_layer,
        "summary_a_auroc": summary_a_auroc,
        "pool_captures": pool_captures,
    }


@torch.no_grad()
def _capture_target_b_aligned_pool(
    model_b: nn.Module,
    ids_b_list: Sequence[Sequence[int]],
    pos_b_list: Sequence[Sequence[int]],
    *,
    layers_b: Sequence[int],
    pad_id: int = 0,
    batch_size: int = 16,
) -> dict[str, dict[int, torch.Tensor]]:
    """Capture aligned calibration `pre_mlp` and `mlp_acts` on Target Model B."""
    adapter = _ensure_adapter(model_b)
    in_dev = _get_input_device(adapter)
    layer_list = sorted({int(l) for l in layers_b})
    mlp_weights = {l: extract_mlp_spec_weights_fp32_v2(adapter, l, device=in_dev) for l in layer_list}

    pre_chunks: dict[int, list[torch.Tensor]] = {l: [] for l in layer_list}
    act_chunks: dict[int, list[torch.Tensor]] = {l: [] for l in layer_list}

    for start in range(0, len(ids_b_list), batch_size):
        end = min(len(ids_b_list), start + batch_size)
        batch_ids = ids_b_list[start:end]
        batch_pos = pos_b_list[start:end]
        b_sz = len(batch_ids)
        max_len = max(len(ids) for ids in batch_ids)

        inp = torch.full((b_sz, max_len), int(pad_id), dtype=torch.long, device=in_dev)
        attn = torch.zeros((b_sz, max_len), dtype=torch.long, device=in_dev)
        for bi, ids in enumerate(batch_ids):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=in_dev)
            attn[bi, : len(ids)] = 1

        cap = ResidualCaptureHook(adapter, layers=layer_list, site="pre_mlp", positions=None, to_cpu=False)
        with cap:
            _forward_with_optional_kwargs(model_b, inp, attention_mask=attn, use_cache=False)

        for l_idx in layer_list:
            h_full = cap.captured[l_idx]
            sel_rows = []
            for bi, plist in enumerate(batch_pos):
                p_t = torch.tensor(plist, dtype=torch.long, device=h_full.device)
                sel_rows.append(h_full[bi].index_select(0, p_t))
            h_sel = torch.cat(sel_rows, dim=0)
            pre_chunks[l_idx].append(h_sel.detach().cpu().float())
            a_sel = eval_mlp_on_pre_mlp_residuals_fp32_v2(mlp_weights[l_idx], h_sel)
            act_chunks[l_idx].append(a_sel.detach().cpu().float())

    return {
        "pre_mlp": {l: torch.cat(v, dim=0) for l, v in pre_chunks.items()},
        "mlp_acts": {l: torch.cat(v, dim=0) for l, v in act_chunks.items()},
    }


def _assemble_aligned_calibration_tensors(
    regime_align: Mapping[str, Any],
    source_a_bundle: Mapping[str, Any],
    target_b_pool_caps: Mapping[str, Mapping[str, dict[int, torch.Tensor]]],
    *,
    l_a: int,
    l_b: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assemble exact matched `(z_a, z_b, anchor_acts_a, mlp_acts_b)` for a calibration regime."""
    za_parts: list[torch.Tensor] = []
    zb_parts: list[torch.Tensor] = []
    aa_parts: list[torch.Tensor] = []
    ab_parts: list[torch.Tensor] = []

    for pname, p_align in regime_align["per_pool"].items():
        n_take = int(p_align["n_pairs"])
        if n_take <= 0:
            continue
        rows_a = torch.tensor(p_align["source_rows"], dtype=torch.long)
        s_cap = source_a_bundle["pool_captures"][pname]
        za_p = s_cap["pre_mlp"][l_a].index_select(0, rows_a)
        aa_p = s_cap["anchor_acts"][l_a].index_select(0, rows_a)
        zb_p = target_b_pool_caps[pname]["pre_mlp"][l_b][:n_take]
        ab_p = target_b_pool_caps[pname]["mlp_acts"][l_b][:n_take]
        if za_p.shape[0] != zb_p.shape[0]:
            raise AssertionError(
                f"Calibration alignment row mismatch in pool {pname!r}: A={za_p.shape[0]} vs B={zb_p.shape[0]}"
            )
        za_parts.append(za_p)
        zb_parts.append(zb_p)
        aa_parts.append(aa_p)
        ab_parts.append(ab_p)

    return (
        torch.cat(za_parts, dim=0),
        torch.cat(zb_parts, dim=0),
        torch.cat(aa_parts, dim=0),
        torch.cat(ab_parts, dim=0),
    )


@torch.no_grad()
def run_target_b_stage(
    model_b: nn.Module,
    tok_b: Any,
    tok_a: Any,
    *,
    target_model_id: str,
    source_a_bundle: Mapping[str, Any],
    concept_corpus: Mapping[str, Any],
    cal_pools: Mapping[str, Sequence[str]],
    regimes: Sequence[str],
    layer_pairs: Sequence[tuple[int, int]],
    n_fit: int = 3600,
    seed: int = 42,
    batch_size: int = 16,
    causal_ks: Sequence[int] = (64, 256),
    coalition_k: int = 5,
    run_causal_ablation: bool = True,
    linalg_device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Stage 2: Evaluate one Target Model B across ALL requested calibration regimes & layer pairs."""
    t_start = time.perf_counter()
    adapter_b = _ensure_adapter(model_b)
    in_dev = _get_input_device(adapter_b)
    linalg_dev = (
        torch.device(linalg_device)
        if linalg_device is not None
        else resolve_rosetta_linalg_device(in_dev)
    )
    pad_b = int(getattr(tok_b, "pad_token_id", 0) or 0)
    layers_b = sorted({int(lb) for _, lb in layer_pairs})
    concepts = list(concept_corpus["concepts"])

    # 1. Align each calibration pool ONCE up to the maximum quota needed across all requested regimes!
    max_quota_by_pool: dict[str, int] = {}
    for reg in regimes:
        for pname, q in compute_regime_token_quotas(reg, n_fit).items():
            max_quota_by_pool[pname] = max(max_quota_by_pool.get(pname, 0), int(q))

    source_pool_maps = {
        pname: source_a_bundle["pool_captures"][pname]["pos_to_row"]
        for pname in max_quota_by_pool
    }

    # Align each pool once at max quota, then slice exact prefixes per regime!
    max_pool_aligns: dict[str, dict[str, Any]] = {}
    target_b_pool_caps: dict[str, dict[str, dict[int, torch.Tensor]]] = {}
    for pname, max_q in max_quota_by_pool.items():
        al = _align_single_pool_with_source_index(
            cal_pools[pname],
            tok_a,
            tok_b,
            source_pool_map=source_pool_maps[pname],
            max_pairs=max_q,
        )
        max_pool_aligns[pname] = al
        target_b_pool_caps[pname] = _capture_target_b_aligned_pool(
            model_b,
            al["ids_b"],
            al["pos_b"],
            layers_b=layers_b,
            pad_id=pad_b,
            batch_size=batch_size,
        )

    # Build exact regime alignment views referencing the captured pool prefixes
    regime_aligns: dict[str, dict[str, Any]] = {}
    for reg in regimes:
        quotas = compute_regime_token_quotas(reg, n_fit)
        per_pool: dict[str, dict[str, Any]] = {}
        pool_counts: dict[str, int] = {}
        tot = 0
        for pname, q in quotas.items():
            al = max_pool_aligns[pname]
            if int(al["n_pairs"]) < int(q):
                raise RuntimeError(
                    f"Target {target_model_id} regime {reg!r} pool {pname!r} aligned only "
                    f"{int(al['n_pairs'])} tokens, below required quota {int(q)} (requested n_fit={n_fit})"
                )
            n_take = int(q)
            per_pool[pname] = {
                "n_pairs": n_take,
                "source_rows": list(al["source_rows"][:n_take]),
            }
            pool_counts[pname] = n_take
            tot += n_take
        if tot < min(32, int(n_fit)):
            raise RuntimeError(
                f"Target {target_model_id} regime {reg!r} aligned only {tot} tokens (requested {n_fit})"
            )
        regime_aligns[reg] = {
            "regime": reg,
            "n_fit_requested": int(n_fit),
            "n_pairs": int(tot),
            "quotas": dict(quotas),
            "pool_counts": pool_counts,
            "pool_fracs": {p: float(c / max(1, tot)) for p, c in pool_counts.items()},
            "per_pool": per_pool,
        }

    # 2. ONE forward pass over B_eval snippets for held-out AUROC + disjoint B_oracle_sel!
    scan_b = _scan_concept_snippets_max_acts_v2(
        model_b,
        tok_b,
        concept_corpus["B_eval_texts"],
        layers_b,
        capture_peak_pre_mlp=False,
        batch_size=batch_size,
    )

    # 3. Precompute disjoint 50/50 B_oracle_sel / B_oracle_test splits, oracle scores, AND
    #    canonical frozen causal batches + clean baseline log-probs ONCE per concept!
    splits_by_concept: dict[str, dict[str, Any]] = {
        cname: split_b_eval_disjoint_and_stratified(
            concept_corpus["B_eval_indices"], concepts, cname, seed=seed
        )
        for cname in concepts
    }

    canonical_batches_by_concept: dict[str, list[dict[str, Any]]] = {}
    clean_lps_by_concept: dict[str, list[float]] = {}
    if run_causal_ablation:
        for cname in concepts:
            sp = splits_by_concept[cname]
            pos_texts = [concept_corpus["B_eval_texts"][i] for i in sp["causal_pos"]]
            neg_texts = [concept_corpus["B_eval_texts"][i] for i in sp["causal_neg"]]
            # Use a single canonical batch when <= 40 texts fit comfortably, or fixed deterministic micro-batches
            c_bs = max(int(batch_size), len(pos_texts) + len(neg_texts))
            batches = build_canonical_padded_batches(
                tok_b, pos_texts + neg_texts, device=in_dev, batch_size=c_bs
            )
            canonical_batches_by_concept[cname] = batches
            clean_lps_by_concept[cname] = compute_mean_next_token_logprob_from_batches(
                model_b, batches, hook=None
            )

    # 4. Pre-extract Target B layer weights, prose hub experts, and Gate-3 empty-ablation self-check ONCE per layer!
    b_weights_by_l: dict[int, dict[str, Any]] = {}
    b_w_down_u_by_l: dict[int, torch.Tensor] = {}
    b_w_gate_u_by_l: dict[int, torch.Tensor] = {}
    prose_hubs_by_l: dict[int, dict[str, Any]] = {}
    gate3_by_l: dict[int, dict[str, Any]] = {}
    oracle_scores_by_l_c: dict[tuple[int, str], torch.Tensor] = {}
    test_aurocs_by_l_c: dict[tuple[int, str], torch.Tensor] = {}
    b_max_z_eval_by_l: dict[int, torch.Tensor] = {}

    for l_b in layers_b:
        w_b = extract_mlp_spec_weights_fp32_v2(adapter_b, l_b, device=in_dev)
        b_weights_by_l[l_b] = w_b
        b_w_down_u_by_l[l_b] = F.normalize(w_b["W_down"], dim=0, eps=1e-12)
        b_w_gate_u_by_l[l_b] = F.normalize(w_b["W_gate_eff"], dim=-1, eps=1e-12)
        prose_hubs_by_l[l_b] = compute_prose_hub_experts(w_b, target_b_pool_caps["prose"]["pre_mlp"][l_b])

        # Fixed regime-invariant neutral standardization for held-out coalition AUROC readout
        # so oracle_b_native and all porting methods are scored on an identical evaluation scale
        # across `prose_only` vs `mixed_60_20_20` (zero B_eval label leakage).
        eval_ref_acts = torch.cat(
            [target_b_pool_caps[p]["mlp_acts"][l_b] for p in sorted(target_b_pool_caps.keys())],
            dim=0,
        )
        eval_ref_mean = eval_ref_acts.mean(dim=0)
        eval_ref_std = eval_ref_acts.std(dim=0).clamp_min(1e-2)
        b_max_z_eval_by_l[l_b] = (scan_b["max_acts"][l_b] - eval_ref_mean.unsqueeze(0)) / eval_ref_std.unsqueeze(0)

        if run_causal_ablation and concepts:
            c0 = concepts[0]
            gate3_by_l[l_b] = run_gate3_empty_ablation_self_check(
                model_b,
                adapter_b,
                l_b,
                canonical_batches_by_concept[c0],
                b_weights=w_b,
                clean_lps=clean_lps_by_concept[c0],
                tol=1e-5,
            )

        b_max_acts = scan_b["max_acts"][l_b]
        for cname in concepts:
            sp = splits_by_concept[cname]
            sel_idx = sp["pos_sel"] + sp["neg_sel"]
            sel_labels = np.array([1] * len(sp["pos_sel"]) + [0] * len(sp["neg_sel"]), dtype=np.int64)
            test_idx = sp["pos_test"] + sp["neg_test"]
            test_labels = np.array([1] * len(sp["pos_test"]) + [0] * len(sp["neg_test"]), dtype=np.int64)

            b_sel_aurocs = vectorized_auroc_fp32(b_max_acts[sel_idx], sel_labels)
            b_sel_pos_m = b_max_acts[sp["pos_sel"]].mean(dim=0)
            b_sel_neg_m = b_max_acts[sp["neg_sel"]].mean(dim=0)
            b_sel_neg_s = b_max_acts[sp["neg_sel"]].std(dim=0).clamp_min(1e-2)
            oracle_scores_by_l_c[(l_b, cname)] = b_sel_aurocs + 1e-4 * torch.tanh(
                (b_sel_pos_m - b_sel_neg_m) / (10.0 * b_sel_neg_s)
            )
            test_aurocs_by_l_c[(l_b, cname)] = vectorized_auroc_fp32(b_max_acts[test_idx], test_labels)

    # 5. Evaluate every calibration regime x layer pair
    results_by_regime: dict[str, Any] = {}
    detail_rows: list[dict[str, Any]] = []
    first_w = b_weights_by_l[layers_b[0]]

    for reg in regimes:
        reg_align = regime_aligns[reg]
        pair_summaries: dict[str, Any] = {}

        for l_a, l_b in layer_pairs:
            pair_key = f"L{l_a}->L{l_b}"
            z_a, z_b, anchor_acts_a, b_neut_acts = _assemble_aligned_calibration_tensors(
                reg_align, source_a_bundle, target_b_pool_caps, l_a=l_a, l_b=l_b
            )
            proc_map = fit_procrustes(z_a, z_b, device=linalg_dev, truncate_to_sample_rank=True).to("cpu")

            all_proto_tensors = [
                anchor["prototypes_A"]
                for cname in concepts
                for anchor in source_a_bundle["anchors_by_layer"][l_a][cname]
            ]
            z_a_protos_all = torch.cat(all_proto_tensors, dim=0) if all_proto_tensors else None
            proc_diag = evaluate_procrustes_calibration_diagnostics(
                z_a,
                z_b,
                proc_map,
                z_a_eval=z_a_protos_all,
                seed=("rosetta_v2_proc", target_model_id, reg, l_a, l_b, seed),
                device=linalg_dev,
            )

            rand_R = sample_haar_orthogonal(
                proc_map.d_B, proc_map.d_A, seed=("rosetta_v2_shuffled_r", l_a, l_b, seed), device="cpu"
            )

            b_weights = b_weights_by_l[l_b]
            is_moe = str(b_weights["kind"]) == "moe"
            b_w_down_u = b_w_down_u_by_l[l_b]
            b_w_gate_u = b_w_gate_u_by_l[l_b]
            prose_hub_ids = prose_hubs_by_l[l_b]["hub_expert_ids"]

            b_neut_mean = b_neut_acts.mean(dim=0)
            b_neut_std = b_neut_acts.std(dim=0).clamp_min(1e-2)
            b_neut_c = b_neut_acts - b_neut_mean.unsqueeze(0)
            b_neut_col_norms = torch.linalg.norm(b_neut_c, dim=0)
            valid_cols = b_neut_col_norms > 1e-8
            b_neut_unit = torch.zeros_like(b_neut_c)
            b_neut_unit[:, valid_cols] = b_neut_c[:, valid_cols] / b_neut_col_norms[valid_cols].unsqueeze(0)

            b_max_acts = scan_b["max_acts"][l_b]
            b_max_z = b_max_z_eval_by_l[l_b]
            d_total_b = int(b_max_acts.shape[1])

            # Per-method accumulators
            method_coal_aurocs: dict[str, list[float]] = {m: [] for m in ROSETTA_V2_METHODS}
            method_top1_aurocs: dict[str, list[float]] = {m: [] for m in ROSETTA_V2_METHODS}
            method_best5_aurocs: dict[str, list[float]] = {m: [] for m in ROSETTA_V2_METHODS}
            concept_coal_aurocs: dict[str, dict[str, float]] = {m: {} for m in ROSETTA_V2_METHODS}

            moe_top8_jacc: dict[str, list[float]] = {m: [] for m in ROSETTA_V2_METHODS}
            moe_top1_hit: dict[str, list[float]] = {m: [] for m in ROSETTA_V2_METHODS}
            moe_top1_in_top8: dict[str, list[float]] = {m: [] for m in ROSETTA_V2_METHODS}
            moe_hub_frac: dict[str, list[float]] = {m: [] for m in ROSETTA_V2_METHODS}
            moe_code_math_hub_frac: dict[str, list[float]] = {m: [] for m in ROSETTA_V2_METHODS}

            k_list_eff = [min(int(k), d_total_b) for k in causal_ks]
            causal_store: dict[int, dict[str, dict[str, list[float]]]] = {
                int(k_req): {
                    m: {
                        "pos_drop": [],
                        "neg_drop": [],
                        "margin_drop": [],
                        "fired": [],
                        "routed_hits": [],
                    }
                    for m in CAUSAL_ABLATION_METHODS
                }
                for k_req in causal_ks
            }

            for cname in concepts:
                sp = splits_by_concept[cname]
                test_idx = sp["pos_test"] + sp["neg_test"]
                test_labels = np.array([1] * len(sp["pos_test"]) + [0] * len(sp["neg_test"]), dtype=np.int64)
                oracle_scores = oracle_scores_by_l_c[(l_b, cname)]
                b_test_aurocs = test_aurocs_by_l_c[(l_b, cname)]

                agg_scores_by_method: dict[str, torch.Tensor] = {}
                per_concept_m_aucs: dict[str, list[float]] = {m: [] for m in ROSETTA_V2_METHODS}

                for anchor in source_a_bundle["anchors_by_layer"][l_a][cname]:
                    a_col = int(anchor["anchor_col_idx"])
                    scores_dict, aux_info = score_rosetta_v2_methods(
                        prototypes_A=anchor["prototypes_A"],
                        w_down_A_unit=anchor["w_down_A_unit"],
                        w_gate_eff_A_unit=anchor["w_gate_eff_A_unit"],
                        anchor_neutral_act_A=anchor_acts_a[:, a_col],
                        proc_map=proc_map,
                        rand_R=rand_R,
                        b_weights=b_weights,
                        b_neutral_mean=b_neut_mean,
                        b_neutral_std=b_neut_std,
                        b_neutral_acts_centered_norm=b_neut_unit,
                        b_w_down_unit=b_w_down_u,
                        b_w_gate_eff_unit=b_w_gate_u,
                        return_aux=True,
                    )
                    scores_dict["oracle_b_native"] = oracle_scores

                    k_coal = min(int(coalition_k), d_total_b)
                    anchor_row: dict[str, Any] = {
                        "record_type": "anchor_port",
                        "target_model": target_model_id,
                        "calibration_regime": reg,
                        "layer_pair": pair_key,
                        "concept": cname,
                        "is_code_math_subset": cname in CODE_MATH_INVERTED_SUBSET,
                        "neuron_id_A": int(anchor["neuron_id_A"]),
                        "auroc_A_discover": round(float(anchor["auroc_A_discover"]), 5),
                        "eval_split": "B_oracle_test",
                        "methods": {},
                    }

                    for mname in ROSETTA_V2_METHODS:
                        sc = scores_dict[mname]
                        sc_std = sc.std().clamp_min(1e-6)
                        sc_norm = (sc - sc.mean()) / sc_std
                        if mname not in agg_scores_by_method:
                            agg_scores_by_method[mname] = sc_norm.clone()
                        else:
                            agg_scores_by_method[mname] = torch.maximum(agg_scores_by_method[mname], sc_norm)

                        top5 = torch.topk(sc, k=k_coal, largest=True).indices
                        top5_list = [int(x) for x in top5.tolist()]
                        coal_signal = b_max_z[test_idx][:, top5].mean(dim=-1).numpy()
                        coal_auc = float(auroc_score(test_labels, coal_signal))
                        top1_auc = float(b_test_aurocs[top5_list[0]].item())
                        best5_auc = float(b_test_aurocs[top5].max().item())

                        method_coal_aurocs[mname].append(coal_auc)
                        method_top1_aurocs[mname].append(top1_auc)
                        method_best5_aurocs[mname].append(best5_auc)
                        per_concept_m_aucs[mname].append(coal_auc)

                        m_row: dict[str, Any] = {
                            "coalition_top5_auroc": round(coal_auc, 5),
                            "top1_auroc": round(top1_auc, 5),
                            "best_of_top5_auroc": round(best5_auc, 5),
                            "top5_neurons_B": top5_list,
                        }
                        if is_moe:
                            tb_rp: torch.Tensor | None = None
                            if mname in ("rosetta_atlas_k8", "rosetta_z_standardized", "rosetta_gate_cone_only"):
                                tb_rp = aux_info["proto_router_probs"]
                            elif mname == "centroid_k1":
                                tb_rp = aux_info["centroid_router_probs"]
                            elif mname == "shuffled_r":
                                tb_rp = aux_info["rand_router_probs"]

                            ov = compute_moe_expert_overlap(
                                sc,
                                oracle_scores,
                                top5_list,
                                num_experts=int(b_weights["num_experts"]),
                                d_exp=int(b_weights["d_exp"]),
                                prose_hub_experts=prose_hub_ids,
                                k_exp=8,
                                tiebreak_router_probs=tb_rp,
                            )
                            moe_top8_jacc[mname].append(ov["top8_expert_jaccard"])
                            moe_top1_hit[mname].append(ov["top1_expert_hit_rate"])
                            moe_top1_in_top8[mname].append(ov["top1_in_oracle_top8_rate"])
                            moe_hub_frac[mname].append(ov["frac_ported_in_prose_hub_experts"])
                            if cname in CODE_MATH_INVERTED_SUBSET:
                                moe_code_math_hub_frac[mname].append(ov["frac_ported_in_prose_hub_experts"])
                            m_row["top5_experts_B"] = ov["top5_experts_B"]
                            m_row["top5_local_neurons_B"] = ov["top5_local_neurons_B"]
                            m_row["top8_experts_B"] = ov["top8_experts_B"]
                            m_row["top8_expert_jaccard"] = round(ov["top8_expert_jaccard"], 5)
                            m_row["top1_expert_hit_rate"] = float(ov["top1_expert_hit_rate"])
                            m_row["frac_ported_in_prose_hub_experts"] = round(
                                ov["frac_ported_in_prose_hub_experts"], 5
                            )
                        anchor_row["methods"][mname] = m_row
                    detail_rows.append(anchor_row)

                for mname in ROSETTA_V2_METHODS:
                    concept_coal_aurocs[mname][cname] = float(np.mean(per_concept_m_aucs[mname]))

                # Exact Identical-Batch Causal Ablation at EVERY k in `causal_ks`!
                if run_causal_ablation:
                    batches = canonical_batches_by_concept[cname]
                    clean_lps = clean_lps_by_concept[cname]
                    n_pos_c = len(sp["causal_pos"])
                    clean_pos = np.array(clean_lps[:n_pos_c], dtype=np.float64)
                    clean_neg = np.array(clean_lps[n_pos_c:], dtype=np.float64)

                    for k_req, k_abl in zip(causal_ks, k_list_eff):
                        k_req_i = int(k_req)
                        gen_r = torch.Generator(device="cpu")
                        gen_r.manual_seed(sha256_seed("rosetta_v2_random_k", l_a, l_b, cname, k_abl, seed))
                        rand_k_idx = torch.randperm(d_total_b, generator=gen_r)[:k_abl]

                        ablate_sets: dict[str, torch.Tensor] = {}
                        for mname in CAUSAL_ABLATION_METHODS:
                            if mname == "random_k":
                                ablate_sets[mname] = rand_k_idx
                            elif mname == "oracle_b_native":
                                ablate_sets[mname] = torch.topk(oracle_scores, k=k_abl, largest=True).indices
                            else:
                                ablate_sets[mname] = torch.topk(
                                    agg_scores_by_method[mname], k=k_abl, largest=True
                                ).indices

                        causal_row: dict[str, Any] = {
                            "record_type": "causal_ablation",
                            "target_model": target_model_id,
                            "calibration_regime": reg,
                            "layer_pair": pair_key,
                            "concept": cname,
                            "k_requested": k_req_i,
                            "k_ablated": int(k_abl),
                            "n_causal_pos": n_pos_c,
                            "n_causal_neg": len(sp["causal_neg"]),
                            "n_causal_neg_concepts_covered": len(sp["causal_neg_concepts_covered"]),
                            "methods": {},
                        }
                        for mname in CAUSAL_ABLATION_METHODS:
                            hook = ZeroAblateNeuronsHookV2(
                                adapter_b, l_b, ablate_sets[mname], mlp_weights=b_weights, require_fired=True
                            )
                            abl_lps = compute_mean_next_token_logprob_from_batches(model_b, batches, hook=hook)
                            abl_pos = np.array(abl_lps[:n_pos_c], dtype=np.float64)
                            abl_neg = np.array(abl_lps[n_pos_c:], dtype=np.float64)
                            pos_drop = float(np.mean(clean_pos - abl_pos))
                            neg_drop = float(np.mean(clean_neg - abl_neg))
                            margin_drop = pos_drop - neg_drop

                            st = causal_store[k_req_i][mname]
                            st["pos_drop"].append(pos_drop)
                            st["neg_drop"].append(neg_drop)
                            st["margin_drop"].append(margin_drop)
                            st["fired"].append(float(hook.fired_count))
                            st["routed_hits"].append(float(hook.routed_hit_count))

                            causal_row["methods"][mname] = {
                                "pos_logprob_drop": round(pos_drop, 6),
                                "neg_logprob_drop": round(neg_drop, 6),
                                "concept_margin_drop": round(margin_drop, 6),
                                "hook_fired_count": int(hook.fired_count),
                                "routed_hit_count": int(hook.routed_hit_count),
                            }
                        detail_rows.append(causal_row)

            # Aggregate summary across all 24 concepts + 5-code/math subset + Wilcoxon + MoE + causal
            shuf_c_vec = [concept_coal_aurocs["shuffled_r"][c] for c in concepts]
            dravid_c_vec = [concept_coal_aurocs["dravid_neutral_corr"][c] for c in concepts]
            ros_c_vec = [concept_coal_aurocs["rosetta_atlas_k8"][c] for c in concepts]
            code_math_present = [c for c in CODE_MATH_INVERTED_SUBSET if c in concept_coal_aurocs["rosetta_atlas_k8"]]

            methods_summary: dict[str, Any] = {}
            for mname in ROSETTA_V2_METHODS:
                c_vec = [concept_coal_aurocs[mname][c] for c in concepts]
                cm_vec = [concept_coal_aurocs[mname][c] for c in code_math_present]
                cm_summary: dict[str, Any] = {
                    "concepts_present": code_math_present,
                    "mean_coalition_top5_auroc": float(np.mean(cm_vec)) if cm_vec else None,
                    "median_coalition_top5_auroc": float(np.median(cm_vec)) if cm_vec else None,
                    "n_concepts_inverted_lt_050": int(sum(1 for v in cm_vec if v < 0.50)),
                    "per_concept_coalition_auroc": {
                        c: round(float(concept_coal_aurocs[mname][c]), 5) for c in code_math_present
                    },
                }
                if is_moe and moe_code_math_hub_frac[mname]:
                    cm_summary["mean_frac_ported_in_prose_hub_experts"] = float(
                        np.mean(moe_code_math_hub_frac[mname])
                    )

                m_entry: dict[str, Any] = {
                    "mean_coalition_top5_auroc": float(np.mean(method_coal_aurocs[mname])),
                    "median_coalition_top5_auroc": float(np.median(method_coal_aurocs[mname])),
                    "concept_mean_coalition_top5_auroc": float(np.mean(c_vec)),
                    "concept_median_coalition_top5_auroc": float(np.median(c_vec)),
                    "mean_top1_auroc": float(np.mean(method_top1_aurocs[mname])),
                    "mean_best_of_top5_auroc": float(np.mean(method_best5_aurocs[mname])),
                    "frac_anchors_auroc_gt_080": float(np.mean([v > 0.80 for v in method_coal_aurocs[mname]])),
                    "frac_anchors_auroc_gt_090": float(np.mean([v > 0.90 for v in method_coal_aurocs[mname]])),
                    "n_concepts_inverted_lt_050": int(sum(1 for v in c_vec if v < 0.50)),
                    "n_anchors_inverted_lt_050": int(sum(1 for v in method_coal_aurocs[mname] if v < 0.50)),
                    "code_math_5_subset": cm_summary,
                    "wilcoxon_auroc_vs_shuffled_r": safe_wilcoxon_signed_rank(c_vec, shuf_c_vec),
                    "wilcoxon_auroc_vs_dravid": safe_wilcoxon_signed_rank(c_vec, dravid_c_vec),
                    "wilcoxon_auroc_vs_rosetta_atlas_k8": safe_wilcoxon_signed_rank(c_vec, ros_c_vec),
                    "per_concept_coalition_auroc": {
                        c: round(float(concept_coal_aurocs[mname][c]), 5) for c in concepts
                    },
                }
                if is_moe:
                    m_entry["moe_expert_overlap"] = {
                        "mean_top8_expert_jaccard": float(np.mean(moe_top8_jacc[mname])),
                        "median_top8_expert_jaccard": float(np.median(moe_top8_jacc[mname])),
                        "top1_expert_hit_rate": float(np.mean(moe_top1_hit[mname])),
                        "top1_in_oracle_top8_rate": float(np.mean(moe_top1_in_top8[mname])),
                        "frac_ported_in_prose_hub_experts": float(np.mean(moe_hub_frac[mname])),
                    }
                methods_summary[mname] = m_entry

            # Summarize identical-batch causal ablation per k
            causal_summary_by_k: dict[str, Any] = {}
            if run_causal_ablation:
                for k_req, k_abl in zip(causal_ks, k_list_eff):
                    k_req_i = int(k_req)
                    rand_md_vec = causal_store[k_req_i]["random_k"]["margin_drop"]
                    shuf_md_vec = causal_store[k_req_i]["shuffled_r"]["margin_drop"]
                    ora_md_mean = float(np.mean(causal_store[k_req_i]["oracle_b_native"]["margin_drop"]))
                    k_methods_out: dict[str, Any] = {}
                    for mname in CAUSAL_ABLATION_METHODS:
                        st = causal_store[k_req_i][mname]
                        md_vec = st["margin_drop"]
                        md_mean = float(np.mean(md_vec))
                        pct_ora: float | None = (
                            float(100.0 * md_mean / ora_md_mean)
                            if ora_md_mean > ORACLE_MARGIN_RATIO_FLOOR
                            else None
                        )
                        k_methods_out[mname] = {
                            "mean_pos_logprob_drop": float(np.mean(st["pos_drop"])),
                            "mean_neg_logprob_drop": float(np.mean(st["neg_drop"])),
                            "mean_concept_margin_drop": md_mean,
                            "median_concept_margin_drop": float(np.median(md_vec)),
                            "delta_vs_random_k": float(np.mean(np.asarray(md_vec) - np.asarray(rand_md_vec))),
                            "delta_vs_shuffled_r": float(np.mean(np.asarray(md_vec) - np.asarray(shuf_md_vec))),
                            "wilcoxon_vs_random_k": safe_wilcoxon_signed_rank(md_vec, rand_md_vec),
                            "wilcoxon_vs_shuffled_r": safe_wilcoxon_signed_rank(md_vec, shuf_md_vec),
                            "pct_of_oracle_margin": pct_ora,
                            "mean_hook_fired_count": float(np.mean(st["fired"])),
                            "total_hook_fired_count": int(sum(st["fired"])),
                            "mean_routed_hit_count": float(np.mean(st["routed_hits"])),
                            "total_routed_hit_count": int(sum(st["routed_hits"])),
                            "frac_concepts_with_routed_hits": float(np.mean([h > 0 for h in st["routed_hits"]])),
                        }
                    causal_summary_by_k[f"k{k_req_i}"] = {
                        "k_requested": k_req_i,
                        "k_ablated": int(k_abl),
                        "oracle_margin_mean": ora_md_mean,
                        "oracle_margin_ratio_valid": bool(ora_md_mean > ORACLE_MARGIN_RATIO_FLOOR),
                        "methods": k_methods_out,
                    }

            pair_summaries[pair_key] = {
                "layer_a": int(l_a),
                "layer_b": int(l_b),
                "calibration_regime": reg,
                "calibration_alignment": {
                    "n_fit_requested": reg_align["n_fit_requested"],
                    "n_pairs": reg_align["n_pairs"],
                    "pool_counts": reg_align["pool_counts"],
                    "pool_fracs": reg_align["pool_fracs"],
                },
                "target_kind": b_weights["kind"],
                "experts_format": b_weights["experts_format"],
                "num_experts": int(b_weights["num_experts"]),
                "top_k": int(b_weights["top_k"]),
                "d_exp": int(b_weights["d_exp"]),
                "d_total_B": d_total_b,
                "moe_sparsity_p0": float(b_weights["moe_sparsity_p0"]),
                "effective_norm_topk_prob": bool(b_weights["norm_topk_prob"]),
                "rosetta_order_stat": "order_4_top_half_routed" if is_moe else "order_2",
                "oracle_split": "disjoint_50_50_B_oracle_sel_vs_B_oracle_test",
                "prose_hub_experts": prose_hubs_by_l[l_b],
                "gate3_empty_ablation_check": gate3_by_l.get(l_b),
                "procrustes_calibration": proc_diag,
                "procrustes_train_cos": float(proc_map.metadata["train_cos_mean"]),
                "procrustes_heldout_cos": proc_diag["heldout_80_20_cos_mean"],
                "procrustes_out_of_span_energy_A": proc_diag["eval_out_of_span_energy_A"],
                "procrustes_semi_orth_err": _finite_or_none(proc_map.metadata.get("semi_orth_err")),
                "anchor_A_discover_summary": source_a_bundle["summary_a_auroc"][l_a],
                "methods": methods_summary,
                "causal_ablation": causal_summary_by_k,
            }

        results_by_regime[reg] = {
            "calibration_regime": reg,
            "alignment": {
                "n_fit_requested": reg_align["n_fit_requested"],
                "n_pairs": reg_align["n_pairs"],
                "pool_counts": reg_align["pool_counts"],
                "pool_fracs": reg_align["pool_fracs"],
            },
            "layer_pairs": pair_summaries,
        }

    elapsed_target = time.perf_counter() - t_start
    return {
        "target_model": target_model_id,
        "target_slug": slugify_model_id(target_model_id),
        "arch": adapter_b.arch,
        "d_model_B": int(adapter_b.d_model),
        "n_layers_B": int(adapter_b.n_layers),
        "target_kind": first_w["kind"],
        "experts_format": first_w["experts_format"],
        "num_experts": int(first_w["num_experts"]),
        "top_k": int(first_w["top_k"]),
        "d_total_B": int(first_w["d_total"]),
        "moe_sparsity_p0": float(first_w["moe_sparsity_p0"]),
        "effective_norm_topk_prob": bool(first_w["norm_topk_prob"]),
        "layer_pairs": [[int(la), int(lb)] for la, lb in layer_pairs],
        "linalg_device": str(linalg_dev),
        "elapsed_seconds": round(float(elapsed_target), 3),
        "regimes": results_by_regime,
        "details": detail_rows,
    }


# ===========================================================================
# 7. Synthetic Models (Dense, `module_list` MoE, AND `fused_3d` MoE)
# ===========================================================================


class _SyntheticTopKRouter(nn.Module):
    """Transformers-5.x-style tuple TopKRouter supporting both `norm_topk_prob=False/True`."""

    def __init__(self, d_model: int, num_experts: int, top_k: int, norm_topk_prob: bool) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.weight = nn.Parameter(torch.randn(num_experts, d_model) * 0.2)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        logits = F.linear(flat, self.weight)
        probs = F.softmax(logits.float(), dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        if self.norm_topk_prob:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return logits, topk_w.to(logits.dtype), topk_idx


class _SyntheticFused3DExperts(nn.Module):
    """Transformers-5.x-style stacked 3D MoE experts (`gate_up_proj [E, 2*d_exp, d]`, `down_proj [E, d, d_exp]`)."""

    def __init__(self, num_experts: int, d_model: int, d_exp: int) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * d_exp, d_model) * 0.15)
        self.down_proj = nn.Parameter(torch.randn(num_experts, d_model, d_exp) * 0.15)
        self.act_fn = nn.SiLU()

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        out = torch.zeros_like(hidden_states)
        for e in range(self.num_experts):
            mask = top_k_index == e
            if not bool(mask.any().item()):
                continue
            tok_idx, slot_idx = torch.where(mask)
            gate, up = F.linear(hidden_states[tok_idx], self.gate_up_proj[e]).chunk(2, dim=-1)
            h = self.act_fn(gate) * up
            contrib = F.linear(h, self.down_proj[e]) * top_k_weights[tok_idx, slot_idx].unsqueeze(-1)
            out.index_add_(0, tok_idx, contrib.to(out.dtype))
        return out


class _SyntheticFused3DMoeBlock(nn.Module):
    def __init__(self, d_model: int, num_experts: int, top_k: int, d_exp: int, norm_topk_prob: bool) -> None:
        super().__init__()
        self.norm_topk_prob = bool(norm_topk_prob)
        self.top_k = int(top_k)
        self.gate = _SyntheticTopKRouter(d_model, num_experts, top_k, norm_topk_prob)
        self.experts = _SyntheticFused3DExperts(num_experts, d_model, d_exp)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        b, t, d = hidden_states.shape
        flat = hidden_states.reshape(-1, d)
        _, top_k_weights, top_k_index = self.gate(flat)
        return self.experts(flat, top_k_index, top_k_weights).reshape(b, t, d)


def build_synthetic_fused3d_moe_lm(
    *,
    vocab_size: int = 512,
    hidden_size: int = 40,
    num_layers: int = 6,
    num_heads: int = 4,
    num_experts: int = 8,
    top_k: int = 2,
    expert_intermediate_size: int = 16,
    norm_topk_prob: bool = True,
    seed: int = 42,
) -> nn.Module:
    """Build a tiny HF-compatible transformers-5.x `fused_3d` MoE LM (Qwen3-MoE / OLMoE-5.x style)."""
    from studies.keygraft.dryrun import SyntheticCausalSelfAttention, SyntheticRMSNorm

    class _FusedLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_layernorm = SyntheticRMSNorm(hidden_size)
            self.self_attn = SyntheticCausalSelfAttention(hidden_size, num_heads=num_heads)
            self.post_attention_layernorm = SyntheticRMSNorm(hidden_size)
            self.mlp = _SyntheticFused3DMoeBlock(
                hidden_size, num_experts, top_k, expert_intermediate_size, norm_topk_prob
            )

        def forward(
            self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs: Any
        ) -> torch.Tensor:
            hidden_states = hidden_states + self.self_attn(
                self.input_layernorm(hidden_states), attention_mask=attention_mask
            )
            hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
            return hidden_states

    class SyntheticFused3DMoeCausalLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            torch.manual_seed(sha256_seed("rosetta_v2_fused3d_lm", seed, num_experts, int(norm_topk_prob)))
            self.config = SimpleNamespace(
                vocab_size=vocab_size,
                hidden_size=hidden_size,
                num_hidden_layers=num_layers,
                num_attention_heads=num_heads,
                rms_norm_eps=1e-6,
                model_type="synthetic_fused3d_moe",
                num_experts=num_experts,
                num_experts_per_tok=top_k,
                norm_topk_prob=norm_topk_prob,
            )
            bb = nn.Module()
            bb.embed_tokens = nn.Embedding(vocab_size, hidden_size)
            bb.layers = nn.ModuleList([_FusedLayer() for _ in range(num_layers)])
            bb.norm = SyntheticRMSNorm(hidden_size)
            self.model = bb
            self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
            self.eval()

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            **kwargs: Any,
        ) -> SimpleNamespace:
            x = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                x = layer(x, attention_mask=attention_mask)
            return SimpleNamespace(logits=self.lm_head(self.model.norm(x)))

    return SyntheticFused3DMoeCausalLM()


def build_synthetic_rosetta_models(
    *,
    device: torch.device,
    dtype: torch.dtype,
    target_mode: str = "dense",  # "dense" | "moe_modulelist" | "moe_fused3d" | "moe_fused3d_unnorm"
    seed: int = 42,
) -> tuple[nn.Module, Any, nn.Module, Any]:
    """Build tiny CPU-fast synthetic Source A (Dense) and Target B (Dense / ModuleList MoE / Fused-3D MoE)."""
    from studies.keygraft.dryrun import SyntheticCausalLM, SyntheticSpaceTokenizer

    class _RosettaSyntheticTokenizer(SyntheticSpaceTokenizer):
        def __init__(self, *, add_bos: bool, vocab_size: int = 512) -> None:
            super().__init__(add_bos=add_bos, supports_offsets=True, vocab_size=vocab_size)
            self.bos_token = "<bos>" if add_bos else None
            if not add_bos:
                self.bos_token_id = None  # type: ignore[assignment]

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return list(self(text, add_special_tokens=add_special_tokens)["input_ids"])

    tok_a = _RosettaSyntheticTokenizer(add_bos=True, vocab_size=512)
    tok_b = _RosettaSyntheticTokenizer(add_bos=False, vocab_size=512)

    model_a = SyntheticCausalLM(
        vocab_size=512,
        hidden_size=48,
        intermediate_size=96,
        num_layers=6,
        num_heads=4,
        is_moe=False,
        seed_tag=f"rosetta_v2_a_s{seed}",
    ).to(device=device, dtype=dtype)

    if target_mode == "dense":
        model_b: nn.Module = SyntheticCausalLM(
            vocab_size=512,
            hidden_size=40,
            intermediate_size=80,
            num_layers=6,
            num_heads=4,
            is_moe=False,
            seed_tag=f"rosetta_v2_b_dense_s{seed}",
        ).to(device=device, dtype=dtype)
    elif target_mode == "moe_modulelist":
        model_b = SyntheticCausalLM(
            vocab_size=512,
            hidden_size=40,
            intermediate_size=80,
            num_layers=6,
            num_heads=4,
            is_moe=True,
            num_experts=8,
            top_k=2,
            expert_intermediate_size=16,
            seed_tag=f"rosetta_v2_b_moe_ml_s{seed}",
        ).to(device=device, dtype=dtype)
    elif target_mode in ("moe_fused3d", "moe_fused3d_unnorm"):
        model_b = build_synthetic_fused3d_moe_lm(
            vocab_size=512,
            hidden_size=40,
            num_layers=6,
            num_heads=4,
            num_experts=8,
            top_k=2,
            expert_intermediate_size=16,
            norm_topk_prob=(target_mode == "moe_fused3d"),
            seed=seed,
        ).to(device=device, dtype=dtype)
    else:
        raise ValueError(f"Unsupported synthetic target_mode={target_mode!r}")

    model_a.eval()
    model_b.eval()
    return model_a, tok_a, model_b, tok_b


# ===========================================================================
# 8. CLI & Multi-Target Sequential Orchestrator
# ===========================================================================


def _parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in str(raw).split(",") if x.strip()]


def _parse_str_list(raw: str) -> list[str]:
    return [x.strip() for x in str(raw).split(",") if x.strip()]


def _build_dryrun_concept_slice(full_corpus: Mapping[str, Any]) -> dict[str, Any]:
    """Build a compact 6-concept slice (including 3 code/math inverted concepts) for fast CPU dryrun."""
    # Include 3 prose/language concepts + 3 code/math concepts so code_math_5_subset is exercised cleanly!
    synth_concepts = [
        "french_text",
        "years_dates",
        "cooking_recipes",
        "python_code",
        "math_equations",
        "json_objects",
    ]
    a_texts_s: list[str] = []
    b_texts_s: list[str] = []
    a_idx_s: dict[str, dict[str, list[int]]] = {}
    b_idx_s: dict[str, dict[str, list[int]]] = {}
    for cn in synth_concepts:
        raw_c = _RAW_CONCEPT_SNIPPETS[cn]
        a_st = len(a_texts_s)
        a_texts_s.extend(raw_c[:10])
        b_st = len(b_texts_s)
        b_texts_s.extend(raw_c[20:30])
        a_idx_s[cn] = {"pos": list(range(a_st, a_st + 10)), "neg": []}
        b_idx_s[cn] = {"pos": list(range(b_st, b_st + 10)), "neg": []}
    for cn in synth_concepts:
        other_a = [i for oc in synth_concepts if oc != cn for i in a_idx_s[oc]["pos"][:3]]
        other_b = [i for oc in synth_concepts if oc != cn for i in b_idx_s[oc]["pos"][:3]]
        a_idx_s[cn]["neg"] = other_a
        b_idx_s[cn]["neg"] = other_b
    return {
        "concepts": synth_concepts,
        "A_discover_texts": a_texts_s,
        "B_eval_texts": b_texts_s,
        "A_discover_indices": a_idx_s,
        "B_eval_indices": b_idx_s,
    }


def _build_cross_target_rollup(target_summaries: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Build a compact cross-target & cross-regime rollup table (ordered by sparsity p_0 desc)."""
    ordered_targets = sorted(
        target_summaries.values(),
        key=lambda t: (-float(t.get("moe_sparsity_p0", 1.0)), str(t.get("target_model", ""))),
    )
    rows: list[dict[str, Any]] = []
    for ts in ordered_targets:
        for reg, reg_data in ts.get("regimes", {}).items():
            for pair_key, pdata in reg_data.get("layer_pairs", {}).items():
                ros = pdata["methods"]["rosetta_atlas_k8"]
                ros_z = pdata["methods"]["rosetta_z_standardized"]
                cent = pdata["methods"]["centroid_k1"]
                ora = pdata["methods"]["oracle_b_native"]
                shuf = pdata["methods"]["shuffled_r"]
                row: dict[str, Any] = {
                    "target_model": ts["target_model"],
                    "target_kind": ts["target_kind"],
                    "moe_sparsity_p0": ts["moe_sparsity_p0"],
                    "calibration_regime": reg,
                    "layer_pair": pair_key,
                    "rosetta_k8_median_auroc": ros["median_coalition_top5_auroc"],
                    "rosetta_z_median_auroc": ros_z["median_coalition_top5_auroc"],
                    "centroid_k1_median_auroc": cent["median_coalition_top5_auroc"],
                    "oracle_median_auroc": ora["median_coalition_top5_auroc"],
                    "shuffled_r_median_auroc": shuf["median_coalition_top5_auroc"],
                    "rosetta_k8_frac_gt_080": ros["frac_anchors_auroc_gt_080"],
                    "rosetta_k8_n_inverted_lt_050": ros["n_concepts_inverted_lt_050"],
                    "rosetta_k8_code_math_5_mean": ros["code_math_5_subset"]["mean_coalition_top5_auroc"],
                    "rosetta_k8_code_math_5_n_inverted": ros["code_math_5_subset"]["n_concepts_inverted_lt_050"],
                    "rosetta_z_minus_k8_median": float(
                        ros_z["median_coalition_top5_auroc"] - ros["median_coalition_top5_auroc"]
                    ),
                }
                if "moe_expert_overlap" in ros:
                    row["rosetta_k8_top8_expert_jaccard"] = ros["moe_expert_overlap"]["mean_top8_expert_jaccard"]
                    row["rosetta_k8_top1_expert_hit_rate"] = ros["moe_expert_overlap"]["top1_expert_hit_rate"]
                    row["rosetta_k8_frac_prose_hub_experts"] = ros["moe_expert_overlap"][
                        "frac_ported_in_prose_hub_experts"
                    ]
                rows.append(row)
    return {"ordered_by_sparsity_desc": rows}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Wave-3 Track A (`ROSETTA-ATLAS v2`): Zero-Corpus Dense -> Sparse MoE Neuron Porting"
    )
    p.add_argument("--model-a", default="NousResearch/Meta-Llama-3.1-8B", help="Fixed Source Model A")
    p.add_argument(
        "--target-model",
        default=None,
        help="Single Target Model B ID (e.g., Qwen/Qwen2.5-7B, allenai/OLMoE-1B-7B-0924, Qwen/Qwen3-30B-A3B)",
    )
    p.add_argument(
        "--target-models",
        default=None,
        help="Comma-separated list of Target Model B IDs (runs sequentially reusing Source A once!)",
    )
    p.add_argument("--layers-a", default="16,20", help="Comma-separated Source Model A layers")
    p.add_argument(
        "--layers-b",
        default="auto",
        help="Target Model B layers: 'auto' (canonical registry / proportional) or comma-separated ints",
    )
    p.add_argument(
        "--calibration-regimes",
        default="prose_only,mixed_60_20_20",
        help="Comma-separated unlabeled calibration regimes: prose_only,mixed_60_20_20",
    )
    p.add_argument("--n-fit", type=int, default=3600, help="Aligned unlabeled calibration tokens per regime")
    p.add_argument("--causal-ks", default="64,256", help="Comma-separated causal ablation k budgets")
    p.add_argument("--no-causal-ablation", action="store_true", help="Skip causal ablation stage")
    p.add_argument("--top-n-anchors", type=int, default=3, help="Monosemantic anchors discovered per concept on A")
    p.add_argument("--k-prototypes", type=int, default=8, help="Diverse pre-MLP prototypes saved per anchor")
    p.add_argument("--coalition-k", type=int, default=5, help="Top-k coalition size for held-out AUROC")
    p.add_argument("--batch-size", type=int, default=16, help="Forward pass batch size")
    p.add_argument("--device", default="auto", help="Compute device ('auto', 'cuda', 'cpu')")
    p.add_argument("--dtype", default="bfloat16", help="Model dtype ('bfloat16' or 'float32')")
    p.add_argument("--seed", type=int, default=42, help="Global deterministic seed")
    p.add_argument(
        "--source-a-cache",
        default=None,
        help="Optional .pt cache path to save/reload Stage 1 Source A extraction across separate runs",
    )
    p.add_argument("--output-dir", default="results/wave3_frontier/rosetta_v2", help="Output directory")
    p.add_argument("--dryrun-synthetic", action="store_true", help="Run tiny CPU synthetic end-to-end verification")
    p.add_argument(
        "--dryrun-target-moe",
        action="store_true",
        help="With --dryrun-synthetic, run synthetic MoE Target B (or pass --dryrun-moe-format)",
    )
    p.add_argument(
        "--dryrun-moe-format",
        default="module_list",
        choices=["module_list", "fused_3d", "both"],
        help="Synthetic MoE format when --dryrun-target-moe is set",
    )
    return p.parse_args(argv)


def _resolve_target_model_list(args: argparse.Namespace) -> list[str]:
    if args.dryrun_synthetic:
        if args.target_models:
            return _parse_str_list(args.target_models)
        if args.target_model:
            return [str(args.target_model)]
        if args.dryrun_target_moe:
            if args.dryrun_moe_format == "both":
                return ["synthetic_moe_modulelist", "synthetic_moe_fused3d"]
            if args.dryrun_moe_format == "fused_3d":
                return ["synthetic_moe_fused3d"]
            return ["synthetic_moe_modulelist"]
        return ["synthetic_dense"]

    targets: list[str] = []
    if args.target_models:
        targets.extend(_parse_str_list(args.target_models))
    if args.target_model:
        if str(args.target_model) not in targets:
            targets.append(str(args.target_model))
    if not targets:
        targets = ["Qwen/Qwen2.5-7B"]
    return targets


def run_rosetta_v2(args: argparse.Namespace) -> dict[str, Any]:
    """Execute full Wave-3 Track A (`ROSETTA-ATLAS v2`) pipeline with atomic per-target checkpoints."""
    t0 = time.perf_counter()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    regimes = _parse_str_list(args.calibration_regimes)
    for r in regimes:
        if r not in CALIBRATION_REGIMES:
            raise ValueError(f"Unsupported calibration regime {r!r}; expected subset of {CALIBRATION_REGIMES}")

    device = torch.device("cpu") if args.dryrun_synthetic else resolve_compute_device(args.device)
    dtype = torch.float32 if args.dryrun_synthetic else resolve_model_dtype(args.dtype, device)
    linalg_dev = torch.device("cpu") if args.dryrun_synthetic else resolve_rosetta_linalg_device(device)
    target_models = _resolve_target_model_list(args)

    # 1. Build & strictly verify ALL corpora (exact + substring + 8-word shingle zero overlap!)
    full_concept_corpus = build_24_concept_corpus(seed=int(args.seed))
    n_fit = min(100, int(args.n_fit)) if args.dryrun_synthetic else int(args.n_fit)
    cal_bundle = build_calibration_pools(
        regimes=regimes,
        n_fit=n_fit,
        dryrun_synthetic=bool(args.dryrun_synthetic),
        seed=int(args.seed),
        concept_corpus=full_concept_corpus,
    )

    if args.dryrun_synthetic:
        concept_corpus_run = _build_dryrun_concept_slice(full_concept_corpus)
        layers_a = [3, 4]
        causal_ks = [min(k, 16) for k in _parse_int_list(args.causal_ks)]
        causal_ks = list(dict.fromkeys(causal_ks))
        # Slice prose pool to fast size for dryrun after full overlap check already passed
        cal_pools_run = {
            k: list(v[:16] if k == "prose" else v[:10]) for k, v in cal_bundle["pools"].items()
        }
        model_a_id = "synthetic_dense_a"
        model_a_syn, tok_a, _, _ = build_synthetic_rosetta_models(
            device=device, dtype=dtype, target_mode="dense", seed=int(args.seed)
        )
    else:
        concept_corpus_run = full_concept_corpus
        layers_a = _parse_int_list(args.layers_a)
        causal_ks = _parse_int_list(args.causal_ks)
        cal_pools_run = cal_bundle["pools"]
        model_a_id = str(args.model_a)
        model_a_syn = None
        tok_a = load_hf_tokenizer_clean(args.model_a)

    # 2. Stage 1: Source A extraction (or reload from --source-a-cache!)
    h_fp = hashlib.sha256()
    h_fp.update(f"model={model_a_id}|layers={layers_a}|dtype={dtype}|".encode("utf-8"))
    h_fp.update(f"top_n={int(args.top_n_anchors)}|k_proto={int(args.k_prototypes)}|seed={int(args.seed)}|".encode("utf-8"))
    h_fp.update(f"concepts={concept_corpus_run['concepts']}|".encode("utf-8"))
    for txt in concept_corpus_run["A_discover_texts"]:
        h_fp.update(txt.encode("utf-8"))
        h_fp.update(b"\x00")
    for pname in sorted(cal_pools_run.keys()):
        h_fp.update(f"pool={pname}:".encode("utf-8"))
        for passage in cal_pools_run[pname]:
            h_fp.update(passage.encode("utf-8"))
            h_fp.update(b"\x00")
    expected_cache_fp = h_fp.hexdigest()

    source_a_bundle: dict[str, Any] | None = None
    cache_path = Path(args.source_a_cache) if args.source_a_cache else None
    if cache_path is not None and cache_path.exists():
        loaded = torch.load(cache_path, map_location="cpu", weights_only=False)
        pools_needed = set(cal_pools_run.keys())
        pools_cached = set(loaded.get("pool_captures", {}).keys())
        if (
            loaded.get("cache_fingerprint") == expected_cache_fp
            and loaded.get("model_a_id") == model_a_id
            and list(loaded.get("layers_a", [])) == list(layers_a)
            and list(loaded.get("concepts", [])) == list(concept_corpus_run["concepts"])
            and pools_needed.issubset(pools_cached)
        ):
            source_a_bundle = loaded
            print(f"[Stage 1] Reloaded cached Source A bundle <- {cache_path}", flush=True)
        else:
            print(
                f"[Stage 1] Source A cache at {cache_path} did not match config/corpus fingerprint; recomputing fresh.",
                flush=True,
            )

    if source_a_bundle is None:
        print(
            f"[Stage 1] Extracting Source A ({model_a_id}) layers={layers_a} on {device} ({dtype})...",
            flush=True,
        )
        model_a = model_a_syn if args.dryrun_synthetic else load_hf_causal_lm_clean(args.model_a, device, dtype)
        assert model_a is not None
        source_a_bundle = run_source_a_stage(
            model_a,
            tok_a,
            model_a_id=model_a_id,
            concept_corpus=concept_corpus_run,
            cal_pools=cal_pools_run,
            layers_a=layers_a,
            top_n_anchors=int(args.top_n_anchors),
            k_prototypes=int(args.k_prototypes),
            batch_size=int(args.batch_size),
        )
        source_a_bundle["cache_fingerprint"] = expected_cache_fp
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_cache = cache_path.with_suffix(cache_path.suffix + ".tmp")
            torch.save(source_a_bundle, tmp_cache)
            tmp_cache.replace(cache_path)
            print(f"[Stage 1] Saved Source A cache -> {cache_path}", flush=True)

        if not args.dryrun_synthetic:
            _free_model_memory(model_a)
            del model_a
            gc.collect()

    # 3. Stage 2: Sequential Target B sweep (reusing Source A across ALL targets & BOTH calibration regimes!)
    config_block: dict[str, Any] = {
        "track": "wave3_track_a_rosetta_v2",
        "model_a": model_a_id,
        "target_models": target_models,
        "layers_a": list(layers_a),
        "layers_b_spec": str(args.layers_b),
        "calibration_regimes": regimes,
        "n_fit_requested": int(n_fit),
        "prose_corpus_source": cal_bundle["prose_source"],
        "corpus_overlap_gate": cal_bundle["overlap_report"],
        "causal_ks": list(causal_ks),
        "run_causal_ablation": not bool(args.no_causal_ablation),
        "top_n_anchors": int(args.top_n_anchors),
        "k_prototypes": int(args.k_prototypes),
        "coalition_k": int(args.coalition_k),
        "n_concepts_evaluated": len(concept_corpus_run["concepts"]),
        "dryrun_synthetic": bool(args.dryrun_synthetic),
        "seed": int(args.seed),
        "compute_device": str(device),
        "linalg_device": str(linalg_dev),
        "dtype": str(dtype),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
    }

    target_summaries: dict[str, Any] = {}
    all_details: list[dict[str, Any]] = []

    for tgt_id in target_models:
        print(
            f"[Stage 2] Loading Target B ({tgt_id}) on {device} ({dtype}); linalg_device={linalg_dev}...",
            flush=True,
        )
        if args.dryrun_synthetic:
            mode_map = {
                "synthetic_dense": "dense",
                "synthetic_moe_modulelist": "moe_modulelist",
                "synthetic_moe_fused3d": "moe_fused3d",
                "synthetic_moe_fused3d_unnorm": "moe_fused3d_unnorm",
            }
            syn_mode = mode_map.get(tgt_id, "moe_modulelist" if args.dryrun_target_moe else "dense")
            _, _, model_b, tok_b = build_synthetic_rosetta_models(
                device=device, dtype=dtype, target_mode=syn_mode, seed=int(args.seed)
            )
            adapter_b = inspect_model(model_b, warn_on_post_norm=False)
            layers_b = [3, 4]
        else:
            tok_b = load_hf_tokenizer_clean(tgt_id)
            model_b = load_hf_causal_lm_clean(tgt_id, device, dtype)
            adapter_b = inspect_model(model_b, warn_on_post_norm=False)
            layers_b = resolve_target_layers(
                tgt_id,
                adapter_b,
                layers_a=layers_a,
                n_layers_a=int(source_a_bundle["n_layers_a"]),
                layers_b_spec=args.layers_b,
            )

        layer_pairs = list(zip(layers_a, layers_b))
        print(f"[Stage 2] Target {tgt_id}: arch={adapter_b.arch}, layer_pairs={layer_pairs}, regimes={regimes}", flush=True)

        tgt_res = run_target_b_stage(
            model_b,
            tok_b,
            tok_a,
            target_model_id=tgt_id,
            source_a_bundle=source_a_bundle,
            concept_corpus=concept_corpus_run,
            cal_pools=cal_pools_run,
            regimes=regimes,
            layer_pairs=layer_pairs,
            n_fit=n_fit,
            seed=int(args.seed),
            batch_size=int(args.batch_size),
            causal_ks=causal_ks,
            coalition_k=int(args.coalition_k),
            run_causal_ablation=not bool(args.no_causal_ablation),
            linalg_device=linalg_dev,
        )

        tgt_details = tgt_res.pop("details")
        target_summaries[tgt_id] = tgt_res
        all_details.extend(tgt_details)

        # Atomic per-target JSON + JSONL checkpoints!
        slug = tgt_res["target_slug"]
        tgt_json_path = out_dir / f"target_{slug}_summary.json"
        tgt_jsonl_path = out_dir / f"target_{slug}_details.jsonl"
        atomic_write_json(tgt_json_path, {"config": config_block, "target": tgt_res})
        atomic_write_jsonl(tgt_jsonl_path, tgt_details)
        print(
            f"[Checkpoint] Saved {tgt_json_path} & {tgt_jsonl_path} ({len(tgt_details)} rows) "
            f"in {tgt_res['elapsed_seconds']:.2f}s",
            flush=True,
        )

        if not args.dryrun_synthetic:
            _free_model_memory(model_b)
            del model_b
            gc.collect()

    elapsed_total = time.perf_counter() - t0
    summary_out: dict[str, Any] = {
        "config": config_block,
        "source_a_summary": {
            "model_a": model_a_id,
            "n_layers_a": int(source_a_bundle["n_layers_a"]),
            "d_model_a": int(source_a_bundle["d_model_a"]),
            "anchor_A_discover_summary": {
                f"L{l}": v for l, v in source_a_bundle["summary_a_auroc"].items()
            },
        },
        "targets": target_summaries,
        "cross_target_rollup": _build_cross_target_rollup(target_summaries),
        "elapsed_seconds": round(float(elapsed_total), 3),
    }

    summary_path = out_dir / "rosetta_v2_summary.json"
    details_path = out_dir / "rosetta_v2_details.jsonl"
    atomic_write_json(summary_path, summary_out)
    atomic_write_jsonl(details_path, all_details)
    print(
        f"[Done] Saved {summary_path} and {details_path} ({len(all_details)} rows) in {elapsed_total:.2f}s.",
        flush=True,
    )
    return summary_out


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_rosetta_v2(args)


if __name__ == "__main__":
    main()
