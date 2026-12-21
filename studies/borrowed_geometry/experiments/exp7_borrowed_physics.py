"""Experiment 7 Master Runner: Borrowed Physics, Universal Frozen Bus, & Referee Controls.

Modular, phase-resumable, disk-bounded (<45 GB peak HF cache) runner:
  - ``7a_referee``       : ProtGPT2 confound fix (GPT-2-large + ProtGPT2 with pre-readout RMSNorm
                           & native-corpus InputStatsMatcher + ProGen2-large 2.7B RoPE protein AR)
                           and true double-necessity Falcon-Mamba-7B <-> Qwen2.5-7B stitch sweep
                           (plus RandomInit(Mamba), RowShuffle(Mamba), and RS stitch controls).
  - ``7b_physics_scale`` : Strictly causal physics baselines + 3.2M MT-RoPE-RandPos scratch baselines
                           on P1-ID, P2, P3, followed by the Zero-Backprop Frozen Universal Bus
                           (joint 1A+C1a+L4B + C1a-only ablation) + Task-Specific Linear upper bound
                           across the scale ladder (0.5B -> 7B -> 32B -> 72B + Llama-3.1-70B).
  - ``7c_autopsy_demos`` : 7B -> 32B -> 72B physics circuit autopsy on P1-ID & P2, cross-family
                           bidirectional zero-shot physics stitching (Llama-70B <-> Qwen-72B),
                           and Plate X live closed-loop demo trajectory generation (<40 KB JSONs).
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from studies.borrowed_geometry.lib.backbones import (
    CALIBRATION_TEXTS,
    FrozenHFSlice,
    InputStatsMatcher,
    RoPETransformer,
    ScalarRMSMatcher,
    calibrate_layer_stats,
    evict_hf_model_cache,
)
from studies.borrowed_geometry.lib.exp7_mechanisms import (
    BUS_TOTAL_DIM,
    CanonicalUniversalBusTask,
    evaluate_zero_backprop_ridge,
    pack_task_batch_to_bus,
    run_mamba_qwen_split_sweep,
    run_physics_circuit_autopsy,
)
from studies.borrowed_geometry.lib.geometry import (
    _batch_task_error,
    _compute_stitch_summary_metrics,
    _decode_from_backbone_exit,
    _model_readout_from_captured,
    _run_model_capture_layer_steps,
    _run_second_half_and_readout,
    _split_backbone_halves,
    evaluate_zero_shot_stitch,
    fit_closed_form_ridge_stitch,
)
from studies.borrowed_geometry.lib.mechanistic import probe_english_heads_streamed
from studies.borrowed_geometry.lib.physics_tasks import (
    DoublePendulumTask,
    HaarLorenz63Task,
    PlanarArm2LinkTask,
    _arm_features_from_kinematics,
    _pack_paired_sequence,
    evaluate_physics_baselines,
    run_lorenz_closed_loop_rollout,
    run_planar_arm_closed_loop,
)
from studies.borrowed_geometry.lib.tasks import (
    InContextBilinearRegressionTask,
    InContextLDSTask,
    InContextLinearRegressionTask,
    TaskBatch,
    derive_seed,
)
from studies.borrowed_geometry.lib.transfer import (
    LinearTransferModel,
    TrainConfig,
    train_transfer,
)
from studies.borrowed_geometry.lib.whitebox import (
    _select_top_english_circuit_heads,
    find_topological_split,
)
from studies.borrowed_geometry.run_exp1 import DTYPE_MAP, _atomic_write_json
from studies.borrowed_geometry.run_exp6 import _build_synthetic_arch_dir

ALL_PHASES: tuple[str, ...] = ("7a_referee", "7b_physics_scale", "7c_autopsy_demos")

# 32 diverse natural protein FASTA-style amino-acid sequences for ProtGPT2 / ProGen2 calibration.
PROTEIN_CALIBRATION_SEQS: tuple[str, ...] = (
    "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR",
    "MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH",
    "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN",
    "MGDVEKGKKIFIMKCSQCHTVEKGGKHKTGPNLHGLFGRKTGQAPGYSYTAANKNKGIIWGEDTLMEYLENPKKYIPGTKMIFVGIKKKEERADLIAYLKKATNE",
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
    "MGLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETLEKFDKFKHLKSEDEMKASEDLKKHGATVLTALGGILKKKGHHEAEIKPLAQSHATKHKIPVKYLEFISECIIQVLQSKHPGDFGADAQGAMNKALELFRKDMASNYKELGFQG",
    "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL",
    "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK",
    "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHQYREQIKRVKDSDDVPMVLVGNKCDLAARTVESRQAQDLARSYGIPYIETSAKTRQGVEDAFYTLVREIRQHKLRKLNPPDESGPGCMSCKCVLS",
    "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGPDEAPRMPEAAPPVAPAPAAPTPAAPAPAPSWPLSSSVPSQKTYQGSYGFRLGFLHSGTAKSVTCTYSPALNKMFCQLAKTCPVQLWVDSTPPPGTRVRAMAIYKQSQHMTEVVRRCPHHERCSDSDGLAPPQHLIRVEGNLRVEYLDDRNTFRHSVVVPYEPPEVGSDCTTIHYNYMCNSSCMGGMNRRPILTIITLEDSSGNLLGRNSFEVRVCACPGRDRRTEEENLRKKGEPHHELPPGSTKRALPNNTSSSPQPKKKPLDGEYFTLQIRGRERFEMFRELNEALELKDAQAGKEPGGSRAHSSHLKSKKGQSTSRHKKLMFKTEGPDSD",
    "MKWVTFISLLFLFSSAYSRGVFRRDAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCPFEDHVKLVNEVTEFAKTCVADESAENCDKSLHTLFGDKLCTVATLRETYGEMADCCAKQEPERNECFLQHKDDNPNLPRLVRPEVDVMCTAFHDNEETFLKKYLYEIARRHPYFYAPELLFFAKRYKAAFTECCQAADKAACLLPKLDELRDEGKASSAKQRLKCASLQKFGERAFKAWAVARLSQRFPKAEFAEVSKLVTDLTKVHTECCHGDLLECADDRADLAKYICENQDSISSKLKECCEKPLLEKSHCIAEVENDEMPADLPSLAADFVESKDVCKNYAEAKDVFLGMFLYEYARRHPDYSVVLLLRLAKTYETTLEKCCAAADPHECYAKVFDEFKPLVEEPQNLIKQNCELFEQLGEYKFQNALLVRYTKKVPQVSTPTLVEVSRNLGKVGSKCCKHPEAKRMPCAEDYLSVVLNQLCVLHEKTPVSDRVTKCCTESLVNRRPCFSALEVDETYVPKEFNAETFTFHADICTLSEKERQIKKQTALVELVKHKPKATKEQLKAVMDDFAAFVEKCCKADDKETCFAEEGKKLVAASQAALGL",
    "MKKTAIAIAVALAGFATVAQAAPKDNTWYTGAKLGWSQYHDTGFINNNGPTHENQLGAGAFGGYQVNPYVGFEMGYDWLGRMPYKGSVENGAYKAQGVQLTAKLGYPITDDLDIYTRLGGMVWRADTKSNVYGKNHDTGVSPVFAGGVEYAITPEIATRLEYQWTNNIGDAHTIGTRPDNGMLSLGVSYRFGQGEAAPVVAPAPAPAPEVQTKHFTLKSDVLFNFNKATLKPEGQAALDQLYSQLSNLDPKDGSVVVLGYTDRIGSDAYNQGLSERRAQSVVDYLISKGIPADKISARGMGESNPVTGNTCDNVKQRAALIDCLAPDRRVEIEVKGIKDVVTQPQA",
    "MADQLTEEQIAEFKEAFSLFDKDGDGTITTKELGTVMRSLGQNPTEAELQDMINEVDADGNGTIDFPEFLTMMARKMKDTDSEEEIREAFRVFDKDGNGYISAAELRHVMTNLGEKLTDEEVDEMIREADIDGDGQVNYEEFVQMMTAK",
    "MGKVKVGVNGFGRIGRLVTRAAFNSGKVDIVAINDPFIDLNYMVYMFQYDSTHGKFHGTVKAENGKLVINGNPITIFQERDPSKIKWGDAGAEYVVESTGVFTTMEKAGAHLQGGAKRVIISAPSADAPMFVMGVNHEKYDNSLKIISNASCTTNCLAPLAKVIHDNFGIVEGLMTTVHAITATQKTVDGPSGKLWRDGRGALQNIIPASTGAAKAVGKVIPELNGKLTGMAFRVPTANVSVVDLTCRLEKPAKYDDIKKVVKQASEGPLKGILGYTEHQVVSSDFNSDTHSSTFDAGAGIALNDHFVKLISWYDNEFGYSNRVVDLMAHMASKE",
    "MDDDIAALVVDNGSGMCKAGFAGDDAPRAVFPSIVGRPRHQGVMVGMGQKDSYVGDEAQSKRGILTLKYPIEHGIVTNWDDMEKIWHHTFYNELRVAPEEHPVLLTEAPLNPKANREKMTQIMFETFNTPAMYVAIQAVLSLYASGRTTGIVMDSGDGVTHTVPIYEGYALPHAILRLDLAGRDLTDYLMKILTERGYSFTTTAEREIVRDIKEKLCYVALDFEQEMATAASSSSLEKSYELPDGQVITIGNERFRCPEALFQPSFLGMESCGIHETTFNSIMKCDVDIRKDLYANTVLSGGTTMYPGIADRMQKEITALAPSTMKIKIIAPPERKYSVWIGGSILASLSTFQQMWISKQEYDESGPSIVHRKCF",
    "MRECISIHVGQAGVQIGNACWELYCLEHGIQPDGQMPSDKTIGGGDDSFNTFFSETGAGKHVPRAVFVDLEPTVIDEVRTGTYRQLFHPEQLITGKEDAANNYARGHYTIGKEIIDLVLDRIRKLADQCTGLQGFLVFHSFGGGTGSGFTSLLMERLSVDYGKKSKLEFSIYPAPQVSTAVVEPYNSILTTHTTLEHSDCAFMVDNEAIYDICRRNLDIERPTYTNLNRLISQIVSSITASLRFDGALNVDLTEFQTNLVPYPRIHFPLATYAPVISAEKAYHEQLSVAEITNACFEPANQMVKCDPRHGKYMACCLLYRGDVVPKDVNAAIATIKTKRSIQFVDWCPTGFKVGINYQPPTVVPGGDLAKVQRAVCMLSNTTAIAEAWARLDHKFDLMYAKRAFVHWYVGEGMEEGEFSEAREDMAALEKDYEEVGVDSVEGEGEEEGEEY",
    "MKKVLGVILGGLLLLLSLGAVAAAEGKITVFAAASLTNAMQDIATQFKKEKGVDVVSSFASSSTLARQIEAGAPADLFISADQKWMDYAVDKKAIDTATRQTLLGNSLVVVAPKASVQKDFTIDSKTNWTSLLNGGRLAVGDPEHVPAGIYAKEALQKLGAWDTLSPKLAPAEDVRGALALVERNEAPLGIVYGSDAVASKGVKVVATFPEDSHKKVEYPVAVVEGHNNATVKAFYDYLKGPQAAEIFKRYGFTIK",
    "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGILRNAKLKPVYDSLDAVRRAALINMVFQMGETGVAGFTNSLRMLQQKRWDEAAVNLAKSRWYNQTPNRAKRVITTFRTGTWDAYKNL",
    "MKKLLFAIPLVVPFYSHSAETVESCLAKPHTENSFTNVWKDDKTLDRYANYEGCLWNATGVVVCTGDETQCYGTWVPIGLAIPENEGGGSEGGGSEGGGSEGGGTKPPEYGDTPIPGYTYINPLDGTYPPGTEQNPANPNPSLEESQPLNTFMFQNNRFRNRQGALTVYTGTVTQGTDPVKTYYQYTPVSSKAMYDAYWNGKFRDCAFHSGFNEDPFVCEYQGQSSDLPQPPVNAGGGSGGGSGGGSEGGGSEGGGSEGGGSEGGGSGGGSGSGDFDYEKMANANKGAMTENADENALQSDAKGKLDSVATDYGAAIDGFIGDVSGLANGNGATGDFAGSNSQMAQVGDGDNSPLMNNFRQYLPSLPQSVECRPFVFSAGKPYEFSIDCDKINLFRGVFAFLLYVATFMYVFSTFANILRNKES",
    "MSHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAFNVEFDDSQDKAVLKGGPLDGTYRLIQFHFHWGSLDGQGSEHTVDKKKYAAELHLVHWNTKYGDFGKAVQQPDGLAVLGIFLKVGSAKPGLQKVVDVLDSIKTKGKSADFTNFDPRGLLPESLDYWTYPGSLTTPPLLECVTWIVLKEPISVSSEQVLKFRKLNFNGEGEPEELMVDNWRPAQPLKNRQIKASFK",
    "AKVFERCELARTLKRLGMDGYRGISLANWMCLAKWESGYNTRATNYNAGDRSTDYGIFQINSRYWCNDGKTPGAVNACHLSCSALLQDNIADAVACAKRVVRDPQGIRAWVAWRNRCQNRDVRQYVQGCGV",
    "MQYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE",
    "MKKAVINGEQIRSISDLHQTLKKELALPEYYGENLDALWDCLTGWVEYPLVLEWRQFEQSKQLTENGAESVLQVFREAKAEGCDITIILS",
    "MKQLEDKVEELLSKNYHLENEVARLKKLVGER",
    "MNKSQLIDKIAAGADISKAAAGRALDAIIASVTESLKEGDDVALVGFGTFAVKERAARTGRNPQTGKEITIAAAKVPSFRAGKALKDAVN",
    "MKLSLVAAMLLLLSAARAEEEDKKEDVGTVVGIDLGTTYSCVGVFKNGRVEIIANDQGNRITPSYVAFTPEGERLIGDAAKNQLTSNPENTVFDAKRLIGRTWNDPSVQQDIKFLPFKVVEKKTKPYIQVDIGGGQTKTFAPEEISAMVLTKMKETAEAYLGKKVTHAVVTVPAYFNDAQRQATKDAGTIAGLNVMRIINEPTAAAIAYGLDKREGEKNILVFDLGGGTFDVSLLTIDNGVFEVVATNGDTHLGGEDFDQRVMEHFIKLYKKKTGKDVRKDNRAVQKLRREVEKAKRALSSQHQARIEIESFYEGEDFSETLTRAKFEELNMDLFRSTMKPVQKVLEDSDLKKSDIDEIVLVGGSTRIPKIQQLVKEFFNGKEPSRGINPDEAVAYGAAVQAGVLSGDQDTGDLVLLDVCPLTLGIETVGGVMTKLIPRNTVVPTKKSQIFSTASDNQPTVTIKVYEGERPLTKDNHLLGTFDLTGIPPAPRGVPQIEVTFEIDVNGILRVTAEDKGTGNKNKITITNDQNRLTPEEIERMVNDAEKFAEEDKKLKERIDTRNELESYAYSLKNQIGDKEKLGGKLSSEDKETMEKAVEEKIEWLESHQDADIEDFKAKKKELEEIVQPIISKLYGSAGPPPTGEEDTAEKDEL",
    "MSAIQAAWPSGTECIAKYNFHGTAEQDLPFCKGDVLTIVAVTKDPNWYKAKNKVGREGIIPANYVQKREGVKAGTKLSLMPWFHGKITREQAERLLYPPETGLFLVRESTNYPGDYTLCVSCDGKVEHYRIMYHASKLSIDEEVYFENLMQLVEHYTSDADGLCTRLIKPKVMEGTVAAQDEFYRSGWALNMKELKLLQTIGKGEFGDVMLGDYRGNKVAVKCIKNDATAQAFLAEASVMTQLRHSNLVQLLGVIVEEKGGLYIVTEYMAKGSLVDYLRSRGRSVLGGDCLLKFSLDVCEAMEYLEGNNFVHRDLAARNVLVSEDNVAKVSDFGLTKEASSTQDTGKLPVKWTAPEALREKKFSTKSDVWSFGILLWEIYSFGRVPYPRIPLKDVVPRVEKGYKMDAPDGCPPAVYEVMKNCWHLDAAMRPSFLQLREQLEHIKTHELHL",
    "MANLGCWMLVLFVATWSDLGLCKKRPKPGGWNTGGSRYPGQGSPGGNRYPPQGGGGWGQPHGGGWGQPHGGGWGQPHGGGWGQPHGGGWGQGGGTHSQWNKPSKPKTNMKHMAGAAAAGAVVGGLGGYMLGSAMSRPIIHFGSDYEDRYYRENMHRYPNQVYYRPMDEYSNQNNFVHDCVNITIKQHTVTTTTKGENFTETDVKMMERVVEQMCITQYERESQAYYQRGSSMVLFSSPPVILLISFLIFLIVG",
    "MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTKEQVTNVGGAVVTGVTAVAQKTVEGAGSIAAATGFVKKDQLGKNEEGAPQEGILEDMPVDPDNEAYEMPSEEGYQDYEPEA",
    "MSDKIIHLTDDSFDTDVLKADGAILVDFWAEWCGPCKMIAPILDEIADEYQGKLTVAKLNIDQNPGTAPKYGIRGIPTLLLFKNGEVAATKVGALSKGQLKEFLDANLA",
    "MATGSRTSLLLAFGLLCLPWLQEGSAFPTIPLSRLFDNAMLRAHRLHQLAFDTYQEFEEAYIPKEQKYSFLQNPQTSLCFSESIPTPSNREETQQKSNLELLRISLLLIQSWLEPVQFLRSVFANSLVYGASDSNVYDLLKDLEEGIQTLMGRLEDGSPRTGQIFKQTYSKFDTNSHNDDALLKNYGLLYCFRKDMDKVETFLRIVQCRSVEGSCGF",
    "MKLLILTCLVAVALARPKHPIKHQGLPQEVLNENLLRFFVAPFPEVFGKEKVNELSKDIGSESTEDQAMEDIKQMEAESISSSEEIVPNSVEQKHIQKEDVPSERYLGYLEQLLRLKKYKVPQLEIVPNSAEERLHSMKEGIHAQQKEPMIGVNQELAYFYPELFRQFYQLDAYPSGAWYYVPLGTQYTDAPSFSDIPNPIGSENSEKTTMPLW",
)

# Scale ladder specification for Phase 7b / 7c.
# Uses saved Exp-5 calib_rms for ScalarRMSMatcher (zero full-model download on 32B/70B/72B!).
SCALE_LADDER_SPECS: tuple[dict[str, Any], ...] = (
    {
        "tag": "qwen_0p5b",
        "repo_id": "Qwen/Qwen2.5-0.5B",
        "arch": "qwen2",
        "slice_bounds": (10, 15),
        "calib_rms": 0.285,
        "grad_ckpt": False,
        "batch_size": 64,
        "is_large": False,
    },
    {
        "tag": "qwen_7b",
        "repo_id": "Qwen/Qwen2.5-7B",
        "arch": "qwen2",
        "slice_bounds": (10, 15),
        "calib_rms": 1.212,
        "grad_ckpt": False,
        "batch_size": 64,
        "is_large": False,
    },
    {
        "tag": "qwen_32b",
        "repo_id": "Qwen/Qwen2.5-32B",
        "arch": "qwen2",
        "slice_bounds": (33, 38),
        "calib_rms": 2.283,
        "grad_ckpt": True,
        "batch_size": 32,
        "is_large": True,
    },
    {
        "tag": "qwen_72b",
        "repo_id": "Qwen/Qwen2.5-72B",
        "arch": "qwen2",
        "slice_bounds": (58, 63),
        "calib_rms": 2.040,
        "grad_ckpt": True,
        "batch_size": 32,
        "is_large": True,
    },
    {
        "tag": "llama_70b",
        "repo_id": "unsloth/Meta-Llama-3.1-70B",
        "fallback_repos": (
            ("meta-llama/Llama-3.1-70B", (34, 39), True),
            ("meta-llama/Llama-3.1-8B", (12, 17), False),
            ("Qwen/Qwen2.5-14B", (20, 25), False),
        ),
        "arch": "llama",
        "slice_bounds": (34, 39),
        "calib_rms": 1.0,
        "grad_ckpt": True,
        "batch_size": 32,
        "is_large": True,
    },
)

PHYSICS_TASK_SPECS: dict[str, dict[str, Any]] = {
    "p1_id": {"cls": PlanarArm2LinkTask, "d_x": 8, "d_y": 2, "label": "P1-ID (2-Link Arm)"},
    "p2": {"cls": HaarLorenz63Task, "d_x": 3, "d_y": 3, "label": "P2 (Haar Lorenz-63)"},
    "p3": {"cls": DoublePendulumTask, "d_x": 6, "d_y": 2, "label": "P3 (Double Pendulum)"},
}


# ---------------------------------------------------------------------------
# Generic Helpers (Resume, Eviction, Tasks, Checkpoints, Probes)
# ---------------------------------------------------------------------------

def _is_valid_json(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and len(data) > 0
    except Exception:
        return False


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _maybe_evict(repo_id: str, tag: str, is_large: bool, dry: bool, no_evict: bool) -> None:
    if is_large and not dry and not no_evict:
        free_gb = evict_hf_model_cache(repo_id)
        print(f"[Exp7 Cache:{tag}] evicted {repo_id} -> {free_gb:.1f} GB free", flush=True)


def _make_referee_task(task_kind: str) -> Any:
    if task_kind == "c1a":
        return InContextLinearRegressionTask(d=8, noise_std=0.1)
    if task_kind == "l4b":
        return InContextBilinearRegressionTask(d=4, noise_std=0.1)
    if task_kind == "c2":
        return InContextLDSTask(d=6, rho=0.98)
    raise ValueError(f"Unknown referee task_kind: {task_kind!r}")


_TRAIN_PHYSICS_POOL_CACHE: dict[str, Any] = {}


def _make_physics_task(task_key: str, dry: bool = False, for_train: bool = False) -> Any:
    spec = PHYSICS_TASK_SPECS.get(task_key)
    if spec is None:
        raise ValueError(f"Unknown physics task_key: {task_key!r}")
    if dry:
        return spec["cls"](aux_points=32)
    if for_train and task_key in ("p2", "p3"):
        if task_key not in _TRAIN_PHYSICS_POOL_CACHE:
            _TRAIN_PHYSICS_POOL_CACHE[task_key] = spec["cls"](pool_size=4096, pool_length=64)
        return _TRAIN_PHYSICS_POOL_CACHE[task_key]
    return spec["cls"]()


def _make_train_cfg(
    *,
    steps: int,
    dry: bool,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
    train_min_len: int = 4,
    train_max_len: int = 16,
    eval_lengths: Sequence[int] = (16, 32, 64),
    rand_pos_max: int = 0,
    save_ckpt_path: Path | None = None,
) -> TrainConfig:
    total_steps = 3 if dry else int(steps)
    bs = min(batch_size, 4) if dry else int(batch_size)
    ev_lens = (8, 16) if dry else tuple(int(L) for L in eval_lengths)
    ev_n = 4 if dry else 256
    ev_bs = 4 if dry else min(int(batch_size), 32)
    rp = min(rand_pos_max, 32) if (dry and rand_pos_max > 0) else int(rand_pos_max)
    return TrainConfig(
        seed=int(seed),
        total_steps=total_steps,
        batch_size=bs,
        lr=float(lr),
        warmup_steps=1 if dry else min(300, max(1, total_steps // 10)),
        train_min_len=min(train_min_len, 4) if dry else int(train_min_len),
        train_max_len=min(train_max_len, 8) if dry else int(train_max_len),
        eval_lengths=ev_lens,
        eval_every=3 if dry else min(1000, total_steps),
        eval_samples_per_length=ev_n,
        eval_batch_size=ev_bs,
        log_every=3 if dry else min(500, total_steps),
        rand_pos_max=rp,
        loss_kind="mse",
        save_checkpoint_path=str(save_ckpt_path) if save_ckpt_path is not None else None,
        grad_accum_steps=1,
    )


def _strip_tensors_for_json(obj: Any) -> Any:
    if isinstance(obj, Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _strip_tensors_for_json(v) for k, v in obj.items() if k not in ("W_out", "b_out")}
    if isinstance(obj, (list, tuple)):
        return [_strip_tensors_for_json(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def _resolve_scale_source(
    spec: dict[str, Any],
    dry: bool,
    tmp_dir: Path | None,
    seed: int = 7000,
) -> tuple[str | Path, str, tuple[int, int], bool]:
    """Resolve model source path/repo_id, effective repo_id, slice_bounds, and is_large."""
    if dry:
        assert tmp_dir is not None
        src, _ = _build_synthetic_arch_dir(
            tag=spec["tag"],
            arch=spec["arch"],
            seed=seed,
            base_tmp=tmp_dir,
            n_layers=6,
        )
        return src, spec["repo_id"], (1, 4), False

    repo_id = spec["repo_id"]
    bounds = tuple(spec["slice_bounds"])
    is_large = bool(spec.get("is_large", False))
    fallbacks = spec.get("fallback_repos", ())
    if not fallbacks:
        return repo_id, repo_id, bounds, is_large

    from huggingface_hub import HfApi

    api = HfApi()
    candidates = [(repo_id, bounds, is_large), *fallbacks]
    for cand_repo, cand_bounds, cand_large in candidates:
        try:
            api.model_info(cand_repo)
            return cand_repo, cand_repo, tuple(cand_bounds), bool(cand_large)
        except Exception as exc:
            print(f"[Exp7 Resolve] {cand_repo} unavailable ({type(exc).__name__}: {exc}); trying fallback", flush=True)
    raise RuntimeError(f"All HF candidates failed for {spec['tag']}: {[c[0] for c in candidates]}")


def _load_or_build_english_probe(
    tag: str,
    src: str | Path,
    layer_indices: Sequence[int],
    ref_probes_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Load saved English probe from Exp 5/6 (NEVER streams 32B/70B/72B!)."""
    needed = {int(L) for L in layer_indices}
    if not dry:
        candidates = [
            ref_probes_dir / f"{tag}_english_probe.json",
            Path("studies/borrowed_geometry/results/exp5_full/probes") / f"{tag}_english_probe.json",
            Path("studies/borrowed_geometry/results/exp6_full/probes") / f"{tag}_english_probe.json",
        ]
        for cand in candidates:
            if cand.is_file():
                data = json.loads(cand.read_text(encoding="utf-8"))
                avail = {int(L) for L in data.get("layer_indices", [])}
                if needed.issubset(avail):
                    print(f"[Exp7 Probe:{tag}] loaded saved probe {cand}", flush=True)
                    return data
        if any(k in tag for k in ("32b", "70b", "72b")):
            raise FileNotFoundError(
                f"Saved English probe for large model {tag!r} not found in {ref_probes_dir}. "
                "Refusing to run probe_english_heads_streamed on >=32B (would download layers 0..max)."
            )

    if tokenizer is None:
        if dry:
            from studies.borrowed_geometry.run_exp2 import _MockTokenizer

            tokenizer = _MockTokenizer(vocab_size=128, bos_token_id=1, eos_token_id=2)
        else:
            tokenizer = AutoTokenizer.from_pretrained(str(src))
    return probe_english_heads_streamed(
        model_id_or_dir=src,
        tokenizer=tokenizer,
        layer_indices=list(layer_indices),
        device=device,
        compute_dtype=compute_dtype,
        repeat_len=6 if dry else 25,
        n_passages=4 if dry else 64,
    )


def _load_linear_ckpt(
    backbone: FrozenHFSlice,
    input_dim: int,
    output_dim: int,
    ckpt_path: Path,
    calib_rms: float = 1.0,
    pre_readout_rmsnorm: bool = False,
) -> LinearTransferModel | None:
    if not ckpt_path.is_file():
        return None
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("trainable_state_dict", {})
    w_in = sd.get("input_enc.weight")
    w_out = sd.get("decoder.weight")
    if w_in is None or w_out is None:
        return None
    if int(w_in.shape[0]) != int(backbone.hidden_dim) or int(w_in.shape[1]) != int(input_dim):
        return None
    if int(w_out.shape[0]) != int(output_dim) or int(w_out.shape[1]) != int(backbone.hidden_dim):
        return None
    matcher: nn.Module | None = ScalarRMSMatcher(init_rms=calib_rms) if "stats_matcher.log_gamma" in sd else None
    model = LinearTransferModel(
        backbone=backbone,
        input_dim=input_dim,
        output_dim=output_dim,
        stats_matcher=matcher,
        init_seed=42,
        loss_kind="mse",
        pre_readout_rmsnorm=pre_readout_rmsnorm,
    )
    model.load_trainable_state_dict(sd)
    return model


# ---------------------------------------------------------------------------
# Phase 7a: Referee Controls (ProtGPT2 Confound Fix + Mamba <-> Qwen Stitch)
# ---------------------------------------------------------------------------

def _tokenize_calibration_texts(tokenizer: Any, texts: Sequence[str], max_len: int = 128) -> list[Tensor]:
    ids_list: list[Tensor] = []
    for txt in texts:
        enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_len)
        ids = enc["input_ids"]
        if ids.ndim == 2 and ids.shape[1] >= 2:
            ids_list.append(ids)
    if not ids_list:
        raise RuntimeError("Calibration tokenization produced 0 valid sequences")
    return ids_list


def _run_protgpt2_control(
    out_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    no_evict: bool,
    tmp_dir: Path | None,
) -> dict[str, Any]:
    out_path = out_dir / "referee" / "protgpt2_control.json"
    if resume and _is_valid_json(out_path):
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        models_map = existing.get("models", {})
        if all(k in models_map and "error" not in models_map[k] for k in ("gpt2_large", "protgpt2")):
            print(f"[Exp7 7a] skipping existing {out_path}", flush=True)
            return existing

    t0 = time.time()
    specs = [
        {
            "tag": "gpt2_large",
            "repo_id": "openai-community/gpt2-large",
            "arch": "gpt2",
            "slice_bounds": (1, 4) if dry else (14, 19),
            "pre_readout_rmsnorm": True,
            "corpus": "english",
            "trust_remote_code": False,
        },
        {
            "tag": "protgpt2",
            "repo_id": "nferruz/ProtGPT2",
            "arch": "gpt2",
            "slice_bounds": (1, 4) if dry else (14, 19),
            "pre_readout_rmsnorm": True,
            "corpus": "protein",
            "trust_remote_code": False,
        },
        {
            "tag": "progen2_large",
            "repo_id": "hugohrban/progen2-large",
            "arch": "qwen2",  # synthetic stand-in only when --dryrun-synthetic
            "slice_bounds": (1, 4) if dry else (12, 17),
            "pre_readout_rmsnorm": False,
            "corpus": "protein",
            "trust_remote_code": True,
        },
    ]

    results_by_model: dict[str, Any] = {}
    for idx, sp in enumerate(specs):
        tag = sp["tag"]
        repo_id = sp["repo_id"]
        lo, hi = sp["slice_bounds"]
        print(f"[Exp7 7a ProtGPT2Control] running {tag} ({repo_id}, L{lo}-{hi})", flush=True)
        hf_model = None
        try:
            if dry:
                assert tmp_dir is not None
                src_dir, tok = _build_synthetic_arch_dir(
                    tag=f"ref7a_{tag}", arch=sp["arch"], seed=7100 + idx, base_tmp=tmp_dir, n_layers=6
                )
                hf_model = AutoModel.from_pretrained(str(src_dir), dtype=compute_dtype).to(device).eval()
                calib_ids = [torch.randint(2, 120, (1, 16)) for _ in range(4)]
            else:
                tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=sp["trust_remote_code"])
                loader_cls = AutoModelForCausalLM if sp["trust_remote_code"] else AutoModel
                hf_model = loader_cls.from_pretrained(
                    repo_id,
                    dtype=compute_dtype,
                    trust_remote_code=sp["trust_remote_code"],
                ).to(device).eval()
                texts = CALIBRATION_TEXTS if sp["corpus"] == "english" else PROTEIN_CALIBRATION_SEQS
                calib_ids = _tokenize_calibration_texts(tok, texts, max_len=128)

            mean_ref, std_ref = calibrate_layer_stats(
                hf_model=hf_model,
                input_ids_list=calib_ids,
                layer_idx=lo,
                device=device,
                skip_bos=True,
            )

            bb_pre = FrozenHFSlice.from_hf_model(
                hf_model, start=lo, end=hi, compute_dtype=compute_dtype, mode="pretrained"
            ).to(device)
            bb_rs = FrozenHFSlice.from_hf_model(
                hf_model, start=lo, end=hi, compute_dtype=compute_dtype, mode="row_shuffle", shuffle_seed=42
            ).to(device)

            del hf_model
            hf_model = None
            _cleanup_cuda()

            model_tasks: dict[str, Any] = {}
            for tk in ("c1a", "l4b", "c2"):
                task = _make_referee_task(tk)
                min_l, max_l = (8, 24) if tk in ("c2", "l4b") else (4, 16)
                for mode_name, bb in (("pretrained", bb_pre), ("row_shuffle", bb_rs)):
                    matcher = InputStatsMatcher(mean_ref, std_ref, learnable_affine=True)
                    model = LinearTransferModel(
                        backbone=bb,
                        input_dim=task.input_dim,
                        output_dim=task.output_dim,
                        stats_matcher=matcher,
                        init_seed=42,
                        loss_kind="mse",
                        pre_readout_rmsnorm=bool(sp["pre_readout_rmsnorm"]),
                    ).to(device)
                    cfg = _make_train_cfg(
                        steps=3000,
                        dry=dry,
                        batch_size=64,
                        lr=1e-3,
                        seed=42,
                        train_min_len=min_l,
                        train_max_len=max_l,
                        eval_lengths=(16, 32, 64),
                    )
                    res = train_transfer(model, task, cfg, device=device, verbose=not dry)
                    model_tasks[f"{tk}_{mode_name}"] = res["final_eval"]
                    del model
                _cleanup_cuda()

            del bb_pre, bb_rs
            _cleanup_cuda()
            results_by_model[tag] = {
                "repo_id": repo_id,
                "slice_indices": list(range(lo, hi + 1)),
                "pre_readout_rmsnorm": bool(sp["pre_readout_rmsnorm"]),
                "calibration_corpus": sp["corpus"],
                "calib_std_median": float(std_ref.median().item()),
                "tasks": model_tasks,
            }
        except Exception as exc:
            if not sp["trust_remote_code"]:
                raise
            err_msg = f"{type(exc).__name__}: {exc}"
            print(f"[Exp7 7a ProtGPT2Control ERROR:{tag}] {err_msg}", flush=True)
            results_by_model[tag] = {
                "repo_id": repo_id,
                "slice_indices": list(range(lo, hi + 1)),
                "pre_readout_rmsnorm": bool(sp["pre_readout_rmsnorm"]),
                "calibration_corpus": sp["corpus"],
                "error": err_msg,
                "traceback": traceback.format_exc(),
            }
        finally:
            if hf_model is not None:
                del hf_model
            _cleanup_cuda()
            if not dry and not no_evict:
                evict_hf_model_cache(repo_id)

    payload = {
        "phase": "7a_referee",
        "experiment": "protgpt2_control",
        "models": results_by_model,
        "wall_s": round(time.time() - t0, 2),
    }
    _atomic_write_json(out_path, payload)
    return payload


def _run_mamba_qwen_stitch(
    out_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    no_evict: bool,
    tmp_dir: Path | None,
) -> dict[str, Any]:
    out_path = out_dir / "referee" / "mamba_qwen_stitch.json"
    if resume and _is_valid_json(out_path):
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        models_map = existing.get("models", {})
        if all(k in models_map and "error" not in models_map[k] for k in ("gpt2_large", "protgpt2")):
            print(f"[Exp7 7a] skipping existing {out_path}", flush=True)
            return existing

    t0 = time.time()
    qwen_repo = "Qwen/Qwen2.5-7B"
    mamba_repo = "tiiuae/falcon-mamba-7b"
    q_bounds = (0, 5) if dry else (10, 15)
    m_bounds = (0, 5) if dry else (22, 33)
    qwen_split = 4
    mamba_splits = (2, 4) if dry else (2, 4, 6, 8, 10)

    if dry:
        assert tmp_dir is not None
        q_src, _ = _build_synthetic_arch_dir("ref7a_qwen", "qwen2", 7201, tmp_dir, n_layers=6)
        m_src, _ = _build_synthetic_arch_dir("ref7a_mamba", "falcon_mamba", 7202, tmp_dir, n_layers=6)
    else:
        q_src, m_src = qwen_repo, mamba_repo

    bb_q_pre = FrozenHFSlice.from_pretrained_selective(
        q_src, start=q_bounds[0], end=q_bounds[1], compute_dtype=compute_dtype, mode="pretrained", device=device
    )
    bb_q_rs = FrozenHFSlice.from_pretrained_selective(
        q_src, start=q_bounds[0], end=q_bounds[1], compute_dtype=compute_dtype,
        mode="row_shuffle", shuffle_seed=42, device=device,
    )
    bb_m_pre = FrozenHFSlice.from_pretrained_selective(
        m_src, start=m_bounds[0], end=m_bounds[1], compute_dtype=compute_dtype,
        mode="pretrained", grad_checkpointing=not dry, device=device,
    )
    bb_m_rs = FrozenHFSlice.from_pretrained_selective(
        m_src, start=m_bounds[0], end=m_bounds[1], compute_dtype=compute_dtype,
        mode="row_shuffle", shuffle_seed=42, grad_checkpointing=not dry, device=device,
    )
    bb_m_rand = FrozenHFSlice.from_pretrained_selective(
        m_src, start=m_bounds[0], end=m_bounds[1], compute_dtype=compute_dtype,
        mode="random_init", shuffle_seed=42, grad_checkpointing=not dry, device=device,
    )

    tasks_out: dict[str, Any] = {}
    try:
        for tk in ("c1a", "c2", "l4b"):
            print(f"[Exp7 7a Mamba<->Qwen] task={tk}", flush=True)
            task = _make_referee_task(tk)
            min_l, max_l = (8, 24) if tk in ("c2", "l4b") else (4, 16)

            def _fit_adapter(bb: FrozenHFSlice, rms: float, bs: int) -> tuple[LinearTransferModel, dict[str, Any]]:
                m = LinearTransferModel(
                    backbone=bb,
                    input_dim=task.input_dim,
                    output_dim=task.output_dim,
                    stats_matcher=ScalarRMSMatcher(init_rms=rms),
                    init_seed=42,
                    loss_kind="mse",
                ).to(device)
                cfg = _make_train_cfg(
                    steps=3000, dry=dry, batch_size=bs, lr=1e-3, seed=42,
                    train_min_len=min_l, train_max_len=max_l, eval_lengths=(16, 32, 64),
                )
                res = train_transfer(m, task, cfg, device=device, verbose=not dry)
                return m.eval(), res["final_eval"]

            q_pre, q_pre_eval = _fit_adapter(bb_q_pre, 1.212, 64)
            q_rs, q_rs_eval = _fit_adapter(bb_q_rs, 1.212, 64)
            m_pre, m_pre_eval = _fit_adapter(bb_m_pre, 1.0, 32)
            m_rs, m_rs_eval = _fit_adapter(bb_m_rs, 1.0, 32)
            m_rand, m_rand_eval = _fit_adapter(bb_m_rand, 1.0, 32)

            cal_l, te_l = (8, 16) if dry else (16, 64)
            n_cka = 8 if dry else 128
            n_c = 8 if dry else 256
            n_t = 8 if dry else 256
            s_bs = 4 if dry else 32

            sweep = run_mamba_qwen_split_sweep(
                mamba_model=m_pre,
                qwen_model=q_pre,
                task=task,
                qwen_split=qwen_split,
                mamba_splits=mamba_splits,
                cal_length=cal_l,
                test_length=te_l,
                device=device,
                n_cka_episodes=n_cka,
                n_cal=n_c,
                n_test=n_t,
                batch_size=s_bs,
            )
            best_ms = int(sweep["best_cut"]["mamba_split"])
            rs_stitch = evaluate_zero_shot_stitch(
                model_a=m_rs,
                model_b=q_rs,
                split_a=best_ms,
                split_b=qwen_split,
                task=task,
                cal_length=cal_l,
                test_length=te_l,
                device=device,
                n_cal=n_c,
                n_test=n_t,
                batch_size=s_bs,
            )

            tasks_out[tk] = {
                "adapters": {
                    "qwen_pretrained": q_pre_eval,
                    "qwen_row_shuffle": q_rs_eval,
                    "mamba_pretrained": m_pre_eval,
                    "mamba_row_shuffle": m_rs_eval,
                    "mamba_random_init": m_rand_eval,
                },
                "split_sweep": sweep,
                "row_shuffle_stitch_at_best_cut": rs_stitch,
            }
            del q_pre, q_rs, m_pre, m_rs, m_rand
            _cleanup_cuda()
    finally:
        del bb_q_pre, bb_q_rs, bb_m_pre, bb_m_rs, bb_m_rand
        _cleanup_cuda()
        if not dry and not no_evict:
            evict_hf_model_cache(mamba_repo)

    payload = {
        "phase": "7a_referee",
        "experiment": "mamba_qwen_stitch",
        "qwen_repo": qwen_repo,
        "mamba_repo": mamba_repo,
        "qwen_slice": list(range(q_bounds[0], q_bounds[1] + 1)),
        "mamba_slice": list(range(m_bounds[0], m_bounds[1] + 1)),
        "qwen_split": qwen_split,
        "tasks": tasks_out,
        "wall_s": round(time.time() - t0, 2),
    }
    _atomic_write_json(out_path, payload)
    return payload


def run_phase_7a(
    out_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    no_evict: bool,
    tmp_dir: Path | None,
) -> dict[str, Any]:
    r1 = _run_protgpt2_control(out_dir, device, compute_dtype, dry, resume, no_evict, tmp_dir)
    r2 = _run_mamba_qwen_stitch(out_dir, device, compute_dtype, dry, resume, no_evict, tmp_dir)
    return {"protgpt2_control": r1, "mamba_qwen_stitch": r2}


# ---------------------------------------------------------------------------
# Phase 7b: Physics Baselines + Zero-Backprop Universal Bus + Scale Ladder
# ---------------------------------------------------------------------------

def _run_physics_baselines(
    out_dir: Path,
    device: torch.device,
    dry: bool,
    resume: bool,
) -> dict[str, Any]:
    out_path = out_dir / "baselines" / "physics_baselines.json"
    if resume and _is_valid_json(out_path):
        print(f"[Exp7 7b] skipping existing {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    t0 = time.time()
    base_len = 16 if dry else 64
    base_eps = 16 if dry else 256
    analytical: dict[str, Any] = {}
    mt_rope_scratch: dict[str, Any] = {}

    for tkey in ("p1_id", "p2", "p3"):
        print(f"[Exp7 7b Baselines] task={tkey}", flush=True)
        task = _make_physics_task(tkey, dry=dry)
        analytical[tkey] = evaluate_physics_baselines(task, length=base_len, n_episodes=base_eps, seed=7300)

        # 3.2M MT-RoPE-RandPos scratch baseline (hidden=256, 4L, 8H, inter=688 => 3.16M params)
        bb = RoPETransformer(
            hidden_dim=32 if dry else 256,
            num_layers=2 if dry else 4,
            n_heads=4 if dry else 8,
            intermediate_dim=64 if dry else 688,
            rope_base=500_000.0,
            init_seed=42,
            freeze=False,
        )
        model = LinearTransferModel(
            backbone=bb,
            input_dim=task.input_dim,
            output_dim=task.output_dim,
            init_seed=42,
            loss_kind="mse",
        ).to(device)
        cfg = _make_train_cfg(
            steps=10_000,
            dry=dry,
            batch_size=64,
            lr=3e-4,
            seed=42,
            train_min_len=4,
            train_max_len=16,
            eval_lengths=(16, 32, 64),
            rand_pos_max=256,
        )
        train_task = _make_physics_task(tkey, dry=dry, for_train=True)
        res = train_transfer(model, train_task, cfg, device=device, verbose=not dry, eval_task=task)
        mt_rope_scratch[tkey] = {
            "trainable_params": model.trainable_param_count(),
            "final_eval": res["final_eval"],
        }
        del model, bb
        _cleanup_cuda()

    payload = {
        "phase": "7b_physics_scale",
        "length": base_len,
        "n_episodes": base_eps,
        "analytical": analytical,
        "mt_rope_randpos_3p2m": mt_rope_scratch,
        "wall_s": round(time.time() - t0, 2),
    }
    _atomic_write_json(out_path, payload)
    return payload


def _run_scale_model(
    spec: dict[str, Any],
    out_dir: Path,
    ckpt_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    no_evict: bool,
    tmp_dir: Path | None,
    seed_offset: int,
) -> dict[str, Any]:
    tag = spec["tag"]
    out_path = out_dir / "physics" / f"scale_{tag}.json"
    if resume and _is_valid_json(out_path):
        print(f"[Exp7 7b Scale:{tag}] skipping existing {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    t0 = time.time()
    src, eff_repo, bounds, is_large = _resolve_scale_source(spec, dry=dry, tmp_dir=tmp_dir, seed=7400 + seed_offset)
    lo, hi = bounds
    calib_rms = float(spec["calib_rms"])
    grad_ckpt = bool(spec["grad_ckpt"] and not dry)
    bs = int(spec["batch_size"])
    print(f"[Exp7 7b Scale:{tag}] loading {eff_repo} L{lo}-{hi} (grad_ckpt={grad_ckpt})", flush=True)

    n_fit = 8 if dry else 512
    n_eval = 8 if dry else 256
    fit_len = 8 if dry else 16
    eval_lens = (8, 16) if dry else (16, 32, 64)
    zbr_bs = 4 if dry else min(bs, 32)
    run_c1a_ablation = tag in ("qwen_7b", "qwen_72b")

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    physics_tasks = {tk: _make_physics_task(tk, dry=dry) for tk in ("p1_id", "p2", "p3")}

    # 1. Pretrained slice: Universal Bus (joint) + Zero-Backprop Ridge + Task-Specific Linear + optional C1a-only bus
    bb_pre = FrozenHFSlice.from_pretrained_selective(
        src, start=lo, end=hi, compute_dtype=compute_dtype,
        mode="pretrained", grad_checkpointing=grad_ckpt, device=device,
    )
    zbr_joint_out: dict[str, Any] = {}
    zbr_c1a_out: dict[str, Any] = {}
    task_spec_out: dict[str, Any] = {}
    bus_joint_eval: dict[str, Any] = {}
    bus_c1a_eval: dict[str, Any] = {}
    try:
        # 1a. Shared CanonicalUniversalBusTask(mode="joint")
        bus_task_joint = CanonicalUniversalBusTask(mode="joint")
        bus_ckpt = ckpt_dir / f"bus_{tag}_joint.pt"
        bus_model = LinearTransferModel(
            backbone=bb_pre,
            input_dim=BUS_TOTAL_DIM,
            output_dim=bus_task_joint.output_dim,
            stats_matcher=ScalarRMSMatcher(init_rms=calib_rms),
            init_seed=42,
            loss_kind="mse",
        ).to(device)
        bus_cfg = _make_train_cfg(
            steps=3500, dry=dry, batch_size=bs, lr=1e-3, seed=42,
            train_min_len=4, train_max_len=16, eval_lengths=(16, 32),
            save_ckpt_path=bus_ckpt,
        )
        bus_res = train_transfer(
            bus_model,
            bus_task_joint,
            bus_cfg,
            device=device,
            verbose=not dry,
            eval_task=CanonicalUniversalBusTask(mode="c1a_only"),
        )
        bus_joint_eval = bus_res["final_eval"]
        bus_model.eval()
        for p in bus_model.parameters():
            p.requires_grad_(False)

        # 1b. Zero-Backprop Closed-Form SVD Ridge W_out on P1-ID, P2, P3
        for tk, ptask in physics_tasks.items():
            pspec = PHYSICS_TASK_SPECS[tk]
            zres = evaluate_zero_backprop_ridge(
                bus_model=bus_model,
                task=ptask,
                d_x=pspec["d_x"],
                d_y=pspec["d_y"],
                n_fit=n_fit,
                fit_length=fit_len,
                eval_lengths=eval_lens,
                n_eval=n_eval,
                seed=7500,
                batch_size=zbr_bs,
                device=device,
            )
            if tag in ("qwen_7b", "qwen_72b") and tk in ("p1_id", "p2"):
                torch.save(
                    {"W_out": zres["W_out"], "b_out": zres["b_out"], "best_alpha": zres["best_alpha"]},
                    ckpt_dir / f"zbr_{tag}_{tk}.pt",
                )
            zbr_joint_out[tk] = _strip_tensors_for_json(zres)
        del bus_model
        _cleanup_cuda()

        # 1c. Optional C1a-only bus ablation on qwen_7b and qwen_72b
        if run_c1a_ablation:
            bus_task_c1a = CanonicalUniversalBusTask(mode="c1a_only")
            bus_c1a = LinearTransferModel(
                backbone=bb_pre,
                input_dim=BUS_TOTAL_DIM,
                output_dim=bus_task_c1a.output_dim,
                stats_matcher=ScalarRMSMatcher(init_rms=calib_rms),
                init_seed=42,
                loss_kind="mse",
            ).to(device)
            bus_c1a_cfg = _make_train_cfg(
                steps=3500, dry=dry, batch_size=bs, lr=1e-3, seed=42,
                train_min_len=4, train_max_len=16, eval_lengths=(16, 32),
            )
            bus_c1a_res = train_transfer(bus_c1a, bus_task_c1a, bus_c1a_cfg, device=device, verbose=not dry)
            bus_c1a_eval = bus_c1a_res["final_eval"]
            bus_c1a.eval()
            for p in bus_c1a.parameters():
                p.requires_grad_(False)
            for tk, ptask in physics_tasks.items():
                pspec = PHYSICS_TASK_SPECS[tk]
                zres = evaluate_zero_backprop_ridge(
                    bus_model=bus_c1a,
                    task=ptask,
                    d_x=pspec["d_x"],
                    d_y=pspec["d_y"],
                    n_fit=n_fit,
                    fit_length=fit_len,
                    eval_lengths=eval_lens,
                    n_eval=n_eval,
                    seed=7500,
                    batch_size=zbr_bs,
                    device=device,
                )
                zbr_c1a_out[tk] = _strip_tensors_for_json(zres)
            del bus_c1a
            _cleanup_cuda()

        # 1d. Task-Specific Linear (W_in + W_out) upper bound on P1-ID, P2, P3
        for tk, ptask in physics_tasks.items():
            t_ckpt = ckpt_dir / f"task_{tag}_{tk}.pt"
            t_model = LinearTransferModel(
                backbone=bb_pre,
                input_dim=ptask.input_dim,
                output_dim=ptask.output_dim,
                stats_matcher=ScalarRMSMatcher(init_rms=calib_rms),
                init_seed=42,
                loss_kind="mse",
            ).to(device)
            t_cfg = _make_train_cfg(
                steps=3000, dry=dry, batch_size=bs, lr=1e-3, seed=42,
                train_min_len=4, train_max_len=16, eval_lengths=(16, 32, 64),
                save_ckpt_path=t_ckpt,
            )
            t_train = _make_physics_task(tk, dry=dry, for_train=True)
            t_res = train_transfer(t_model, t_train, t_cfg, device=device, verbose=not dry, eval_task=ptask)
            task_spec_out[tk] = t_res["final_eval"]
            del t_model
            _cleanup_cuda()
    finally:
        del bb_pre
        _cleanup_cuda()

    # 2. Matched RowShuffle Universal Bus + Ridge W_out (+ RS task ckpt for Phase 7c Plate X / stitch)
    bb_rs = FrozenHFSlice.from_pretrained_selective(
        src, start=lo, end=hi, compute_dtype=compute_dtype,
        mode="row_shuffle", shuffle_seed=42, grad_checkpointing=grad_ckpt, device=device,
    )
    zbr_rs_out: dict[str, Any] = {}
    rs_task_out: dict[str, Any] = {}
    try:
        bus_task_rs = CanonicalUniversalBusTask(mode="joint")
        bus_rs = LinearTransferModel(
            backbone=bb_rs,
            input_dim=BUS_TOTAL_DIM,
            output_dim=bus_task_rs.output_dim,
            stats_matcher=ScalarRMSMatcher(init_rms=calib_rms),
            init_seed=42,
            loss_kind="mse",
        ).to(device)
        bus_rs_cfg = _make_train_cfg(
            steps=3500, dry=dry, batch_size=bs, lr=1e-3, seed=42,
            train_min_len=4, train_max_len=16, eval_lengths=(16, 32),
        )
        train_transfer(
            bus_rs,
            bus_task_rs,
            bus_rs_cfg,
            device=device,
            verbose=not dry,
            eval_task=CanonicalUniversalBusTask(mode="c1a_only"),
        )
        bus_rs.eval()
        for p in bus_rs.parameters():
            p.requires_grad_(False)
        for tk, ptask in physics_tasks.items():
            pspec = PHYSICS_TASK_SPECS[tk]
            zres = evaluate_zero_backprop_ridge(
                bus_model=bus_rs,
                task=ptask,
                d_x=pspec["d_x"],
                d_y=pspec["d_y"],
                n_fit=n_fit,
                fit_length=fit_len,
                eval_lengths=eval_lens,
                n_eval=n_eval,
                seed=7500,
                batch_size=zbr_bs,
                device=device,
            )
            zbr_rs_out[tk] = _strip_tensors_for_json(zres)
        del bus_rs
        _cleanup_cuda()

        # Save RS task checkpoints on qwen_72b / llama_70b / qwen_7b for Phase 7c RS stitch & Plate X demo
        if tag in ("qwen_7b", "qwen_72b", "llama_70b"):
            for tk in ("p1_id", "p2"):
                ptask = physics_tasks[tk]
                rs_ckpt = ckpt_dir / f"task_{tag}_{tk}_rs.pt"
                rs_m = LinearTransferModel(
                    backbone=bb_rs,
                    input_dim=ptask.input_dim,
                    output_dim=ptask.output_dim,
                    stats_matcher=ScalarRMSMatcher(init_rms=calib_rms),
                    init_seed=42,
                    loss_kind="mse",
                ).to(device)
                rs_cfg = _make_train_cfg(
                    steps=3000, dry=dry, batch_size=bs, lr=1e-3, seed=42,
                    train_min_len=4, train_max_len=16, eval_lengths=(16, 32, 64),
                    save_ckpt_path=rs_ckpt,
                )
                rs_train = _make_physics_task(tk, dry=dry, for_train=True)
                rs_res = train_transfer(rs_m, rs_train, rs_cfg, device=device, verbose=not dry, eval_task=ptask)
                rs_task_out[tk] = rs_res["final_eval"]
                del rs_m
                _cleanup_cuda()
    finally:
        del bb_rs
        _cleanup_cuda()
        _maybe_evict(eff_repo, tag, is_large=is_large, dry=dry, no_evict=no_evict)

    payload: dict[str, Any] = {
        "phase": "7b_physics_scale",
        "tag": tag,
        "repo_id": eff_repo,
        "slice_indices": list(range(lo, hi + 1)),
        "calib_rms": calib_rms,
        "universal_bus_joint_train_eval": bus_joint_eval,
        "zero_backprop_ridge_joint": zbr_joint_out,
        "zero_backprop_ridge_row_shuffle": zbr_rs_out,
        "task_specific_linear": task_spec_out,
        "wall_s": round(time.time() - t0, 2),
    }
    if run_c1a_ablation:
        payload["universal_bus_c1a_only_train_eval"] = bus_c1a_eval
        payload["zero_backprop_ridge_c1a_only"] = zbr_c1a_out
    if rs_task_out:
        payload["task_specific_row_shuffle"] = rs_task_out

    _atomic_write_json(out_path, payload)
    return payload


def run_phase_7b(
    out_dir: Path,
    ckpt_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    no_evict: bool,
    tmp_dir: Path | None,
) -> dict[str, Any]:
    baselines = _run_physics_baselines(out_dir, device, dry, resume)
    scale_results: dict[str, Any] = {}
    specs = SCALE_LADDER_SPECS[:2] if dry else SCALE_LADDER_SPECS
    for idx, sp in enumerate(specs):
        scale_results[sp["tag"]] = _run_scale_model(
            sp, out_dir, ckpt_dir, device, compute_dtype, dry, resume, no_evict, tmp_dir, seed_offset=idx
        )
    return {"baselines": baselines, "scale": scale_results}


# ---------------------------------------------------------------------------
# Phase 7c: Circuit Autopsy + Cross-Family Physics Stitch + Plate X Demos
# ---------------------------------------------------------------------------

def _round3_flat(arr: np.ndarray) -> list[float]:
    return [round(float(v), 3) for v in np.asarray(arr, dtype=np.float64).reshape(-1)]


def serialize_plate_x_arm_trajectories(
    circuits: dict[str, dict[str, Any]],
    q_true: np.ndarray,
    ee_true: np.ndarray | None = None,
    *,
    t_shift: int = 48,
    l1: float = 0.8,
    l2: float = 0.8,
    max_bytes: int = 24_000,
) -> dict[str, Any]:
    """Build compact (<24 KB; <32 KB combined with Lorenz) Plate X JSON payload for 2-link arm."""
    _ = ee_true  # End-effector (x, y) is reconstructed analytically from (q, l1, l2) in JS.
    required = ("intact", "keep_eng", "ko_2", "stitch", "zero_bp", "row_shuffle", "online_rls")
    missing = [k for k in required if k not in circuits]
    if missing:
        raise ValueError(f"Missing required Plate X arm circuits: {missing}")

    q_true_arr = np.asarray(q_true, dtype=np.float64)
    T = int(q_true_arr.shape[0])

    out_circuits: dict[str, Any] = {}
    for name in required:
        c = circuits[name]
        out_circuits[name] = {
            "q": _round3_flat(c["q_actual"]),
            "err": _round3_flat(c["ee_err"]),
            "rmse_pre": round(float(c["rmse_pre"]), 4),
            "rmse_post": round(float(c["rmse_post"]), 4),
            "torque_mse_post": round(float(c["torque_mse_post"]), 4),
        }

    payload = {
        "schema_version": "exp7_demo_v1",
        "task": "planar_arm_2link",
        "T": T,
        "t_shift": int(t_shift),
        "l1": float(l1),
        "l2": float(l2),
        "q_true": _round3_flat(q_true_arr),
        "circuits": out_circuits,
    }
    raw_bytes = len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    if raw_bytes >= max_bytes:
        raise ValueError(f"Plate X arm trajectory JSON too large: {raw_bytes} bytes >= {max_bytes}")
    return payload


def serialize_plate_x_lorenz_trajectories(
    circuits: dict[str, dict[str, Any]],
    xz_true: np.ndarray,
    *,
    dt_frame: float = 0.05,
    max_bytes: int = 40_000,
) -> dict[str, Any]:
    """Build compact (<40 KB) Plate X JSON payload for Lorenz-63 trajectories."""
    required = ("intact", "keep_eng", "ko_2", "stitch", "zero_bp", "row_shuffle", "online_rls")
    missing = [k for k in required if k not in circuits]
    if missing:
        raise ValueError(f"Missing required Plate X lorenz circuits: {missing}")

    xz_true_arr = np.asarray(xz_true, dtype=np.float64)
    T = int(xz_true_arr.shape[0])

    out_circuits: dict[str, Any] = {}
    for name in required:
        c = circuits[name]
        out_circuits[name] = {
            "xz": _round3_flat(c["xz_pred"]),
            "err": _round3_flat(c["err"]),
            "vpt_lyapunov": round(float(c["vpt_lyapunov"]), 4),
            "diverged": bool(c["diverged"]),
        }

    payload = {
        "schema_version": "exp7_demo_v1",
        "task": "lorenz63",
        "T": T,
        "dt_frame": float(dt_frame),
        "xz_true": _round3_flat(xz_true_arr),
        "circuits": out_circuits,
    }
    raw_bytes = len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    if raw_bytes >= max_bytes:
        raise ValueError(f"Plate X lorenz trajectory JSON too large: {raw_bytes} bytes >= {max_bytes}")
    return payload


def _write_compact_json(path: Path, payload: dict[str, Any]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, separators=(",", ":"))
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return len(text.encode("utf-8"))


@torch.no_grad()
def _decoupled_physics_stitch(
    src_a: str | Path,
    bounds_a: tuple[int, int],
    ckpt_a: Path,
    calib_rms_a: float,
    split_a: int,
    src_b: str | Path,
    bounds_b: tuple[int, int],
    ckpt_b: Path,
    calib_rms_b: float,
    split_b: int,
    task: Any,
    cal_length: int,
    test_length: int,
    device: torch.device,
    compute_dtype: torch.dtype,
    mode_a: str = "pretrained",
    mode_b: str = "pretrained",
    n_cal: int = 256,
    n_test: int = 256,
    batch_size: int = 16,
    return_maps: bool = False,
) -> dict[str, Any]:
    """OOM-safe decoupled 2-step bidirectional zero-shot stitch holding at most ONE slice on GPU."""
    task_id = type(task).__name__
    n_cal_b = max(1, math.ceil(n_cal / batch_size))
    n_test_b = max(1, math.ceil(n_test / batch_size))
    cal_batches = [
        task.sample(min(batch_size, n_cal - bi * batch_size), cal_length, derive_seed(f"exp7_st::{task_id}::cal::{bi}"))
        for bi in range(n_cal_b)
    ]
    test_batches = [
        task.sample(min(batch_size, n_test - bi * batch_size), test_length, derive_seed(f"exp7_st::{task_id}::te::{bi}"))
        for bi in range(n_test_b)
    ]

    def _collect_side(src: str | Path, bounds: tuple[int, int], ckpt: Path, rms: float, split: int, mode: str):
        bb = FrozenHFSlice.from_pretrained_selective(
            src, start=bounds[0], end=bounds[1], compute_dtype=compute_dtype,
            mode=mode, shuffle_seed=42, device=device,
        )
        model = _load_linear_ckpt(bb, task.input_dim, task.output_dim, ckpt, calib_rms=rms)
        if model is None:
            raise FileNotFoundError(f"Missing/incompatible checkpoint for stitch: {ckpt}")
        model = model.to(device).eval()
        steps = {0, int(split), len(bb.layers)}
        n_layers = len(bb.layers)
        cal_caps, te_caps = [], []
        intact_err_sum, intact_n = 0.0, 0
        try:
            for b in cal_batches:
                bd = TaskBatch(b.inputs.to(device), b.targets.to(device), b.mask.to(device), b.length)
                c = _run_model_capture_layer_steps(model, bd, steps)
                cal_caps.append({k: v.cpu() for k, v in c.items()})
            for b in test_batches:
                bd = TaskBatch(b.inputs.to(device), b.targets.to(device), b.mask.to(device), b.length)
                c = _run_model_capture_layer_steps(model, bd, steps)
                te_caps.append({k: v.cpu() for k, v in c.items()})
                T_data = int(bd.inputs.shape[1])
                h_exit = _model_readout_from_captured(model, c, n_layers, T_data)
                preds = _decode_from_backbone_exit(model, h_exit)
                es, en = _batch_task_error(preds, b, "mse", task)
                intact_err_sum += es
                intact_n += en
        finally:
            del model, bb
            _cleanup_cuda()
        return cal_caps, te_caps, float(intact_err_sum / max(intact_n, 1))

    cal_a, te_a, intact_a = _collect_side(src_a, bounds_a, ckpt_a, calib_rms_a, split_a, mode_a)
    cal_b, te_b, intact_b = _collect_side(src_b, bounds_b, ckpt_b, calib_rms_b, split_b, mode_b)

    def _fit_and_eval_dir(
        cal_src, cal_dst, te_src, te_dst, sp_src: int, sp_dst: int,
        dst_src_path: str | Path, dst_bounds: tuple[int, int], dst_ckpt: Path, dst_rms: float, dst_mode: str,
        intact_src_val: float, intact_dst_val: float,
    ) -> dict[str, Any]:
        h_src_cal = torch.cat([c[sp_src] for c in cal_src], dim=0)
        h_dst_cal = torch.cat([c[sp_dst] for c in cal_dst], dim=0)
        fit_st = fit_closed_form_ridge_stitch(h_src_cal, h_dst_cal)
        A_st, b_st = fit_st["S"].T.contiguous().to(device), fit_st["b"].to(device)

        h_src_in = torch.cat([c[0] for c in cal_src], dim=0)
        fit_b1 = fit_closed_form_ridge_stitch(h_src_in, h_dst_cal)
        A_b1, b_b1 = fit_b1["S"].T.contiguous().to(device), fit_b1["b"].to(device)

        h_dst_end = torch.cat([c[max(c.keys())] for c in cal_dst], dim=0)
        fit_b2 = fit_closed_form_ridge_stitch(h_src_cal, h_dst_end)
        A_b2, b_b2 = fit_b2["S"].T.contiguous().to(device), fit_b2["b"].to(device)

        bb_dst = FrozenHFSlice.from_pretrained_selective(
            dst_src_path, start=dst_bounds[0], end=dst_bounds[1], compute_dtype=compute_dtype,
            mode=dst_mode, shuffle_seed=42, device=device,
        )
        m_dst = _load_linear_ckpt(bb_dst, task.input_dim, task.output_dim, dst_ckpt, calib_rms=dst_rms)
        assert m_dst is not None
        m_dst = m_dst.to(device).eval()
        _, tail_dst = _split_backbone_halves(m_dst.backbone, sp_dst)

        st_sum, st_n = 0.0, 0
        b1_sum, b1_n = 0.0, 0
        b2_sum, b2_n = 0.0, 0
        sh_sum, sh_n = 0.0, 0
        try:
            for bi, b in enumerate(test_batches):
                T_data = int(b.inputs.shape[1])
                hs_mid = te_src[bi][sp_src].to(device)
                hs_in = te_src[bi][0].to(device)

                z_st = hs_mid @ A_st + b_st
                h_st = _run_second_half_and_readout(tail_dst, m_dst, sp_dst, z_st, T_data)
                es, en = _batch_task_error(_decode_from_backbone_exit(m_dst, h_st), b, "mse", task)
                st_sum += es
                st_n += en

                z_b1 = hs_in @ A_b1 + b_b1
                h_b1 = _run_second_half_and_readout(tail_dst, m_dst, sp_dst, z_b1, T_data)
                es, en = _batch_task_error(_decode_from_backbone_exit(m_dst, h_b1), b, "mse", task)
                b1_sum += es
                b1_n += en

                z_b2 = hs_mid @ A_b2 + b_b2
                es, en = _batch_task_error(
                    _decode_from_backbone_exit(m_dst, z_b2[:, -T_data:, :]), b, "mse", task
                )
                b2_sum += es
                b2_n += en

                z_sh = torch.roll(z_st, shifts=1, dims=0)
                h_sh = _run_second_half_and_readout(tail_dst, m_dst, sp_dst, z_sh, T_data)
                es, en = _batch_task_error(_decode_from_backbone_exit(m_dst, h_sh), b, "mse", task)
                sh_sum += es
                sh_n += en
        finally:
            del m_dst, bb_dst
            _cleanup_cuda()

        st_m = float(st_sum / max(st_n, 1))
        b1_m = float(b1_sum / max(b1_n, 1))
        b2_m = float(b2_sum / max(b2_n, 1))
        sh_m = float(sh_sum / max(sh_n, 1))
        summary = _compute_stitch_summary_metrics(
            stitched_val=st_m,
            intact_dst=intact_dst_val,
            intact_a=intact_a,
            intact_b=intact_b,
            trivial_metric=1.0,
        )
        out = {
            **summary,
            "stitched_metric": st_m,
            "fit_val_r2": float(fit_st["val_hidden_r2"]),
            "controls": {
                "bypass_first_half": {"metric": b1_m, "val_r2": float(fit_b1["val_hidden_r2"])},
                "bypass_second_half": {"metric": b2_m, "val_r2": float(fit_b2["val_hidden_r2"])},
                "episode_shuffled": {"metric": sh_m},
            },
        }
        if return_maps:
            out["_A_map"] = fit_st["S"].T.contiguous().detach().cpu()
            out["_b_map"] = fit_st["b"].detach().cpu()
        return out

    a_to_b = _fit_and_eval_dir(
        cal_a, cal_b, te_a, te_b, split_a, split_b,
        src_b, bounds_b, ckpt_b, calib_rms_b, mode_b, intact_a, intact_b,
    )
    b_to_a = _fit_and_eval_dir(
        cal_b, cal_a, te_b, te_a, split_b, split_a,
        src_a, bounds_a, ckpt_a, calib_rms_a, mode_a, intact_b, intact_a,
    )
    return {
        "intact_a": intact_a,
        "intact_b": intact_b,
        "split_a": int(split_a),
        "split_b": int(split_b),
        "cal_length": int(cal_length),
        "test_length": int(test_length),
        "a_to_b": a_to_b,
        "b_to_a": b_to_a,
    }


def _make_online_rls_arm_predictor(ridge_lambda: float = 0.1, gamma: float = 0.90):
    """Strictly causal forgetting-RLS torque predictor for Plate X online_rls baseline."""
    def _predict(q: np.ndarray, dq: np.ndarray, ddq_des: np.ndarray, history: list[dict[str, np.ndarray]]) -> np.ndarray:
        if len(history) < 2:
            return np.zeros(2, dtype=np.float64)
        p = 9  # [1, 8D arm features]
        gram = np.eye(p, dtype=np.float64) * ridge_lambda
        rhs = np.zeros((p, 2), dtype=np.float64)
        for rec in history[-48:]:
            feat = _arm_features_from_kinematics(
                torch.as_tensor(rec["q"], dtype=torch.float64),
                torch.as_tensor(rec["dq"], dtype=torch.float64),
                torch.as_tensor(rec["ddq_obs"], dtype=torch.float64),
            ).numpy()
            phi = np.concatenate([[1.0], feat])
            gram = gamma * gram + np.outer(phi, phi)
            rhs = gamma * rhs + np.outer(phi, rec["tau_applied"])
        q_feat = _arm_features_from_kinematics(
            torch.as_tensor(q, dtype=torch.float64),
            torch.as_tensor(dq, dtype=torch.float64),
            torch.as_tensor(ddq_des, dtype=torch.float64),
        ).numpy()
        phi_q = np.concatenate([[1.0], q_feat])
        w = np.linalg.solve(gram, rhs)
        return phi_q @ w
    return _predict


def _make_online_rls_lorenz_predictor(ridge_lambda: float = 0.1):
    """Strictly causal linear-RLS derivative predictor for Plate X online_rls baseline."""
    cache: dict[str, Any] = {}

    def _predict(x_norm: np.ndarray, history: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        if "w" not in cache:
            p = 4
            gram = np.eye(p, dtype=np.float64) * ridge_lambda
            rhs = np.zeros((p, 3), dtype=np.float64)
            for xk, yk in history:
                phi = np.concatenate([[1.0], xk])
                gram += np.outer(phi, phi)
                rhs += np.outer(phi, yk)
            cache["w"] = np.linalg.solve(gram, rhs)
        return np.concatenate([[1.0], x_norm]) @ cache["w"]

    return _predict


def _make_model_arm_predictor(
    model: nn.Module,
    device: torch.device,
    *,
    is_bus: bool = False,
    ridge_w: Tensor | None = None,
    ridge_b: Tensor | None = None,
    max_ctx: int = 32,
):
    @torch.no_grad()
    def _predict(q: np.ndarray, dq: np.ndarray, ddq_des: np.ndarray, history: list[dict[str, np.ndarray]]) -> np.ndarray:
        if not history:
            return np.zeros(2, dtype=np.float64)
        hist = history[-max_ctx:]
        taus = np.stack([h["tau_applied"] for h in hist], axis=0)
        sigma_hat = np.maximum(np.sqrt(np.mean(taus ** 2, axis=0)), 5.0)

        xs_list = [
            _arm_features_from_kinematics(
                torch.as_tensor(h["q"], dtype=torch.float64),
                torch.as_tensor(h["dq"], dtype=torch.float64),
                torch.as_tensor(h["ddq_obs"], dtype=torch.float64),
            )
            for h in hist
        ]
        xs_list.append(
            _arm_features_from_kinematics(
                torch.as_tensor(q, dtype=torch.float64),
                torch.as_tensor(dq, dtype=torch.float64),
                torch.as_tensor(ddq_des, dtype=torch.float64),
            )
        )
        xs = torch.stack(xs_list, dim=0).unsqueeze(0)  # [1, L+1, 8]
        ys = torch.zeros((1, len(xs_list), 2), dtype=torch.float64)
        ys[0, :-1, :] = torch.as_tensor(taus / sigma_hat, dtype=torch.float64)

        batch = _pack_paired_sequence(xs, ys)
        if is_bus:
            batch = pack_task_batch_to_bus(batch, d_x=8, d_y=2)
        bd = TaskBatch(batch.inputs.to(device), batch.targets.to(device), batch.mask.to(device), batch.length)
        query_pos = 2 * (len(xs_list) - 1) + 1
        if is_bus and ridge_w is not None and ridge_b is not None:
            from studies.borrowed_geometry.lib.whitebox import _extract_pre_decoder_features

            h = _extract_pre_decoder_features(model, bd)
            pred = (h[0, query_pos].float() @ ridge_w.to(device) + ridge_b.to(device)).cpu().numpy()
        else:
            x = bd.inputs.float()
            h = model.input_enc(x).float()
            if model.stats_matcher is not None:
                h = model.stats_matcher(h)
            h = model.backbone(h)
            pred = model.decoder(h)[0, query_pos].float().cpu().numpy()
        return pred * sigma_hat

    return _predict


def _make_model_lorenz_predictor(
    model: nn.Module,
    device: torch.device,
    *,
    is_bus: bool = False,
    ridge_w: Tensor | None = None,
    ridge_b: Tensor | None = None,
    max_ctx: int = 32,
):
    @torch.no_grad()
    def _predict(x_norm: np.ndarray, history: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        hist = history[-max_ctx:]
        L = len(hist) + 1
        xs = np.zeros((1, L, 3), dtype=np.float64)
        ys = np.zeros((1, L, 3), dtype=np.float64)
        for i, (xk, yk) in enumerate(hist):
            xs[0, i] = xk
            ys[0, i] = yk
        xs[0, -1] = x_norm
        batch = _pack_paired_sequence(torch.as_tensor(xs), torch.as_tensor(ys))
        if is_bus:
            batch = pack_task_batch_to_bus(batch, d_x=3, d_y=3)
        bd = TaskBatch(batch.inputs.to(device), batch.targets.to(device), batch.mask.to(device), batch.length)
        query_pos = 2 * (L - 1) + 1
        if is_bus and ridge_w is not None and ridge_b is not None:
            from studies.borrowed_geometry.lib.whitebox import _extract_pre_decoder_features

            h = _extract_pre_decoder_features(model, bd)
            return (h[0, query_pos].float() @ ridge_w.to(device) + ridge_b.to(device)).cpu().numpy()
        x = bd.inputs.float()
        h = model.input_enc(x).float()
        if model.stats_matcher is not None:
            h = model.stats_matcher(h)
        h = model.backbone(h)
        return model.decoder(h)[0, query_pos].float().cpu().numpy()

    return _predict


def _register_head_ablation_hooks(
    model: LinearTransferModel,
    ablate_pairs: set[tuple[int, int]],
    mean_acts: list[Tensor],
    n_heads: int,
    head_dims: list[int],
    device: torch.device,
) -> list[Any]:
    """Register o_proj pre-hooks that mean-ablate ``ablate_pairs`` (global_layer, head_idx)."""
    backbone = model.backbone
    local_of_global = {int(gL): loc for loc, gL in enumerate(backbone.layer_indices)}
    by_loc: dict[int, list[int]] = {}
    for gL, hi in ablate_pairs:
        if gL in local_of_global:
            by_loc.setdefault(local_of_global[gL], []).append(int(hi))

    handles: list[Any] = []
    for loc, h_idxs in by_loc.items():
        idx_t = torch.tensor(sorted(set(h_idxs)), dtype=torch.long, device=device)
        mvec = mean_acts[loc].to(device)
        hd_loc = head_dims[loc]

        def _pre(_m: Any, args: Any, _idx: Tensor = idx_t, _mv: Tensor = mvec, _hd: int = hd_loc):
            x = args[0]
            B, T, D = x.shape
            xf = x.float().reshape(B, T, n_heads, _hd).clone()
            xf[:, :, _idx, :] = _mv[_idx].view(1, 1, -1, _hd)
            return (xf.reshape(B, T, D).to(x.dtype),) + args[1:]

        handles.append(backbone.layers[loc].self_attn.o_proj.register_forward_pre_hook(_pre))
    return handles


@torch.no_grad()
def _cache_head_means(model: LinearTransferModel, task: Any, device: torch.device, dry: bool):
    from studies.borrowed_geometry.lib.mechanistic import _attn_head_spec

    backbone = model.backbone
    specs = [_attn_head_spec(lyr.self_attn) for lyr in backbone.layers]
    n_heads = specs[0][0]
    head_dims = [hd for _, hd in specs]
    sums = [torch.zeros(n_heads, head_dims[loc], dtype=torch.float64) for loc in range(len(backbone.layers))]
    counts = [0] * len(backbone.layers)
    handles = []
    for loc, lyr in enumerate(backbone.layers):
        hd_loc = head_dims[loc]

        def _pre(_m: Any, args: Any, _loc: int = loc, _hd: int = hd_loc):
            x = args[0]
            B, T, _ = x.shape
            sums[_loc] += x.detach().float().reshape(B, T, n_heads, _hd).sum(dim=(0, 1)).double().cpu()
            counts[_loc] += int(B * T)

        handles.append(lyr.self_attn.o_proj.register_forward_pre_hook(_pre))
    try:
        n_ep = 4 if dry else 32
        raw = task.sample(batch_size=n_ep, length=8 if dry else 16, seed=7901)
        bd = TaskBatch(raw.inputs.to(device), raw.targets.to(device), raw.mask.to(device), raw.length)
        model(bd)
    finally:
        for h in handles:
            h.remove()
    means = [(sums[loc] / max(counts[loc], 1)).float() for loc in range(len(backbone.layers))]
    return means, n_heads, head_dims


def run_phase_7c(
    out_dir: Path,
    ckpt_dir: Path,
    ref_probes_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    no_evict: bool,
    tmp_dir: Path | None,
) -> dict[str, Any]:
    autopsy_summary: dict[str, Any] = {}
    spec_by_tag = {sp["tag"]: sp for sp in SCALE_LADDER_SPECS}
    autopsy_tags = ("qwen_7b",) if dry else ("qwen_7b", "qwen_32b", "qwen_72b")
    demo_primary_tag = "qwen_7b" if dry else "qwen_72b"

    arm_circuits: dict[str, dict[str, Any]] = {}
    lorenz_circuits: dict[str, dict[str, Any]] = {}
    arm_ref_q_true: np.ndarray | None = None
    arm_ref_ee_true: np.ndarray | None = None
    lorenz_ref_xz_true: np.ndarray | None = None

    # 1. 7B -> 32B -> 72B Circuit Autopsy on P1-ID & P2 (+ Plate X primary rollouts while model is loaded!)
    for idx, tag in enumerate(autopsy_tags):
        sp = spec_by_tag[tag]
        src, eff_repo, bounds, is_large = _resolve_scale_source(sp, dry=dry, tmp_dir=tmp_dir, seed=7600 + idx)
        lo, hi = bounds
        calib_rms = float(sp["calib_rms"])

        probe = _load_or_build_english_probe(
            tag=tag, src=src, layer_indices=list(range(lo, hi + 1)),
            ref_probes_dir=ref_probes_dir, device=device, compute_dtype=compute_dtype, dry=dry,
        )
        bb = FrozenHFSlice.from_pretrained_selective(
            src, start=lo, end=hi, compute_dtype=compute_dtype,
            mode="pretrained", grad_checkpointing=bool(sp["grad_ckpt"] and not dry), device=device,
        )
        try:
            for tk in ("p1_id", "p2"):
                ptask = _make_physics_task(tk, dry=dry)
                ckpt_p = ckpt_dir / f"task_{tag}_{tk}.pt"
                model = _load_linear_ckpt(bb, ptask.input_dim, ptask.output_dim, ckpt_p, calib_rms=calib_rms)
                if model is None:
                    # Standalone fallback: train if checkpoint wasn't produced by Phase 7b
                    model = LinearTransferModel(
                        backbone=bb, input_dim=ptask.input_dim, output_dim=ptask.output_dim,
                        stats_matcher=ScalarRMSMatcher(init_rms=calib_rms), init_seed=42, loss_kind="mse",
                    ).to(device)
                    cfg = _make_train_cfg(
                        steps=3000, dry=dry, batch_size=int(sp["batch_size"]), lr=1e-3, seed=42,
                        save_ckpt_path=ckpt_p,
                    )
                    p_train = _make_physics_task(tk, dry=dry, for_train=True)
                    train_transfer(model, p_train, cfg, device=device, verbose=not dry, eval_task=ptask)
                model = model.to(device).eval()

                aut_path = out_dir / "autopsy" / f"autopsy_{tag}_{tk}.json"
                if resume and _is_valid_json(aut_path):
                    aut_res = json.loads(aut_path.read_text(encoding="utf-8"))
                else:
                    print(f"[Exp7 7c Autopsy] {tag} on {tk}", flush=True)
                    aut_res = run_physics_circuit_autopsy(
                        model=model,
                        task=ptask,
                        probe_result=probe,
                        lengths=(8, 16) if dry else (16, 32),
                        device=device,
                        fractions=(0.02, 0.05, 0.10, 0.20),
                        ks=(2, 4) if dry else (4, 8, 16),
                        compare_ks=(2, 4) if dry else (4, 8, 16),
                        n_random_draws=2 if dry else 5,
                        eval_samples=4 if dry else 128,
                        mean_cache_samples=4 if dry else 64,
                        attr_samples=4 if dry else 64,
                        probe_n_episodes=8 if dry else 128,
                        batch_size=4 if dry else min(int(sp["batch_size"]), 32),
                        d_x=PHYSICS_TASK_SPECS[tk]["d_x"],
                    )
                    _atomic_write_json(aut_path, {"phase": "7c_autopsy_demos", "tag": tag, "task": tk, **aut_res})
                autopsy_summary[f"{tag}_{tk}"] = {
                    "spearman_ind": aut_res["head_attribution"]["spearman_with_english_induction"],
                    "monomial_gain": aut_res["monomial_probe"]["summary"]["total_nonlinear_r2_gain"],
                }

                # Collect Plate X intact / keep_eng / ko_2 rollouts while primary model is loaded!
                if tag == demo_primary_tag:
                    slice_set = set(range(lo, hi + 1))
                    slice_heads = [h for h in probe["heads"] if int(h["layer"]) in slice_set]
                    total_h = len(slice_heads)
                    k_10 = max(1, int(round(0.10 * total_h)))
                    k_02 = max(1, int(round(0.02 * total_h)))
                    all_pairs = {(int(h["layer"]), int(h["head"])) for h in slice_heads}
                    keep_10 = {(int(h["layer"]), int(h["head"])) for h in _select_top_english_circuit_heads(slice_heads, k_10)}
                    top_02 = {(int(h["layer"]), int(h["head"])) for h in _select_top_english_circuit_heads(slice_heads, k_02)}
                    means, n_h, h_dims = _cache_head_means(model, ptask, device, dry)

                    if tk == "p1_id":
                        ff_st = 25
                        r_intact = run_planar_arm_closed_loop(_make_model_arm_predictor(model, device), ff_stride=ff_st)
                        arm_circuits["intact"] = r_intact
                        arm_ref_q_true = r_intact["q_true"]
                        arm_ref_ee_true = r_intact["ee_true"]

                        h_keep = _register_head_ablation_hooks(model, all_pairs - keep_10, means, n_h, h_dims, device)
                        try:
                            arm_circuits["keep_eng"] = run_planar_arm_closed_loop(_make_model_arm_predictor(model, device), ff_stride=ff_st)
                        finally:
                            for h in h_keep:
                                h.remove()

                        h_ko = _register_head_ablation_hooks(model, top_02, means, n_h, h_dims, device)
                        try:
                            arm_circuits["ko_2"] = run_planar_arm_closed_loop(_make_model_arm_predictor(model, device), ff_stride=ff_st)
                        finally:
                            for h in h_ko:
                                h.remove()
                    elif tk == "p2":
                        lor_kw = {"n_context": 8 if dry else 32, "dt_sim": 0.05 if dry else 0.01, "seed": 42}
                        r_intact = run_lorenz_closed_loop_rollout(_make_model_lorenz_predictor(model, device), **lor_kw)
                        lorenz_circuits["intact"] = r_intact
                        lorenz_ref_xz_true = r_intact["xz_true"]

                        h_keep = _register_head_ablation_hooks(model, all_pairs - keep_10, means, n_h, h_dims, device)
                        try:
                            lorenz_circuits["keep_eng"] = run_lorenz_closed_loop_rollout(_make_model_lorenz_predictor(model, device), **lor_kw)
                        finally:
                            for h in h_keep:
                                h.remove()

                        h_ko = _register_head_ablation_hooks(model, top_02, means, n_h, h_dims, device)
                        try:
                            lorenz_circuits["ko_2"] = run_lorenz_closed_loop_rollout(_make_model_lorenz_predictor(model, device), **lor_kw)
                        finally:
                            for h in h_ko:
                                h.remove()
                del model
                _cleanup_cuda()

            # Also run Zero-Backprop Bus Plate X rollout while primary slice is still loaded!
            if tag == demo_primary_tag:
                bus_ckpt = ckpt_dir / f"bus_{tag}_joint.pt"
                bus_m = _load_linear_ckpt(bb, BUS_TOTAL_DIM, 4, bus_ckpt, calib_rms=calib_rms)
                if bus_m is not None:
                    bus_m = bus_m.to(device).eval()
                    zbr_arm_p = ckpt_dir / f"zbr_{tag}_p1_id.pt"
                    if zbr_arm_p.is_file():
                        zw = torch.load(zbr_arm_p, map_location="cpu", weights_only=False)
                        arm_circuits["zero_bp"] = run_planar_arm_closed_loop(
                            _make_model_arm_predictor(bus_m, device, is_bus=True, ridge_w=zw["W_out"], ridge_b=zw["b_out"]),
                            ff_stride=25,
                        )
                    zbr_lor_p = ckpt_dir / f"zbr_{tag}_p2.pt"
                    if zbr_lor_p.is_file():
                        zw = torch.load(zbr_lor_p, map_location="cpu", weights_only=False)
                        lorenz_circuits["zero_bp"] = run_lorenz_closed_loop_rollout(
                            _make_model_lorenz_predictor(bus_m, device, is_bus=True, ridge_w=zw["W_out"], ridge_b=zw["b_out"]),
                            n_context=8 if dry else 32, dt_sim=0.05 if dry else 0.01, seed=42,
                        )
                    elif not dry:
                        raise FileNotFoundError(f"Missing Phase 7b checkpoint: {zbr_lor_p}")
                    if not zbr_arm_p.is_file() and not dry:
                        raise FileNotFoundError(f"Missing Phase 7b checkpoint: {zbr_arm_p}")
                elif not dry:
                    raise FileNotFoundError(f"Missing Phase 7b universal bus checkpoint: {bus_ckpt}")
                    del bus_m
                    _cleanup_cuda()
        finally:
            del bb
            _cleanup_cuda()
            if tag != demo_primary_tag:
                _maybe_evict(eff_repo, tag, is_large=is_large, dry=dry, no_evict=no_evict)

    # 2. Cross-Family Bidirectional Zero-Shot Stitching on Physics (Llama-70B <-> Qwen-72B, or 0.5B <-> 7B in dryrun)
    stitch_path = out_dir / "stitch" / "physics_stitch.json"
    sp_a = spec_by_tag["qwen_0p5b" if dry else "llama_70b"]
    sp_b = spec_by_tag[demo_primary_tag]
    src_a, repo_a, bounds_a, large_a = _resolve_scale_source(sp_a, dry=dry, tmp_dir=tmp_dir, seed=7701)
    src_b, repo_b, bounds_b, large_b = _resolve_scale_source(sp_b, dry=dry, tmp_dir=tmp_dir, seed=7702)

    probe_b = _load_or_build_english_probe(
        tag=sp_b["tag"], src=src_b, layer_indices=list(range(bounds_b[0], bounds_b[1] + 1)),
        ref_probes_dir=ref_probes_dir, device=device, compute_dtype=compute_dtype, dry=dry,
    )
    topo_b = find_topological_split(probe_b, list(range(bounds_b[0], bounds_b[1] + 1)))
    split_b = int(topo_b["split_local"])
    split_a = max(1, (bounds_a[1] - bounds_a[0] + 1) // 2)

    stitch_tasks: dict[str, Any] = {}
    stitch_maps: dict[str, tuple[Tensor, Tensor]] = {}
    for tk in ("p1_id", "p2"):
        ptask = _make_physics_task(tk, dry=dry)
        ck_a = ckpt_dir / f"task_{sp_a['tag']}_{tk}.pt"
        ck_b = ckpt_dir / f"task_{sp_b['tag']}_{tk}.pt"
        if not dry and (not ck_a.is_file() or not ck_b.is_file()):
            raise FileNotFoundError(f"Missing Phase 7b stitch checkpoints: {ck_a} / {ck_b}")
        if ck_a.is_file() and ck_b.is_file():
            st_res = _decoupled_physics_stitch(
                src_a, bounds_a, ck_a, float(sp_a["calib_rms"]), split_a,
                src_b, bounds_b, ck_b, float(sp_b["calib_rms"]), split_b,
                task=ptask,
                cal_length=8 if dry else 16,
                test_length=16 if dry else 64,
                device=device,
                compute_dtype=compute_dtype,
                n_cal=8 if dry else 256,
                n_test=8 if dry else 256,
                batch_size=4 if dry else 16,
                return_maps=True,
            )
            stitch_maps[tk] = (st_res["a_to_b"].pop("_A_map"), st_res["a_to_b"].pop("_b_map"))
            st_res["b_to_a"].pop("_A_map", None)
            st_res["b_to_a"].pop("_b_map", None)

            # RowShuffle stitch control when RS checkpoints exist
            ck_a_rs = ckpt_dir / f"task_{sp_a['tag']}_{tk}_rs.pt"
            ck_b_rs = ckpt_dir / f"task_{sp_b['tag']}_{tk}_rs.pt"
            if ck_a_rs.is_file() and ck_b_rs.is_file():
                st_res["row_shuffle_stitch"] = _decoupled_physics_stitch(
                    src_a, bounds_a, ck_a_rs, float(sp_a["calib_rms"]), split_a,
                    src_b, bounds_b, ck_b_rs, float(sp_b["calib_rms"]), split_b,
                    task=ptask,
                    cal_length=8 if dry else 16,
                    test_length=16 if dry else 64,
                    device=device,
                    compute_dtype=compute_dtype,
                    mode_a="row_shuffle",
                    mode_b="row_shuffle",
                    n_cal=8 if dry else 256,
                    n_test=8 if dry else 256,
                    batch_size=4 if dry else 16,
                )
            stitch_tasks[tk] = st_res

    stitch_payload = {
        "phase": "7c_autopsy_demos",
        "model_a": {"tag": sp_a["tag"], "repo_id": repo_a, "slice": list(range(bounds_a[0], bounds_a[1] + 1)), "split": split_a},
        "model_b": {"tag": sp_b["tag"], "repo_id": repo_b, "slice": list(range(bounds_b[0], bounds_b[1] + 1)), "split": split_b, "topological": topo_b},
        "tasks": stitch_tasks,
    }
    _atomic_write_json(stitch_path, stitch_payload)

    # 3. Complete remaining Plate X circuits: online_rls, row_shuffle, stitch (+ fallbacks if missing)
    arm_circuits["online_rls"] = run_planar_arm_closed_loop(_make_online_rls_arm_predictor(), ff_stride=25)
    lorenz_circuits["online_rls"] = run_lorenz_closed_loop_rollout(
        _make_online_rls_lorenz_predictor(), n_context=8 if dry else 32, dt_sim=0.05 if dry else 0.01, seed=42
    )

    # RowShuffle closed-loop rollout on primary model
    bb_rs_demo = FrozenHFSlice.from_pretrained_selective(
        src_b, start=bounds_b[0], end=bounds_b[1], compute_dtype=compute_dtype,
        mode="row_shuffle", shuffle_seed=42, device=device,
    )
    try:
        for tk, cdict, runner in (
            ("p1_id", arm_circuits, lambda m: run_planar_arm_closed_loop(_make_model_arm_predictor(m, device), ff_stride=25)),
            ("p2", lorenz_circuits, lambda m: run_lorenz_closed_loop_rollout(
                _make_model_lorenz_predictor(m, device), n_context=8 if dry else 32, dt_sim=0.05 if dry else 0.01, seed=42
            )),
        ):
            ptask = _make_physics_task(tk, dry=dry)
            rs_ck = ckpt_dir / f"task_{sp_b['tag']}_{tk}_rs.pt"
            rs_m = _load_linear_ckpt(bb_rs_demo, ptask.input_dim, ptask.output_dim, rs_ck, calib_rms=float(sp_b["calib_rms"]))
            if rs_m is None:
                if not dry:
                    raise FileNotFoundError(f"Missing Phase 7b RowShuffle checkpoint: {rs_ck}")
                rs_m = LinearTransferModel(bb_rs_demo, ptask.input_dim, ptask.output_dim, init_seed=42, loss_kind="mse")
            rs_m = rs_m.to(device).eval()
            cdict["row_shuffle"] = runner(rs_m)
            del rs_m
            _cleanup_cuda()
    finally:
        del bb_rs_demo
        _cleanup_cuda()

    # Zero-shot stitch closed-loop rollout (A_head -> Ridge(A_map, b_map) -> B_tail)
    if "p1_id" in stitch_maps or "p2" in stitch_maps:
        bb_a = FrozenHFSlice.from_pretrained_selective(
            src_a, start=bounds_a[0], end=bounds_a[1], compute_dtype=compute_dtype, mode="pretrained", device=device
        )
        bb_b = FrozenHFSlice.from_pretrained_selective(
            src_b, start=bounds_b[0], end=bounds_b[1], compute_dtype=compute_dtype, mode="pretrained", device=device
        )
        try:
            for tk in ("p1_id", "p2"):
                if tk not in stitch_maps:
                    continue
                ptask = _make_physics_task(tk, dry=dry)
                m_a = _load_linear_ckpt(bb_a, ptask.input_dim, ptask.output_dim, ckpt_dir / f"task_{sp_a['tag']}_{tk}.pt", calib_rms=float(sp_a["calib_rms"]))
                m_b = _load_linear_ckpt(bb_b, ptask.input_dim, ptask.output_dim, ckpt_dir / f"task_{sp_b['tag']}_{tk}.pt", calib_rms=float(sp_b["calib_rms"]))
                if m_a is None or m_b is None:
                    continue
                m_a, m_b = m_a.to(device).eval(), m_b.to(device).eval()
                head_a, _ = _split_backbone_halves(m_a.backbone, split_a)
                _, tail_b = _split_backbone_halves(m_b.backbone, split_b)
                A_map, b_map = stitch_maps[tk][0].to(device), stitch_maps[tk][1].to(device)

                class _StitchedWrapper(nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.input_enc = m_a.input_enc
                        self.stats_matcher = m_a.stats_matcher
                        self.decoder = m_b.decoder

                    def backbone(self, h_in: Tensor) -> Tensor:
                        h_mid = head_a(h_in)
                        z = h_mid.float() @ A_map + b_map
                        return tail_b(z)

                st_wrap = _StitchedWrapper().eval()
                if tk == "p1_id":
                    arm_circuits["stitch"] = run_planar_arm_closed_loop(_make_model_arm_predictor(st_wrap, device), ff_stride=25)
                else:
                    lorenz_circuits["stitch"] = run_lorenz_closed_loop_rollout(
                        _make_model_lorenz_predictor(st_wrap, device),
                        n_context=8 if dry else 32, dt_sim=0.05 if dry else 0.01, seed=42,
                    )
                del m_a, m_b, st_wrap
                _cleanup_cuda()
        finally:
            del bb_a, bb_b
            _cleanup_cuda()

    # Fill any missing circuit key cleanly only in dryrun; fail loud in production!
    for key in ("zero_bp", "stitch"):
        if key not in arm_circuits:
            if not dry:
                raise RuntimeError(f"Missing Plate X arm circuit '{key}' — refusing to write dummy fallback.")
            arm_circuits[key] = run_planar_arm_closed_loop(None, ff_stride=25)
        if key not in lorenz_circuits:
            if not dry:
                raise RuntimeError(f"Missing Plate X lorenz circuit '{key}' — refusing to write dummy fallback.")
            lorenz_circuits[key] = run_lorenz_closed_loop_rollout(
                None, n_context=8 if dry else 32, dt_sim=0.05 if dry else 0.01, seed=42
            )

    assert arm_ref_q_true is not None and arm_ref_ee_true is not None and lorenz_ref_xz_true is not None
    arm_payload = serialize_plate_x_arm_trajectories(arm_circuits, arm_ref_q_true, arm_ref_ee_true, t_shift=48)
    lor_payload = serialize_plate_x_lorenz_trajectories(lorenz_circuits, lorenz_ref_xz_true, dt_frame=0.05)

    arm_bytes = _write_compact_json(out_dir / "demos" / "arm_trajectories.json", arm_payload)
    lor_bytes = _write_compact_json(out_dir / "demos" / "lorenz_trajectories.json", lor_payload)
    print(f"[Exp7 7c Plate X] wrote arm ({arm_bytes} B) + lorenz ({lor_bytes} B) = {arm_bytes + lor_bytes} B", flush=True)

    _maybe_evict(repo_a, sp_a["tag"], is_large=large_a, dry=dry, no_evict=no_evict)
    _maybe_evict(repo_b, sp_b["tag"], is_large=large_b, dry=dry, no_evict=no_evict)

    return {
        "autopsy": autopsy_summary,
        "stitch": str(stitch_path),
        "demos": {"arm_bytes": arm_bytes, "lorenz_bytes": lor_bytes},
    }


# ---------------------------------------------------------------------------
# CLI & Main Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Experiment 7 Master Runner: Borrowed Physics, Universal Frozen Bus, & Referee Controls"
    )
    p.add_argument("--out-dir", type=str, default="studies/borrowed_geometry/results/exp7_full")
    p.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=["7a_referee", "7b_physics_scale", "7c_autopsy_demos", "all"],
    )
    p.add_argument("--resume", action="store_true", help="Skip already-written valid JSON files")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=list(DTYPE_MAP))
    p.add_argument("--ckpt-dir", type=str, default=None, help="Checkpoint dir (defaults to <out-dir>/ckpts)")
    p.add_argument("--ref-probes-dir", type=str, default="studies/borrowed_geometry/results/exp5_full/probes")
    p.add_argument("--dryrun-synthetic", action="store_true", help="Fast CPU synthetic dry-run for smoke testing")
    p.add_argument("--no-evict", action="store_true", help="Disable automatic HF cache eviction after >=32B models")
    return p.parse_args(argv)


def run_exp7(args: argparse.Namespace) -> dict[str, Any]:
    phases = ALL_PHASES if args.phase == "all" else (args.phase,)
    out_dir = Path(args.out_dir)
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else (out_dir / "ckpts")
    ref_probes_dir = Path(args.ref_probes_dir)
    for sub in ("referee", "baselines", "physics", "autopsy", "stitch", "demos"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    compute_dtype = torch.float32 if (args.dryrun_synthetic and device.type == "cpu") else DTYPE_MAP[args.dtype]

    tmp_ctx = tempfile.TemporaryDirectory(prefix="exp7_synth_") if args.dryrun_synthetic else None
    tmp_dir = Path(tmp_ctx.name) if tmp_ctx is not None else None
    t_all = time.time()
    summary: dict[str, Any] = {
        "phase_requested": args.phase,
        "device": args.device,
        "dtype": str(compute_dtype),
        "dryrun_synthetic": bool(args.dryrun_synthetic),
        "results": {},
    }
    try:
        for phase in phases:
            if phase == "7a_referee":
                summary["results"][phase] = run_phase_7a(
                    out_dir, device, compute_dtype, args.dryrun_synthetic, args.resume, args.no_evict, tmp_dir
                )
            elif phase == "7b_physics_scale":
                summary["results"][phase] = run_phase_7b(
                    out_dir, ckpt_dir, device, compute_dtype, args.dryrun_synthetic, args.resume, args.no_evict, tmp_dir
                )
            elif phase == "7c_autopsy_demos":
                summary["results"][phase] = run_phase_7c(
                    out_dir, ckpt_dir, ref_probes_dir, device, compute_dtype,
                    args.dryrun_synthetic, args.resume, args.no_evict, tmp_dir,
                )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
        _cleanup_cuda()

    summary["wall_s"] = round(time.time() - t_all, 2)
    _atomic_write_json(out_dir / "summary.json", summary)
    return summary


if __name__ == "__main__":
    run_exp7(parse_args())
