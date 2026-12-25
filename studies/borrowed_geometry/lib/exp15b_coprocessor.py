"""Experiment 15B: The Platonic Coprocessor — One Immutable 288 MB Crystal
Driving 3 Real-World / High-D Streams at >100 Hz + True Split-Brain Double-Necessity.

Provides:
  - **World 1 — Real Human Clinical Biosignals (`PhysioNetECGTask`):**
    Pure-Python MIT-BIH Format-212 binary `.dat` reader (zero `wfdb` dependency),
    direct HTTPS downloader + local cache for 24 MIT-BIH Arrhythmia recordings
    with strict subject-disjoint split (16 train patients, 8 unseen held-out patients),
    clean 360 Hz -> 90 Hz (4x) anti-aliased downsampling, and strictly causal
    `TaskBatch` windowing. Includes a deterministic synthetic-ECG fallback ONLY
    when explicitly enabled (`synthetic_fallback=True`, e.g. `--dry` unit tests).
  - **World 2 — Spatiotemporal Chaos (`KuramotoSivashinskyPDETask`):**
    Pure NumPy/PyTorch ETDRK4 spectral solver for
    ``u_t + u u_x + u_{xx} + nu u_{xxxx} = 0`` on ``[0, 22*pi]`` (``N=64``),
    projected onto the top ``d=16`` real Fourier modes ``[cos_1..8, sin_1..8]``,
    with per-episode random viscosity ``nu ~ U[0.8, 1.4]`` and a sudden mid-episode
    regime shock ``nu -> nu' ~ U[0.6, 1.8]`` at ``t = L // 2``.
  - **World 3 — Nonlocal Contact-Rich Multi-Joint Robotics (`ContactHopperFaultEnv`):**
    Deterministic ``float64`` 2-link planar contact arm / hopper
    (``q = [x, z, theta1, theta2]``, ``dq = [vx, vz, dtheta1, dtheta2]``,
    ``u = [tau1, tau2]``) with sharp unilateral ground contact (``z >= 0``
    elastic-plastic normal impulse + Coulomb tangential friction ``mu * F_n * sign(vx)``)
    and hidden mid-episode actuator failure at ``t = 40`` (random joint loses
    50–70% torque while ground ``(mu, e, k_g)`` shifts). Includes
    ``OracleContactController``, ``NominalContactController``,
    ``OnlineFFRLSController``, ``ScratchTransformerController``,
    ``ContactControllerWrapper``, ``train_contact_dagger``, and
    ``evaluate_contact_controller``.
  - **Streaming Classical Baselines:**
    ``evaluate_streaming_ff_rls`` and ``evaluate_streaming_linear_ar`` for Worlds 1 & 2.
  - **Single-Process Hot-Swap Systems Benchmark (`benchmark_hot_swap_coprocessor`):**
    Mounts all 3 domain adapters/cartridges onto ONE shared immutable frozen
    attention crystal, benchmarks interleaved ``B=1`` streaming latency
    (``p50/p95/p99``, ``Hz``), hot-swap latency, resident GPU memory, and verifies
    exact ``0.00%`` bit-identical forgetting across swaps.
"""
from __future__ import annotations

import math
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from .backbones import RoPETransformer
from .physics_tasks import planar_arm_forward_accel, planar_arm_inverse_torque
from .tasks import TaskBatch, derive_seed
from .transfer import LinearTransferModel

__all__ = [
    "MITBIH_ALL_RECORDS",
    "MITBIH_TRAIN_RECORDS",
    "MITBIH_TEST_RECORDS",
    "ContactControllerWrapper",
    "ContactHopperFaultEnv",
    "KuramotoSivashinskyPDETask",
    "NominalContactController",
    "OnlineFFRLSController",
    "OracleContactController",
    "PhysioNetECGTask",
    "ScratchTransformerController",
    "benchmark_hot_swap_coprocessor",
    "encode_mitbih_212",
    "evaluate_contact_controller",
    "evaluate_streaming_ff_rls",
    "evaluate_streaming_linear_ar",
    "parse_mitbih_header",
    "read_mitbih_212",
    "train_contact_dagger",
]


# ---------------------------------------------------------------------------
# World 1: Real Human Clinical Biosignals (PhysioNet MIT-BIH Format-212 ECG)
# ---------------------------------------------------------------------------

MITBIH_BASE_URL = "https://physionet.org/files/mitdb/1.0.0"

MITBIH_ALL_RECORDS: tuple[int, ...] = (
    100, 101, 103, 105, 106, 108, 109, 111,
    112, 113, 115, 116, 117, 118, 119, 121,
    122, 123, 124, 200, 201, 202, 205, 207,
)
MITBIH_TRAIN_RECORDS: tuple[int, ...] = MITBIH_ALL_RECORDS[:16]
MITBIH_TEST_RECORDS: tuple[int, ...] = MITBIH_ALL_RECORDS[16:]

# Fixed physical normalization scale (0.5 mV -> ~O(1) unit variance, zero leakage)
ECG_MV_SCALE: float = 0.5
ECG_MV_CLIP: float = 5.0


def encode_mitbih_212(samples: np.ndarray) -> bytes:
    """Encode signed 12-bit integer array ``[-2048, 2047]`` into MIT-BIH Format-212 bytes.

    Accepts 1D (even length) or 2D ``[N, n_channels]`` integer arrays. Each pair
    of 12-bit samples ``(s0, s1)`` packs into 3 bytes ``(b0, b1, b2)``:
      - ``b0 = u0 & 0xFF``
      - ``b1 = ((u0 >> 8) & 0x0F) | (((u1 >> 8) & 0x0F) << 4)``
      - ``b2 = u1 & 0xFF``
    where ``u = s & 0xFFF`` (12-bit two's complement).
    """
    flat = np.asarray(samples, dtype=np.int32).reshape(-1)
    if flat.size % 2 != 0:
        raise ValueError(f"Format-212 encoding requires an even number of samples, got {flat.size}")
    if flat.size > 0 and (int(flat.min()) < -2048 or int(flat.max()) > 2047):
        raise ValueError(
            f"Format-212 samples must lie in [-2048, 2047], got [{int(flat.min())}, {int(flat.max())}]"
        )
    u = flat & 0xFFF
    u0 = u[0::2]
    u1 = u[1::2]
    b0 = (u0 & 0xFF).astype(np.uint8)
    b1 = (((u0 >> 8) & 0x0F) | (((u1 >> 8) & 0x0F) << 4)).astype(np.uint8)
    b2 = (u1 & 0xFF).astype(np.uint8)
    out = np.empty((u0.size, 3), dtype=np.uint8)
    out[:, 0] = b0
    out[:, 1] = b1
    out[:, 2] = b2
    return out.tobytes()


def read_mitbih_212(data_bytes: bytes, n_channels: int = 2) -> np.ndarray:
    """Pure-Python/NumPy MIT-BIH Format-212 binary ``.dat`` decoder (zero ``wfdb`` dep).

    Returns an ``int32`` array of shape ``[n_samples, n_channels]`` containing
    exact signed 12-bit ADC integers in ``[-2048, 2047]``.
    """
    if n_channels < 1:
        raise ValueError(f"n_channels must be >= 1, got {n_channels}")
    raw = np.frombuffer(data_bytes, dtype=np.uint8)
    n_triplets = raw.size // 3
    if n_triplets == 0:
        return np.zeros((0, n_channels), dtype=np.int32)
    triplets = raw[: n_triplets * 3].reshape(n_triplets, 3).astype(np.int32)
    b0 = triplets[:, 0]
    b1 = triplets[:, 1]
    b2 = triplets[:, 2]

    u0 = b0 | ((b1 & 0x0F) << 8)
    u1 = b2 | (((b1 >> 4) & 0x0F) << 8)
    s0 = np.where(u0 >= 2048, u0 - 4096, u0)
    s1 = np.where(u1 >= 2048, u1 - 4096, u1)

    interleaved = np.empty(n_triplets * 2, dtype=np.int32)
    interleaved[0::2] = s0
    interleaved[1::2] = s1

    n_frames = interleaved.size // n_channels
    return interleaved[: n_frames * n_channels].reshape(n_frames, n_channels)


def parse_mitbih_header(hea_text: str) -> dict[str, Any]:
    """Parse a standard PhysioNet MIT-BIH ``.hea`` header file."""
    lines = [ln.strip() for ln in hea_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        raise ValueError("Empty MIT-BIH .hea header")

    first = lines[0].split()
    if len(first) < 3:
        raise ValueError(f"Malformed MIT-BIH header line 0: {lines[0]!r}")
    record_name = first[0]
    n_sig = int(first[1])
    fs = float(first[2].split("/")[0])
    n_samples = int(first[3]) if len(first) >= 4 else 0

    gains: list[float] = []
    baselines: list[float] = []
    for i in range(1, min(len(lines), 1 + n_sig)):
        parts = lines[i].split()
        gain = 200.0
        baseline = 1024.0
        if len(parts) >= 3:
            gain_tok = parts[2].split("/")[0]
            if "(" in gain_tok and ")" in gain_tok:
                g_str, rest = gain_tok.split("(", 1)
                b_str = rest.split(")", 1)[0]
                gain = float(g_str) if g_str else 200.0
                baseline = float(b_str) if b_str else 1024.0
            else:
                gain = float(gain_tok)
                if len(parts) >= 5:
                    baseline = float(parts[4])
        elif len(parts) >= 5:
            baseline = float(parts[4])
        if gain == 0.0:
            gain = 200.0
        gains.append(gain)
        baselines.append(baseline)

    while len(gains) < n_sig:
        gains.append(200.0)
        baselines.append(1024.0)

    return {
        "record_name": record_name,
        "n_sig": n_sig,
        "fs": fs,
        "n_samples": n_samples,
        "gains": gains,
        "baselines": baselines,
    }


def _download_mitbih_record(
    record_id: int,
    cache_dir: Path,
    timeout_sec: float = 30.0,
) -> tuple[Path, Path]:
    """Download ``{record_id}.hea`` and ``{record_id}.dat`` from PhysioNet HTTPS into ``cache_dir``."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    hea_path = cache_dir / f"{record_id}.hea"
    dat_path = cache_dir / f"{record_id}.dat"

    for ext, dst in (("hea", hea_path), ("dat", dat_path)):
        if dst.is_file() and dst.stat().st_size > 0:
            continue
        url = f"{MITBIH_BASE_URL}/{record_id}.{ext}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (PlatonicCoprocessor/1.0)"})
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    payload = resp.read()
                if not payload:
                    raise RuntimeError(f"Empty response downloading {url}")
                tmp.write_bytes(payload)
                tmp.replace(dst)
                last_exc = None
                break
            except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
                last_exc = exc
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
                if attempt < 3:
                    time.sleep(2.0 ** attempt)
        if last_exc is not None:
            raise RuntimeError(
                f"Failed to download real MIT-BIH record {record_id} from {url} after 4 attempts: {last_exc}"
            ) from last_exc

    return hea_path, dat_path


def _generate_synthetic_ecg_record(
    record_id: int,
    n_samples_90hz: int = 12000,
) -> np.ndarray:
    """Deterministic synthetic 2-lead PQRST waveform for offline ``--dry`` unit tests ONLY."""
    rng = np.random.default_rng(int(record_id) * 1009 + 17)
    fs = 90.0
    t = np.arange(n_samples_90hz, dtype=np.float64) / fs

    # Patient-specific heart rate (55..100 bpm), slight respiratory HRV, and 2-lead axis
    hr_hz = rng.uniform(0.92, 1.65)
    hrv_amp = rng.uniform(0.02, 0.08)
    hrv_freq = rng.uniform(0.15, 0.30)
    phase_init = rng.uniform(0.0, 1.0)
    inst_freq = hr_hz * (1.0 + hrv_amp * np.sin(2.0 * np.pi * hrv_freq * t))
    phase = (phase_init + np.cumsum(inst_freq) / fs) % 1.0

    # P, Q, R, S, T Gaussian components in beat phase [0, 1)
    def _gauss(ph: np.ndarray, mu: float, sig: float) -> np.ndarray:
        d = (ph - mu + 0.5) % 1.0 - 0.5
        return np.exp(-0.5 * (d / sig) ** 2)

    a_p = rng.uniform(0.10, 0.22)
    a_q = -rng.uniform(0.12, 0.25)
    a_r = rng.uniform(0.95, 1.65)
    a_s = -rng.uniform(0.18, 0.40)
    a_t = rng.uniform(0.20, 0.45)

    base_wave = (
        a_p * _gauss(phase, 0.16, 0.025)
        + a_q * _gauss(phase, 0.27, 0.010)
        + a_r * _gauss(phase, 0.30, 0.012)
        + a_s * _gauss(phase, 0.33, 0.012)
        + a_t * _gauss(phase, 0.54, 0.045)
    )
    # Second lead has patient-specific rotation, slight phase lag, and distinct T-wave polarity
    rot = rng.uniform(0.35, 1.15)
    t_sign = rng.choice([-1.0, 1.0])
    phase2 = (phase + rng.uniform(-0.008, 0.008)) % 1.0
    lead2 = (
        0.55 * rot * base_wave
        + (0.35 * t_sign) * _gauss(phase2, 0.54, 0.045)
        - 0.25 * _gauss(phase2, 0.32, 0.015)
    )

    # Mild physiological baseline wander + sensor noise
    wander1 = 0.06 * np.sin(2.0 * np.pi * rng.uniform(0.18, 0.32) * t + rng.uniform(0, 6.28))
    wander2 = 0.06 * np.cos(2.0 * np.pi * rng.uniform(0.18, 0.32) * t + rng.uniform(0, 6.28))
    noise = rng.normal(0.0, 0.015, size=(n_samples_90hz, 2))

    sig_mv = np.stack([base_wave + wander1, lead2 + wander2], axis=-1) + noise
    return np.clip(sig_mv, -ECG_MV_CLIP, ECG_MV_CLIP).astype(np.float32)


class PhysioNetECGTask:
    """World 1: Real Human Clinical 2-Lead ECG Forecasting (PhysioNet MIT-BIH).

    - Strict subject-disjoint split: 16 training patients (`MITBIH_TRAIN_RECORDS`)
      vs 8 completely unseen held-out patients (`MITBIH_TEST_RECORDS`).
    - Clean 4x boxcar anti-aliased downsampling from 360 Hz to 90 Hz.
    - Strictly causal next-step forecasting (`input_dim=2`, `output_dim=2`):
      predicts `(lead1[t+1], lead2[t+1])` from history `(lead1[0..t], lead2[0..t])`.
    - Fixed physical normalization (`ECG_MV_SCALE = 0.5` mV, zero future leakage).
    - Fails loudly if PhysioNet download fails unless `synthetic_fallback=True`
      (reserved strictly for `--dry` unit/smoke tests).
    """

    def __init__(
        self,
        split: str = "train",
        *,
        records: Sequence[int] | None = None,
        cache_dir: str | Path | None = None,
        downsample_factor: int = 4,
        max_samples_per_record_90hz: int = 120_000,
        synthetic_fallback: bool = False,
        timeout_sec: float = 30.0,
    ):
        if split not in ("train", "test"):
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")
        if downsample_factor < 1:
            raise ValueError(f"downsample_factor must be >= 1, got {downsample_factor}")

        self.split = str(split)
        self.records: tuple[int, ...] = (
            tuple(int(r) for r in records)
            if records is not None
            else (MITBIH_TRAIN_RECORDS if split == "train" else MITBIH_TEST_RECORDS)
        )
        self.cache_dir = (
            Path(cache_dir)
            if cache_dir is not None
            else Path.home() / ".cache" / "physionet_mitdb"
        )
        self.downsample_factor = int(downsample_factor)
        self.max_samples_per_record_90hz = int(max_samples_per_record_90hz)
        self.synthetic_fallback = bool(synthetic_fallback)
        self.timeout_sec = float(timeout_sec)

        self.input_dim: int = 2
        self.output_dim: int = 2
        self.source_mode: str = "synthetic_dry" if self.synthetic_fallback else "physionet_mitdb"

        self._signals: list[Tensor] = []
        self._load_records()

    def _load_records(self) -> None:
        ds = self.downsample_factor
        max_n = self.max_samples_per_record_90hz
        for rec in self.records:
            if self.synthetic_fallback:
                sig_mv = _generate_synthetic_ecg_record(rec, n_samples_90hz=min(max_n, 4096))
                sig_norm = sig_mv / ECG_MV_SCALE
                self._signals.append(torch.from_numpy(sig_norm.astype(np.float32)))
                continue

            hea_path, dat_path = _download_mitbih_record(rec, self.cache_dir, timeout_sec=self.timeout_sec)
            hdr = parse_mitbih_header(hea_path.read_text(encoding="utf-8", errors="replace"))
            n_sig = int(hdr["n_sig"])
            if n_sig < 2:
                raise RuntimeError(f"MIT-BIH record {rec} has only {n_sig} channel(s), expected >= 2")

            raw_adc = read_mitbih_212(dat_path.read_bytes(), n_channels=n_sig)[:, :2]
            gains = np.asarray(hdr["gains"][:2], dtype=np.float64)[None, :]
            baselines = np.asarray(hdr["baselines"][:2], dtype=np.float64)[None, :]
            sig_mv = (raw_adc.astype(np.float64) - baselines) / gains

            # Clean 4x boxcar anti-aliasing + decimation (360 Hz -> 90 Hz)
            n_blocks = sig_mv.shape[0] // ds
            if max_n > 0:
                n_blocks = min(n_blocks, max_n)
            if n_blocks < 128:
                raise RuntimeError(f"MIT-BIH record {rec} too short after downsampling: {n_blocks}")
            sig_ds = sig_mv[: n_blocks * ds].reshape(n_blocks, ds, 2).mean(axis=1)
            sig_ds = np.clip(sig_ds, -ECG_MV_CLIP, ECG_MV_CLIP) / ECG_MV_SCALE
            if not np.isfinite(sig_ds).all():
                raise RuntimeError(f"Non-finite values in MIT-BIH record {rec}")
            self._signals.append(torch.from_numpy(sig_ds.astype(np.float32)))

    @property
    def num_subjects(self) -> int:
        return len(self._signals)

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        """Sample ``batch_size`` contiguous windows of length ``length`` (predicting next step)."""
        if length < 2:
            raise ValueError(f"PhysioNetECGTask requires length >= 2, got {length}")
        gen = torch.Generator().manual_seed(int(seed))
        B = int(batch_size)
        L = int(length)
        n_subj = len(self._signals)

        subj_idx = torch.randint(0, n_subj, (B,), generator=gen).tolist()
        x = torch.empty((B, L, 2), dtype=torch.float32)
        y = torch.empty((B, L, 2), dtype=torch.float32)
        for b, si in enumerate(subj_idx):
            sig = self._signals[si]
            max_start = sig.shape[0] - (L + 1)
            if max_start < 1:
                raise ValueError(
                    f"Subject {self.records[si]} length {sig.shape[0]} too short for window L={L}"
                )
            st = int(torch.randint(0, max_start, (1,), generator=gen).item())
            win = sig[st : st + L + 1]
            x[b] = win[:-1]
            y[b] = win[1:]

        mask = torch.ones((B, L), dtype=torch.float32)
        return TaskBatch(inputs=x, targets=y, mask=mask, length=L)


# ---------------------------------------------------------------------------
# World 2: Spatiotemporal Chaos (Kuramoto-Sivashinsky PDE + Viscosity Shock)
# ---------------------------------------------------------------------------

KS_DOMAIN_LEN: float = 22.0 * math.pi
KS_MODE_SCALE: float = 0.5  # Fixed physical normalization scale (zero leakage)


def _etdrk4_coeffs(L_op: np.ndarray, dt: float, M: int = 16) -> tuple[np.ndarray, ...]:
    """Kassam & Trefethen (2005) contour-integral ETDRK4 coefficients for real-valued rfft."""
    # L_op: [B, K] real
    E = np.exp(dt * L_op)
    E2 = np.exp(0.5 * dt * L_op)
    r = np.exp(1j * np.pi * (np.arange(1, M + 1, dtype=np.float64) - 0.5) / float(M))  # [M]
    LR = dt * L_op[..., None] + r[None, None, :]  # [B, K, M]
    Q = dt * np.real(np.mean((np.exp(0.5 * LR) - 1.0) / LR, axis=-1))
    f1 = dt * np.real(np.mean((-4.0 - LR + np.exp(LR) * (4.0 - 3.0 * LR + LR**2)) / (LR**3), axis=-1))
    f2 = dt * np.real(np.mean((2.0 + LR + np.exp(LR) * (-2.0 + LR)) / (LR**3), axis=-1))
    f3 = dt * np.real(np.mean((-4.0 - 3.0 * LR - LR**2 + np.exp(LR) * (4.0 - LR)) / (LR**3), axis=-1))
    return E, E2, Q, f1, f2, f3


def integrate_ks_batch(
    batch_size: int,
    n_steps: int,
    *,
    seed: int,
    N: int = 64,
    n_modes: int = 8,
    domain_len: float = KS_DOMAIN_LEN,
    dt_sim: float = 0.05,
    n_substeps: int = 4,
    n_burnin: int = 120,
    nu_pre_range: tuple[float, float] = (0.8, 1.4),
    nu_post_range: tuple[float, float] = (0.6, 1.8),
    shock_step: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate batched 1D Kuramoto-Sivashinsky PDE via dealiased ETDRK4.

    Equation: ``u_t + u u_x + u_{xx} + nu u_{xxxx} = 0`` on ``[0, domain_len]``.
    Projects onto top ``n_modes`` complex modes ``1..n_modes`` -> ``2 * n_modes``
    real Fourier modes ``[cos_1..n_modes, sin_1..n_modes]``.
    Applies a sudden mid-episode viscosity shock ``nu_pre -> nu_post`` at ``shock_step``.

    Returns:
      ``modes``: ``[B, n_steps + 1, 2 * n_modes]`` float32
      ``nu_pre``: ``[B]`` float64
      ``nu_post``: ``[B]`` float64
    """
    rng = np.random.default_rng(int(seed))
    B = int(batch_size)
    k = (2.0 * np.pi / float(domain_len)) * np.arange(0, N // 2 + 1, dtype=np.float64)  # [K]
    k2 = k * k
    k4 = k2 * k2
    ik_half = -0.5j * k  # Fourier multiplier for -0.5 * d/dx(u^2)
    # 2/3-rule dealiasing mask (zeros out high frequencies m > N/3 and DC m=0)
    dealias = (np.arange(0, N // 2 + 1) <= (N // 3)).astype(np.float64)
    dealias[0] = 0.0

    nu_pre = rng.uniform(nu_pre_range[0], nu_pre_range[1], size=(B,))
    nu_post = rng.uniform(nu_post_range[0], nu_post_range[1], size=(B,))

    # Smooth random initial conditions on [0, domain_len]
    x_grid = np.linspace(0.0, domain_len, N, endpoint=False)
    u0 = np.zeros((B, N), dtype=np.float64)
    for m in range(1, 6):
        a_m = rng.normal(0.0, 0.5 / m, size=(B, 1))
        b_m = rng.normal(0.0, 0.5 / m, size=(B, 1))
        u0 += a_m * np.cos(2.0 * np.pi * m * x_grid[None, :] / domain_len)
        u0 += b_m * np.sin(2.0 * np.pi * m * x_grid[None, :] / domain_len)
    v = np.fft.rfft(u0, axis=-1)
    v[:, 0] = 0.0  # zero mean

    def _nonlinear(v_hat: np.ndarray) -> np.ndarray:
        u_phys = np.fft.irfft(v_hat, n=N, axis=-1)
        return ik_half[None, :] * dealias[None, :] * np.fft.rfft(u_phys * u_phys, axis=-1)

    def _etdrk4_step(v_hat: np.ndarray, coeffs: tuple[np.ndarray, ...]) -> np.ndarray:
        E, E2, Q, f1, f2, f3 = coeffs
        Nv = _nonlinear(v_hat)
        a = E2 * v_hat + Q * Nv
        Na = _nonlinear(a)
        b = E2 * v_hat + Q * Na
        Nb = _nonlinear(b)
        c = E2 * a + Q * (2.0 * Nb - Nv)
        Nc = _nonlinear(c)
        v_next = E * v_hat + f1 * Nv + 2.0 * f2 * (Na + Nb) + f3 * Nc
        v_next[:, 0] = 0.0
        return v_next

    L_pre = k2[None, :] - nu_pre[:, None] * k4[None, :]
    L_post = k2[None, :] - nu_post[:, None] * k4[None, :]
    coeffs_pre = _etdrk4_coeffs(L_pre, dt_sim)
    coeffs_post = _etdrk4_coeffs(L_post, dt_sim)

    # Burn-in onto chaotic attractor under nu_pre
    for _ in range(int(n_burnin) * int(n_substeps)):
        v = _etdrk4_step(v, coeffs_pre)

    t_shock = int(shock_step) if shock_step is not None else (int(n_steps) // 2)
    scale_fft = 2.0 / float(N)

    modes = np.empty((B, int(n_steps) + 1, 2 * int(n_modes)), dtype=np.float32)

    def _extract_modes(v_hat: np.ndarray) -> np.ndarray:
        sub = v_hat[:, 1 : 1 + n_modes] * scale_fft
        return np.concatenate([np.real(sub), -np.imag(sub)], axis=-1) / KS_MODE_SCALE

    modes[:, 0, :] = _extract_modes(v).astype(np.float32)
    for t in range(int(n_steps)):
        c_cur = coeffs_post if t >= t_shock else coeffs_pre
        for _ in range(int(n_substeps)):
            v = _etdrk4_step(v, c_cur)
        modes[:, t + 1, :] = _extract_modes(v).astype(np.float32)

    if not np.isfinite(modes).all():
        raise RuntimeError("Non-finite values produced by Kuramoto-Sivashinsky ETDRK4 solver")
    return modes, nu_pre, nu_post


class KuramotoSivashinskyPDETask:
    """World 2: Spatiotemporal Chaos (1D Kuramoto-Sivashinsky PDE, ``d=16`` modes).

    - ``u_t + u u_x + u_{xx} + nu u_{xxxx} = 0`` on periodic ``[0, 22*pi]``, ``N=64``.
    - Top ``d=16`` real Fourier modes ``[cos_1..8, sin_1..8]``.
    - Per-episode ``nu ~ U[0.8, 1.4]`` with mid-episode shock ``nu -> nu' ~ U[0.6, 1.8]``
      at ``t = L // 2``.
    - Use ``pool_size=2048`` for fast training and ``pool_size=0`` for fresh held-out eval.
    """

    def __init__(
        self,
        *,
        N: int = 64,
        n_modes: int = 8,
        dt_sim: float = 0.05,
        n_substeps: int = 4,
        n_burnin: int = 120,
        pool_size: int = 0,
        pool_length: int = 64,
        pool_seed: int = 15201,
    ):
        self.N = int(N)
        self.n_modes = int(n_modes)
        self.input_dim: int = 2 * self.n_modes
        self.output_dim: int = 2 * self.n_modes
        self.dt_sim = float(dt_sim)
        self.n_substeps = int(n_substeps)
        self.n_burnin = int(n_burnin)
        self.pool_size = int(pool_size)
        self.pool_length = int(pool_length)
        self.pool_seed = int(pool_seed)

        self._pool: Tensor | None = None
        if self.pool_size > 0:
            # Generate pool in chunks with shock at pool_length // 2
            chunks: list[np.ndarray] = []
            chunk_bs = 256
            done = 0
            cid = 0
            while done < self.pool_size:
                cur_b = min(chunk_bs, self.pool_size - done)
                m, _, _ = integrate_ks_batch(
                    cur_b,
                    self.pool_length,
                    seed=self.pool_seed + cid * 997,
                    N=self.N,
                    n_modes=self.n_modes,
                    dt_sim=self.dt_sim,
                    n_substeps=self.n_substeps,
                    n_burnin=self.n_burnin,
                    shock_step=self.pool_length // 2,
                )
                chunks.append(m)
                done += cur_b
                cid += 1
            self._pool = torch.from_numpy(np.concatenate(chunks, axis=0))  # [P, L+1, 16]

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        if length < 2:
            raise ValueError(f"KuramotoSivashinskyPDETask requires length >= 2, got {length}")
        B = int(batch_size)
        L = int(length)

        if self._pool is not None and L <= self.pool_length:
            gen = torch.Generator().manual_seed(int(seed))
            idx = torch.randint(0, self._pool.shape[0], (B,), generator=gen)
            # Center window around the pool's shock at pool_length // 2 so the shock
            # lands at t = L // 2 inside the sampled window.
            shock_pool = self.pool_length // 2
            start = max(0, min(self.pool_length - L, shock_pool - L // 2))
            seq = self._pool[idx, start : start + L + 1, :]
            x = seq[:, :-1, :].clone()
            y = seq[:, 1:, :].clone()
        else:
            modes, _, _ = integrate_ks_batch(
                B,
                L,
                seed=int(seed),
                N=self.N,
                n_modes=self.n_modes,
                dt_sim=self.dt_sim,
                n_substeps=self.n_substeps,
                n_burnin=self.n_burnin,
                shock_step=L // 2,
            )
            seq = torch.from_numpy(modes)
            x = seq[:, :-1, :].clone()
            y = seq[:, 1:, :].clone()

        mask = torch.ones((B, L), dtype=torch.float32)
        return TaskBatch(inputs=x, targets=y, mask=mask, length=L)


# ---------------------------------------------------------------------------
# Streaming Classical Baselines for Worlds 1 & 2 (FF-RLS & Linear AR(4))
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_streaming_ff_rls(
    task: Any,
    lengths: Sequence[int],
    *,
    n_episodes: int = 128,
    lam: float = 0.92,
    init_cov: float = 10.0,
    ar_order: int = 2,
    eval_tag: str = "heldout_v1",
) -> dict[str, float]:
    """Online Forgetting-Factor RLS baseline for vector time-series tasks (Worlds 1 & 2).

    Fits a strictly causal per-episode online AR(``ar_order``) + bias predictor
    ``y_hat[t] = W_t @ [x[t], x[t-1], ..., 1]`` updated at every step ``t`` after
    observing ``y[t]``. Returns ``{f"L{L}_mse": ..., f"L{L}_mse_second_half": ...}``.
    """
    out: dict[str, float] = {}
    for L in lengths:
        L_int = int(L)
        seed = derive_seed(f"{eval_tag}::ff_rls::L{L_int}")
        batch = task.sample(n_episodes, L_int, seed=seed)
        x = batch.inputs.double()   # [B, L, D]
        y = batch.targets.double()  # [B, L, D]
        B, T, D = x.shape

        feat_dim = ar_order * D + 1
        W = torch.zeros((B, feat_dim, D), dtype=torch.float64)
        # Initialize identity persistence prior: y_hat[t] ~ x[t]
        W[:, :D, :] = torch.eye(D, dtype=torch.float64).unsqueeze(0)
        P = torch.eye(feat_dim, dtype=torch.float64).unsqueeze(0).expand(B, -1, -1).clone() * float(init_cov)
        eye_f = torch.eye(feat_dim, dtype=torch.float64).unsqueeze(0)

        mse_per_t = torch.zeros((B, T), dtype=torch.float64)
        for t in range(T):
            lags = []
            for k in range(ar_order):
                idx = max(0, t - k)
                lags.append(x[:, idx, :])
            lags.append(torch.ones((B, 1), dtype=torch.float64))
            phi = torch.cat(lags, dim=-1)  # [B, F]

            y_pred = torch.bmm(phi.unsqueeze(1), W).squeeze(1)  # [B, D]
            err = y[:, t, :] - y_pred
            mse_per_t[:, t] = (err * err).mean(dim=-1)

            # Online FF-RLS update (strictly causal: uses y[t] only after predicting y[t])
            P_phi = torch.bmm(P, phi.unsqueeze(-1)).squeeze(-1)  # [B, F]
            denom = float(lam) + (phi * P_phi).sum(dim=-1, keepdim=True)  # [B, 1]
            gain = P_phi / denom.clamp_min(1e-8)  # [B, F]
            W = W + torch.bmm(gain.unsqueeze(-1), err.unsqueeze(1))
            P = (P - torch.bmm(gain.unsqueeze(-1), P_phi.unsqueeze(1))) / float(lam)
            P = 0.5 * (P + P.transpose(-1, -2)) + 1e-6 * eye_f

        out[f"L{L_int}_mse"] = float(mse_per_t.mean().item())
        out[f"L{L_int}_mse_second_half"] = float(mse_per_t[:, T // 2 :].mean().item())
    return out


@torch.no_grad()
def evaluate_streaming_linear_ar(
    train_task: Any,
    eval_task: Any,
    lengths: Sequence[int],
    *,
    ar_order: int = 4,
    train_length: int = 16,
    n_train_episodes: int = 1024,
    n_eval_episodes: int = 128,
    ridge_alpha: float = 1e-3,
    eval_tag: str = "heldout_v1",
) -> dict[str, float]:
    """Global closed-form Ridge Linear AR(``ar_order``) baseline fitted on ``train_task``
    and evaluated zero-shot on ``eval_task``.
    """
    def _build_design(x: Tensor) -> Tensor:
        B, T, D = x.shape
        feats = []
        for k in range(ar_order):
            if k == 0:
                feats.append(x)
            else:
                pad = x[:, :1, :].expand(-1, k, -1)
                feats.append(torch.cat([pad, x[:, :-k, :]], dim=1))
        feats.append(torch.ones((B, T, 1), dtype=x.dtype))
        return torch.cat(feats, dim=-1)  # [B, T, ar_order*D + 1]

    tr_batch = train_task.sample(n_train_episodes, int(train_length), seed=derive_seed(f"{eval_tag}::ar_train"))
    X_tr = _build_design(tr_batch.inputs.double()).reshape(-1, ar_order * tr_batch.inputs.shape[-1] + 1)
    Y_tr = tr_batch.targets.double().reshape(-1, tr_batch.targets.shape[-1])
    F_dim = X_tr.shape[-1]
    A = X_tr.T @ X_tr + float(ridge_alpha) * torch.eye(F_dim, dtype=torch.float64)
    W = torch.linalg.solve(A, X_tr.T @ Y_tr)  # [F, D]

    out: dict[str, float] = {}
    for L in lengths:
        L_int = int(L)
        ev_batch = eval_task.sample(n_eval_episodes, L_int, seed=derive_seed(f"{eval_tag}::ar_eval::L{L_int}"))
        X_ev = _build_design(ev_batch.inputs.double())  # [B, L, F]
        Y_ev = ev_batch.targets.double()  # [B, L, D]
        Y_pred = X_ev @ W  # [B, L, D]
        mse_t = ((Y_ev - Y_pred) ** 2).mean(dim=-1)  # [B, L]
        out[f"L{L_int}_mse"] = float(mse_t.mean().item())
        out[f"L{L_int}_mse_second_half"] = float(mse_t[:, L_int // 2 :].mean().item())
    return out


# ---------------------------------------------------------------------------
# World 3: Contact-Rich Multi-Joint Robotics under Hidden Actuator Failure
# ---------------------------------------------------------------------------

def _uniform_f64(shape: tuple[int, ...], low: float, high: float, gen: torch.Generator) -> Tensor:
    return low + (high - low) * torch.rand(shape, generator=gen, dtype=torch.float64)


class ContactHopperFaultEnv:
    """World 3: Deterministic ``float64`` 2-Link Planar Contact Arm / Hopper
    with Sharp Unilateral Ground Contact & Hidden Mid-Episode Actuator Failure.

    State (``state_dim = 8``):
      ``[x, z, theta1, theta2, vx, vz, dtheta1, dtheta2]``
      where ``(theta1, theta2)`` are the two actuated joints and ``(x, z)`` is
      the end-effector / foot position ``(x_ee, z_base + z_ee)`` interacting with
      a unilateral ground plane at ``z = 0``.

    Control (``control_dim = 2``): ``u = [tau1, tau2]``.

    Two simultaneous structural challenges (True Split-Brain Double-Necessity):
      1. **Sharp unilateral contact & Coulomb friction (Tropical Discontinuity):**
         When ``z <= 0``, normal contact force ``F_n = max(0, -k_g * z - c_g * vz)``
         plus elastic-plastic normal impulse ``vz_after = -e * vz`` on impact
         (``z <= 0`` and ``vz < -0.15``), AND Coulomb tangential friction
         ``F_x = -mu * F_n * sign(vx)`` (piecewise-linear tropical jump at ``z=0``
         and ``vx=0``).
      2. **Hidden mid-episode actuator failure at ``t = 40`` (Nonlocal in Time):**
         Randomly chosen joint ``j in {0, 1}`` suddenly loses 50–70% torque
         (``u_eff[j] = alpha * u[j], alpha ~ U[0.30, 0.50]``) AND ground
         parameters ``(mu, e, k_g)`` shift simultaneously.
    """

    name: str = "contact_hopper_fault"
    dt_ctrl: float = 0.04
    n_substeps: int = 8
    T: int = 100
    t_shock: int = 40
    state_dim: int = 8
    control_dim: int = 2
    input_dim: int = 20
    output_dim: int = 2

    # Base mount height above ground plane z = 0 so end-effector crosses z = 0 cleanly (~10-18% stance)
    Z_BASE: float = 1.04

    # Fixed physical normalization constants (zero runtime leakage)
    OBS_SCALE: tuple[float, ...] = (1.5, 1.0, 1.0, 1.0, 1.0, 1.0, 4.0, 4.0, 4.0, 4.0)
    CMD_SCALE: tuple[float, ...] = (1.0, 1.0, 4.0, 4.0)
    TAU_SCALE: tuple[float, ...] = (60.0, 30.0)
    ERR_SCALE: tuple[float, ...] = (1.0, 1.0, 4.0, 4.0)

    # Computed-torque acceleration gains
    KP_CMD: tuple[float, float] = (30.0, 24.0)
    KD_CMD: tuple[float, float] = (10.0, 8.0)

    # Nominal PD gains (stable at 25 Hz, zero adaptation)
    KP_PD: tuple[float, float] = (24.0, 8.0)
    KD_PD: tuple[float, float] = (4.0, 1.2)

    U_MAX: float = 350.0

    NOMINAL_PARAMS: dict[str, float] = {
        "m1": 1.1,
        "m2": 1.0,
        "l1": 0.65,
        "l2": 0.65,
        "b1": 0.15,
        "b2": 0.15,
        "m_p": 0.0,
        "phi0": 0.0,
        "g": 9.81,
        "mu": 0.45,
        "e": 0.20,
        "k_g": 55.0,
        "c_g": 6.0,
    }

    def __init__(
        self,
        *,
        T: int = 100,
        t_shock: int = 40,
        dt_ctrl: float = 0.04,
        n_substeps: int = 8,
    ):
        self.T = int(T)
        self.t_shock = int(t_shock)
        self.dt_ctrl = float(dt_ctrl)
        self.n_substeps = int(n_substeps)
        self.dt_sim = self.dt_ctrl / float(self.n_substeps)

        self._obs_scale = torch.tensor(self.OBS_SCALE, dtype=torch.float64)
        self._cmd_scale = torch.tensor(self.CMD_SCALE, dtype=torch.float64)
        self._tau_scale = torch.tensor(self.TAU_SCALE, dtype=torch.float64)
        self._err_scale = torch.tensor(self.ERR_SCALE, dtype=torch.float64)
        self._kp_cmd = torch.tensor(self.KP_CMD, dtype=torch.float64)
        self._kd_cmd = torch.tensor(self.KD_CMD, dtype=torch.float64)
        self._kp_pd = torch.tensor(self.KP_PD, dtype=torch.float64)
        self._kd_pd = torch.tensor(self.KD_PD, dtype=torch.float64)

    def forward_kinematics(self, theta: Tensor, params: Mapping[str, Any]) -> tuple[Tensor, Tensor]:
        """Compute end-effector ``(x, z)`` from joint angles ``theta = [theta1, theta2]``."""
        l1 = params["l1"]
        l2 = params["l2"]
        th1 = theta[..., 0]
        th2 = theta[..., 1]
        x = l1 * torch.cos(th1) + l2 * torch.cos(th1 + th2)
        z = self.Z_BASE + l1 * torch.sin(th1) + l2 * torch.sin(th1 + th2)
        return x, z

    def jacobian(self, theta: Tensor, params: Mapping[str, Any]) -> Tensor:
        """2x2 end-effector Jacobian ``J = d(x, z)/d(theta1, theta2)`` of shape ``[B, 2, 2]``."""
        l1 = params["l1"]
        l2 = params["l2"]
        th1 = theta[:, 0]
        th2 = theta[:, 1]
        s1 = torch.sin(th1)
        c1 = torch.cos(th1)
        s12 = torch.sin(th1 + th2)
        c12 = torch.cos(th1 + th2)
        j00 = -l1 * s1 - l2 * s12
        j01 = -l2 * s12
        j10 = l1 * c1 + l2 * c12
        j11 = l2 * c12
        row0 = torch.stack([j00, j01], dim=-1)
        row1 = torch.stack([j10, j11], dim=-1)
        return torch.stack([row0, row1], dim=-2)

    def contact_forces(
        self,
        z: Tensor,
        vx: Tensor,
        vz: Tensor,
        params: Mapping[str, Any],
    ) -> tuple[Tensor, Tensor]:
        """Sharp unilateral ground contact normal force ``F_n >= 0`` and Coulomb friction ``F_x``.

        Literal tropical discontinuities at ``z = 0`` and ``vx = 0``:
          - ``F_n = max(0, -k_g * z - c_g * vz)`` when ``z <= 0`` else ``0``.
          - ``F_x = -mu * F_n * sign(vx)`` (with ``1e-3`` static deadzone to prevent float jitter).
        """
        in_contact = z <= 0.0
        fn_raw = (-params["k_g"] * z - params["c_g"] * vz).clamp_min(0.0)
        f_n = torch.where(in_contact, fn_raw, torch.zeros_like(z))
        # Sharp piecewise-linear (tropical) Coulomb friction: exact sign(vx) outside 0.05 m/s ramp
        sign_vx = torch.clamp(vx / 0.05, -1.0, 1.0)
        f_x = -params["mu"] * f_n * sign_vx
        return f_x, f_n

    def _pack_state(self, theta: Tensor, dtheta: Tensor, params: Mapping[str, Any]) -> Tensor:
        x, z = self.forward_kinematics(theta, params)
        J = self.jacobian(theta, params)
        v_ee = torch.bmm(J, dtheta.unsqueeze(-1)).squeeze(-1)
        return torch.cat([x.unsqueeze(-1), z.unsqueeze(-1), theta, v_ee, dtheta], dim=-1)

    def sample_episodes(self, batch_size: int, seed: int) -> dict[str, Tensor]:
        """Sample ``batch_size`` randomized episodes with hidden mid-episode actuator failure
        at ``t = self.t_shock`` and periodic ground-contacting reference trajectories.
        """
        gen = torch.Generator().manual_seed(int(seed))
        B = int(batch_size)

        m1 = _uniform_f64((B,), 0.8, 1.4, gen)
        m2 = _uniform_f64((B,), 0.7, 1.3, gen)
        l1 = _uniform_f64((B,), 0.55, 0.65, gen)
        l2 = _uniform_f64((B,), 0.55, 0.65, gen)
        b1 = _uniform_f64((B,), 0.08, 0.25, gen)
        b2 = _uniform_f64((B,), 0.08, 0.25, gen)

        # Pre-shock contact params
        mu_pre = _uniform_f64((B,), 0.30, 0.60, gen)
        e_pre = _uniform_f64((B,), 0.08, 0.20, gen)
        kg_pre = _uniform_f64((B,), 40.0, 75.0, gen)
        cg_pre = _uniform_f64((B,), 4.0, 8.0, gen)

        # Post-shock contact shift
        mu_post = _uniform_f64((B,), 0.85, 1.45, gen)
        e_post = _uniform_f64((B,), 0.25, 0.45, gen)
        kg_post = _uniform_f64((B,), 65.0, 105.0, gen)
        cg_post = _uniform_f64((B,), 7.0, 12.0, gen)

        # Hidden actuator fault at t = t_shock: random joint j in {0, 1} loses 50-70% torque
        fault_joint = torch.randint(0, 2, (B,), generator=gen, dtype=torch.long)
        fault_alpha = _uniform_f64((B,), 0.30, 0.50, gen)
        alpha_pre = torch.ones((B, 2), dtype=torch.float64)
        alpha_post = torch.ones((B, 2), dtype=torch.float64)
        alpha_post[torch.arange(B), fault_joint] = fault_alpha

        t_shock = torch.full((B,), self.t_shock, dtype=torch.long)

        # Periodic hopping / ground-scraping reference trajectory centered so
        # end-effector crosses z = 0 multiple times per episode with nonzero vx.
        f1 = _uniform_f64((B, 1), 0.30, 0.48, gen)
        f2 = _uniform_f64((B, 1), 0.38, 0.58, gen)
        w1 = 2.0 * math.pi * f1
        w2 = 2.0 * math.pi * f2
        a1 = _uniform_f64((B, 1), 0.24, 0.36, gen)
        a2 = _uniform_f64((B, 1), 0.30, 0.48, gen)
        p1 = _uniform_f64((B, 1), -math.pi, math.pi, gen)
        p2 = _uniform_f64((B, 1), -math.pi, math.pi, gen)
        c1 = _uniform_f64((B, 1), -1.18, -0.92, gen)
        c2 = _uniform_f64((B, 1), 0.45, 0.85, gen)

        t = (torch.arange(self.T + 1, dtype=torch.float64) * self.dt_ctrl).unsqueeze(0)
        arg1 = w1 * t + p1
        arg2 = w2 * t + p2

        th1_des = a1 * torch.sin(arg1) + c1
        th2_des = a2 * torch.sin(arg2) + c2
        dth1_des = a1 * w1 * torch.cos(arg1)
        dth2_des = a2 * w2 * torch.cos(arg2)
        ddth1_des = -a1 * (w1 ** 2) * torch.sin(arg1)
        ddth2_des = -a2 * (w2 ** 2) * torch.sin(arg2)

        q_des = torch.stack([th1_des, th2_des], dim=-1)      # [B, T+1, 2]
        dq_des = torch.stack([dth1_des, dth2_des], dim=-1)   # [B, T+1, 2]
        ddq_des = torch.stack([ddth1_des, ddth2_des], dim=-1)

        ep: dict[str, Tensor] = {
            "m1": m1,
            "m2": m2,
            "l1": l1,
            "l2": l2,
            "b1": b1,
            "b2": b2,
            "m_p": torch.zeros(B, dtype=torch.float64),
            "phi0": torch.zeros(B, dtype=torch.float64),
            "g": torch.full((B,), 9.81, dtype=torch.float64),
            "mu_pre": mu_pre,
            "mu_post": mu_post,
            "e_pre": e_pre,
            "e_post": e_post,
            "kg_pre": kg_pre,
            "kg_post": kg_post,
            "cg_pre": cg_pre,
            "cg_post": cg_post,
            "alpha_pre": alpha_pre,
            "alpha_post": alpha_post,
            "fault_joint": fault_joint,
            "fault_alpha": fault_alpha,
            "t_shock": t_shock,
            "q_des": q_des,
            "dq_des": dq_des,
            "ddq_des": ddq_des,
        }
        p0 = self.params_at_step(ep, 0)
        ep["init_state"] = self._pack_state(q_des[:, 0, :], dq_des[:, 0, :], p0)
        return ep

    def params_at_step(self, ep: Mapping[str, Tensor], step: int) -> dict[str, Tensor]:
        shocked = step >= ep["t_shock"]  # [B] bool
        s2 = shocked.unsqueeze(-1)
        return {
            "m1": ep["m1"],
            "m2": ep["m2"],
            "l1": ep["l1"],
            "l2": ep["l2"],
            "b1": ep["b1"],
            "b2": ep["b2"],
            "m_p": ep["m_p"],
            "phi0": ep["phi0"],
            "g": ep["g"],
            "mu": torch.where(shocked, ep["mu_post"], ep["mu_pre"]),
            "e": torch.where(shocked, ep["e_post"], ep["e_pre"]),
            "k_g": torch.where(shocked, ep["kg_post"], ep["kg_pre"]),
            "c_g": torch.where(shocked, ep["cg_post"], ep["cg_pre"]),
            "alpha": torch.where(s2, ep["alpha_post"], ep["alpha_pre"]),
        }

    def ref_at_step(self, ep: Mapping[str, Tensor], step: int) -> dict[str, Tensor]:
        return {
            "q_des": ep["q_des"][:, step, :],
            "dq_des": ep["dq_des"][:, step, :],
            "ddq_des": ep["ddq_des"][:, step, :],
        }

    def compute_ddq_cmd(self, state: Tensor, ref: Mapping[str, Tensor]) -> Tensor:
        theta = state[:, 2:4]
        dtheta = state[:, 6:8]
        return ref["ddq_des"] + self._kp_cmd * (ref["q_des"] - theta) + self._kd_cmd * (ref["dq_des"] - dtheta)

    def _contact_torque(self, theta: Tensor, dtheta: Tensor, params: Mapping[str, Any]) -> Tensor:
        _, z = self.forward_kinematics(theta, params)
        J = self.jacobian(theta, params)
        v_ee = torch.bmm(J, dtheta.unsqueeze(-1)).squeeze(-1)
        f_x, f_n = self.contact_forces(z, v_ee[:, 0], v_ee[:, 1], params)
        f_vec = torch.stack([f_x, f_n], dim=-1)  # [B, 2]
        return torch.bmm(J.transpose(-1, -2), f_vec.unsqueeze(-1)).squeeze(-1)  # [B, 2]

    def oracle_control(
        self,
        state: Tensor,
        ref: Mapping[str, Tensor],
        params: Mapping[str, Any],
    ) -> Tensor:
        """Exact analytical inverse-dynamics + contact-cancellation + fault-inversion oracle."""
        theta = state[:, 2:4]
        dtheta = state[:, 6:8]
        ddq_cmd = self.compute_ddq_cmd(state, ref)
        tau_dyn = planar_arm_inverse_torque(theta, dtheta, ddq_cmd, params)
        assert isinstance(tau_dyn, Tensor)
        tau_c = self._contact_torque(theta, dtheta, params)
        tau_eff_needed = tau_dyn - tau_c
        u_cmd = tau_eff_needed / params["alpha"].clamp_min(0.1)
        return u_cmd.clamp(-self.U_MAX, self.U_MAX)

    def nominal_control(self, state: Tensor, ref: Mapping[str, Tensor]) -> Tensor:
        """Parameter-free nominal PD + nominal gravity baseline (zero adaptation, no contact/fault awareness)."""
        theta = state[:, 2:4]
        dtheta = state[:, 6:8]
        tau_pd = self._kp_pd * (ref["q_des"] - theta) + self._kd_pd * (ref["dq_des"] - dtheta)
        zeros = torch.zeros_like(theta)
        tau_g = planar_arm_inverse_torque(theta, zeros, zeros, self.NOMINAL_PARAMS)
        assert isinstance(tau_g, Tensor)
        return (tau_pd + tau_g).clamp(-self.U_MAX, self.U_MAX)

    def clamp_control(self, u: Tensor, params: Mapping[str, Tensor] | None = None) -> Tensor:
        return u.clamp(-self.U_MAX, self.U_MAX)

    def step(
        self,
        state: Tensor,
        u: Tensor,
        ep: Mapping[str, Tensor],
        step_idx: int,
    ) -> Tensor:
        """Advance batched state by ``dt_ctrl`` using ``n_substeps`` ``float64`` RK4 substeps
        with unilateral ground contact force, Coulomb friction, and elastic-plastic normal impulse.
        """
        params = self.params_at_step(ep, step_idx)
        u_clamped = self.clamp_control(u, params)
        tau_eff = params["alpha"] * u_clamped

        theta = state[:, 2:4]
        dtheta = state[:, 6:8]
        dt = self.dt_sim

        def _accel(th: Tensor, dth: Tensor) -> Tensor:
            tau_c = self._contact_torque(th, dth, params)
            a = planar_arm_forward_accel(th, dth, tau_eff + tau_c, params)
            assert isinstance(a, Tensor)
            return a

        _, z_start = self.forward_kinematics(theta, params)
        for _ in range(self.n_substeps):
            a1 = _accel(theta, dtheta)
            th2 = theta + 0.5 * dt * dtheta
            dth2 = dtheta + 0.5 * dt * a1
            a2 = _accel(th2, dth2)
            th3 = theta + 0.5 * dt * dth2
            dth3 = dtheta + 0.5 * dt * a2
            a3 = _accel(th3, dth3)
            th4 = theta + dt * dth3
            dth4 = dtheta + dt * a3
            a4 = _accel(th4, dth4)

            theta = theta + (dt / 6.0) * (dtheta + 2.0 * dth2 + 2.0 * dth3 + dth4)
            dtheta = dtheta + (dt / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4)

        # Elastic-plastic unilateral normal impulse at step boundary on hard ground touchdown
        _, z_now = self.forward_kinematics(theta, params)
        J = self.jacobian(theta, params)
        v_ee = torch.bmm(J, dtheta.unsqueeze(-1)).squeeze(-1)
        impact = (z_start >= 0.0) & (z_now < 0.0) & (v_ee[:, 1] < -0.35)
        if impact.any():
            jz = J[:, 1, :]  # [B, 2]
            jz_norm2 = (jz * jz).sum(dim=-1, keepdim=True) + 0.20
            dvz = -(1.0 + params["e"]) * v_ee[:, 1] * 0.5
            ddth = ((dvz.unsqueeze(-1) / jz_norm2) * jz).clamp(-3.0, 3.0)
            dtheta = torch.where(impact.unsqueeze(-1), dtheta + ddth, dtheta)

        return self._pack_state(theta, dtheta, params)

    def tracking_error(self, state: Tensor, ref: Mapping[str, Tensor], ep: Mapping[str, Tensor]) -> Tensor:
        """Cartesian end-effector tracking error ``||ee_act - ee_des||_2`` (meters)."""
        ee_act = state[:, :2]
        x_des, z_des = self.forward_kinematics(ref["q_des"], ep)
        ee_des = torch.stack([x_des, z_des], dim=-1)
        return torch.linalg.norm(ee_act - ee_des, dim=-1)

    def check_crash(self, state: Tensor, ref: Mapping[str, Tensor]) -> Tensor:
        non_finite = ~torch.isfinite(state).all(dim=-1)
        vel_blow = (state[:, 6:8].abs() > 35.0).any(dim=-1)
        pos_blow = torch.linalg.norm(state[:, 2:4] - ref["q_des"], dim=-1) > 4.5
        return non_finite | vel_blow | pos_blow

    def error_vector(self, state: Tensor, ref: Mapping[str, Tensor]) -> Tensor:
        return torch.cat([ref["q_des"] - state[:, 2:4], ref["dq_des"] - state[:, 6:8]], dim=-1)

    def encode_token(
        self,
        state: Tensor,
        ref: Mapping[str, Tensor],
        prev_u: Tensor,
        prev_err_vec: Tensor,
    ) -> Tensor:
        """Strictly causal normalized token ``[B, 20]`` in ``float32``."""
        x, z = state[:, 0], state[:, 1]
        th = state[:, 2:4]
        vx, vz = state[:, 4], state[:, 5]
        dth = state[:, 6:8]

        obs = torch.stack(
            [
                x, z,
                torch.cos(th[:, 0]), torch.sin(th[:, 0]),
                torch.cos(th[:, 1]), torch.sin(th[:, 1]),
                vx, vz, dth[:, 0], dth[:, 1],
            ],
            dim=-1,
        ) / self._obs_scale  # [B, 10]
        cmd = torch.cat([ref["q_des"] - th, ref["dq_des"] - dth], dim=-1) / self._cmd_scale  # [B, 4]
        pu = prev_u / self._tau_scale  # [B, 2]
        pe = prev_err_vec / self._err_scale  # [B, 4]
        return torch.cat([obs, cmd, pu, pe], dim=-1).to(dtype=torch.float32)

    def normalize_delta_u(self, delta_u: Tensor) -> Tensor:
        return (delta_u / self._tau_scale).to(dtype=torch.float32)

    def denormalize_delta_u(self, delta_u_norm: Tensor) -> Tensor:
        return delta_u_norm.to(dtype=torch.float64) * self._tau_scale

    def rls_regressor(self, state: Tensor, ddq: Tensor) -> Tensor:
        """Nonlinear 2-link + contact indicator regressor basis ``[B, 10]`` for FF-RLS."""
        z = state[:, 1]
        th1, th2 = state[:, 2], state[:, 3]
        vx, vz = state[:, 4], state[:, 5]
        dth1, dth2 = state[:, 6], state[:, 7]
        dd1, dd2 = ddq[:, 0], ddq[:, 1]
        c2 = torch.cos(th2)
        s2 = torch.sin(th2)
        pen = (-z).clamp_min(0.0)
        in_c = (z <= 0.0).to(dtype=torch.float64)
        fric = in_c * pen * torch.clamp(vx / 1e-3, -1.0, 1.0)
        return torch.stack(
            [
                dd1 / 10.0,
                dd2 / 10.0,
                (c2 * (2.0 * dd1 + dd2) - s2 * (2.0 * dth1 * dth2 + dth2 * dth2)) / 10.0,
                torch.cos(th1),
                torch.cos(th1 + th2),
                dth1 / 4.0,
                dth2 / 4.0,
                pen * 10.0,
                in_c * vz.clamp_max(0.0),
                fric * 10.0,
            ],
            dim=-1,
        )


# ---------------------------------------------------------------------------
# World 3 Controllers: Oracle, Nominal, FF-RLS (0.92), Scratch Transformer, Wrapper
# ---------------------------------------------------------------------------

class OracleContactController:
    """Exact post-shock inverse-dynamics + contact + actuator-fault oracle (upper bound)."""

    def reset(self, batch_size: int) -> None:
        pass

    def act(
        self,
        state: Tensor,
        ref: Mapping[str, Tensor],
        env: ContactHopperFaultEnv,
        *,
        step_idx: int,
        ep: Mapping[str, Tensor] | None = None,
    ) -> Tensor:
        assert ep is not None
        params = env.params_at_step(ep, step_idx)
        return env.oracle_control(state, ref, params)


class NominalContactController:
    """Parameter-free nominal PD + gravity controller (zero adaptation)."""

    def reset(self, batch_size: int) -> None:
        pass

    def act(
        self,
        state: Tensor,
        ref: Mapping[str, Tensor],
        env: ContactHopperFaultEnv,
        *,
        step_idx: int,
        ep: Mapping[str, Tensor] | None = None,
    ) -> Tensor:
        return env.nominal_control(state, ref)


class OnlineFFRLSController:
    """Adaptive Forgetting-Factor RLS controller (``lam=0.92``) with innovation reset
    for ``ContactHopperFaultEnv``.
    """

    def __init__(
        self,
        lam: float = 0.92,
        init_cov: float = 4.0,
        reset_threshold: float = 4.0,
        reset_cov: float = 15.0,
        reset_cooldown: int = 5,
    ):
        self.lam = float(lam)
        self.init_cov = float(init_cov)
        self.reset_threshold = float(reset_threshold)
        self.reset_cov = float(reset_cov)
        self.reset_cooldown = int(reset_cooldown)
        self._W: Tensor | None = None
        self._P: Tensor | None = None
        self._prev_state: Tensor | None = None
        self._prev_u: Tensor | None = None
        self._cooldown: Tensor | None = None

    def reset(self, batch_size: int) -> None:
        F_dim = 10
        self._W = torch.zeros((batch_size, F_dim, 2), dtype=torch.float64)
        self._P = torch.eye(F_dim, dtype=torch.float64).unsqueeze(0).expand(batch_size, -1, -1).clone() * self.init_cov
        self._prev_state = None
        self._prev_u = None
        self._cooldown = torch.zeros(batch_size, dtype=torch.long)

    @torch.no_grad()
    def act(
        self,
        state: Tensor,
        ref: Mapping[str, Tensor],
        env: ContactHopperFaultEnv,
        *,
        step_idx: int,
        ep: Mapping[str, Tensor] | None = None,
    ) -> Tensor:
        B = state.shape[0]
        if self._W is None or self._W.shape[0] != B:
            self.reset(B)
        assert self._W is not None and self._P is not None and self._cooldown is not None

        if self._prev_state is not None and self._prev_u is not None:
            ddq_obs = (state[:, 6:8] - self._prev_state[:, 6:8]) / env.dt_ctrl
            phi = env.rls_regressor(self._prev_state, ddq_obs)  # [B, 10]
            tau_prior = planar_arm_inverse_torque(
                self._prev_state[:, 2:4], self._prev_state[:, 6:8], ddq_obs, env.NOMINAL_PARAMS
            )
            assert isinstance(tau_prior, Tensor)
            y_res = self._prev_u - tau_prior  # [B, 2]

            pred = torch.bmm(phi.unsqueeze(1), self._W).squeeze(1)
            innov = y_res - pred  # [B, 2]

            # Innovation-triggered covariance reset for sudden actuator faults
            P_phi = torch.bmm(self._P, phi.unsqueeze(-1)).squeeze(-1)
            s_val = (self.lam + (phi * P_phi).sum(dim=-1)).clamp_min(1e-6)
            norm_innov = torch.linalg.norm(innov, dim=-1) / (torch.sqrt(s_val) * 15.0)
            do_reset = (norm_innov > self.reset_threshold) & (self._cooldown <= 0)
            if do_reset.any():
                eye_f = torch.eye(phi.shape[-1], dtype=torch.float64).unsqueeze(0)
                self._P = torch.where(do_reset.view(B, 1, 1), eye_f * self.reset_cov, self._P)
                self._cooldown = torch.where(do_reset, torch.full_like(self._cooldown, self.reset_cooldown), self._cooldown)
                P_phi = torch.bmm(self._P, phi.unsqueeze(-1)).squeeze(-1)
                s_val = (self.lam + (phi * P_phi).sum(dim=-1)).clamp_min(1e-6)
            self._cooldown = (self._cooldown - 1).clamp_min(0)

            gain = P_phi / s_val.unsqueeze(-1)
            self._W = self._W + torch.bmm(gain.unsqueeze(-1), innov.unsqueeze(1))
            self._P = (self._P - torch.bmm(gain.unsqueeze(-1), P_phi.unsqueeze(1))) / self.lam
            eye_f = torch.eye(phi.shape[-1], dtype=torch.float64).unsqueeze(0)
            self._P = 0.5 * (self._P + self._P.transpose(-1, -2)) + 1e-6 * eye_f

        ddq_cmd = env.compute_ddq_cmd(state, ref)
        tau_prior_cur = planar_arm_inverse_torque(state[:, 2:4], state[:, 6:8], ddq_cmd, env.NOMINAL_PARAMS)
        assert isinstance(tau_prior_cur, Tensor)
        phi_cur = env.rls_regressor(state, ddq_cmd)
        res_cur = torch.bmm(phi_cur.unsqueeze(1), self._W).squeeze(1)
        u_hat = env.clamp_control(tau_prior_cur + res_cur)

        self._prev_state = state.detach().clone()
        self._prev_u = u_hat.detach().clone()
        return u_hat


class ScratchTransformerController(nn.Module):
    """From-scratch trainable ``RoPETransformer`` baseline (~6M params by default)
    compatible with both ``train_transfer`` (Worlds 1 & 2) and ``train_contact_dagger`` (World 3).
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        hidden_dim: int = 320,
        num_layers: int = 6,
        n_heads: int = 8,
        intermediate_dim: int = 864,
        loss_kind: str = "mse",
        init_seed: int = 42,
    ):
        super().__init__()
        backbone = RoPETransformer(
            hidden_dim=int(hidden_dim),
            num_layers=int(num_layers),
            n_heads=int(n_heads),
            intermediate_dim=int(intermediate_dim),
            freeze=False,
            init_seed=int(init_seed),
        )
        self.model = LinearTransferModel(
            backbone=backbone,
            input_dim=int(input_dim),
            output_dim=int(output_dim),
            loss_kind=loss_kind,
            init_seed=int(init_seed),
            pre_readout_rmsnorm=True,
        )
        self.backbone = self.model.backbone
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.loss_kind = str(loss_kind)

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def frozen_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if not p.requires_grad)

    def predict(self, batch: TaskBatch, position_ids: Tensor | None = None) -> Tensor:
        return _predict_sequence(self.model, batch.inputs, position_ids=position_ids)

    def forward(
        self,
        batch: TaskBatch,
        position_ids: Tensor | None = None,
        return_per_pos: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        return self.model(batch, position_ids=position_ids, return_per_pos=return_per_pos)


def _predict_sequence(
    model: nn.Module,
    x: Tensor,
    position_ids: Tensor | None = None,
) -> Tensor:
    """Unified raw sequence prediction ``[B, W, out_dim]`` supporting
    ``SplitBrainDomainGraftModel``, ``LinearTransferModel``, ``ScratchTransformerController``,
    and ``LoopedFrozenControllerModel``.
    """
    if hasattr(model, "predict") and callable(getattr(model, "predict")):
        B, T = x.shape[:2]
        out_dim = int(getattr(model, "output_dim"))
        dummy = TaskBatch(
            inputs=x,
            targets=torch.zeros((B, T, out_dim), device=x.device, dtype=torch.float32),
            mask=torch.ones((B, T), device=x.device, dtype=torch.float32),
            length=T,
        )
        return model.predict(dummy, position_ids=position_ids)

    h = model.input_enc(x.float()).float()
    proj_in = getattr(model, "proj_in", None)
    if proj_in is not None:
        h = h @ proj_in.float()
    stats_matcher = getattr(model, "stats_matcher", None)
    if stats_matcher is not None:
        h = stats_matcher(h)
    h = model.backbone(h, position_ids=position_ids).float()
    proj_out = getattr(model, "proj_out", None)
    if proj_out is not None:
        h = h @ proj_out.float()
    if getattr(model, "pre_readout_rmsnorm", False):
        h = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    return model.decoder(h).float()


class ContactControllerWrapper:
    """Wraps any sequence model (``SplitBrainDomainGraftModel``, ``LinearTransferModel``,
    or ``ScratchTransformerController``) for closed-loop execution on ``ContactHopperFaultEnv``
    with a strictly causal rolling window ``W = 32``.
    """

    def __init__(
        self,
        model: nn.Module,
        env: ContactHopperFaultEnv,
        *,
        device: torch.device | str = "cpu",
        context_len: int = 32,
    ):
        self.model = model
        self.env = env
        self.device = torch.device(device)
        self.context_len = int(context_len)
        self._token_buf: list[Tensor] = []
        self._prev_u: Tensor | None = None
        self._prev_err: Tensor | None = None

    def reset(self, batch_size: int) -> None:
        self._token_buf = []
        self._prev_u = torch.zeros((batch_size, self.env.control_dim), dtype=torch.float64)
        self._prev_err = torch.zeros((batch_size, 4), dtype=torch.float64)

    @torch.no_grad()
    def act(
        self,
        state: Tensor,
        ref: Mapping[str, Tensor],
        env: ContactHopperFaultEnv,
        *,
        step_idx: int,
        ep: Mapping[str, Tensor] | None = None,
    ) -> Tensor:
        B = state.shape[0]
        if self._prev_u is None or self._prev_u.shape[0] != B:
            self.reset(B)
        assert self._prev_u is not None and self._prev_err is not None

        tok = env.encode_token(state, ref, self._prev_u, self._prev_err)
        self._token_buf.append(tok)
        if len(self._token_buf) > self.context_len:
            self._token_buf.pop(0)

        ctx = torch.stack(self._token_buf, dim=1).to(self.device)
        was_training = self.model.training
        self.model.eval()
        try:
            preds = _predict_sequence(self.model, ctx)
        finally:
            if was_training:
                self.model.train()

        delta_u_norm = preds[:, -1, :].detach().cpu()
        delta_u = env.denormalize_delta_u(delta_u_norm)
        u_pd = env.nominal_control(state, ref)
        u_applied = env.clamp_control(u_pd + delta_u)

        self._prev_u = u_applied.detach().clone()
        self._prev_err = env.error_vector(state, ref).detach().clone()
        return u_applied


@torch.no_grad()
def _collect_contact_dagger_rollout(
    model: nn.Module | None,
    env: ContactHopperFaultEnv,
    *,
    n_episodes: int,
    beta: float,
    noise_std: float,
    seed: int,
    device: torch.device,
    context_len: int = 32,
) -> tuple[Tensor, Tensor, Tensor, float]:
    ep = env.sample_episodes(n_episodes, seed=seed)
    gen = torch.Generator().manual_seed(int(seed) + 10007)
    B = int(n_episodes)
    T = env.T

    state = ep["init_state"].clone()
    crashed = torch.zeros(B, dtype=torch.bool)
    prev_u = torch.zeros((B, env.control_dim), dtype=torch.float64)
    prev_err = torch.zeros((B, 4), dtype=torch.float64)

    tokens_seq = torch.zeros((B, T, env.input_dim), dtype=torch.float32)
    targets_seq = torch.zeros((B, T, env.output_dim), dtype=torch.float32)
    valid_seq = torch.zeros((B, T), dtype=torch.float32)

    wrapper: ContactControllerWrapper | None = None
    if model is not None and beta < 1.0:
        wrapper = ContactControllerWrapper(model, env, device=device, context_len=context_len)
        wrapper.reset(B)

    tau_scale = env._tau_scale
    for t in range(T):
        ref = env.ref_at_step(ep, t)
        params = env.params_at_step(ep, t)

        tok = env.encode_token(state, ref, prev_u, prev_err)
        u_oracle = env.oracle_control(state, ref, params)
        u_pd = env.nominal_control(state, ref)
        target_norm = env.normalize_delta_u(u_oracle - u_pd)

        alive = ~crashed
        tokens_seq[:, t, :] = tok
        targets_seq[:, t, :] = target_norm
        valid_seq[:, t] = alive.to(dtype=torch.float32)

        if wrapper is not None:
            u_model = wrapper.act(state, ref, env, step_idx=t, ep=ep)
            u_applied = beta * u_oracle + (1.0 - beta) * u_model
        else:
            u_applied = u_oracle

        if noise_std > 0.0:
            eps = torch.randn((B, env.control_dim), generator=gen, dtype=torch.float64) * (noise_std * tau_scale)
            u_applied = u_applied + eps

        u_applied = env.clamp_control(u_applied, params)
        if wrapper is not None:
            wrapper._prev_u = u_applied.detach().clone()

        next_state = env.step(state, u_applied, ep, t)
        next_ref = env.ref_at_step(ep, min(t + 1, T))
        crashed = crashed | env.check_crash(next_state, next_ref)

        cur_err = env.error_vector(state, ref)
        state = torch.where(crashed.unsqueeze(-1), state, next_state)
        prev_u = torch.where(crashed.unsqueeze(-1), prev_u, u_applied)
        prev_err = torch.where(crashed.unsqueeze(-1), prev_err, cur_err)

    return tokens_seq, targets_seq, valid_seq, float(crashed.float().mean().item())


def train_contact_dagger(
    model: nn.Module,
    env: ContactHopperFaultEnv,
    *,
    device: torch.device | str,
    n_rounds: int = 4,
    init_steps: int = 1200,
    dagger_steps: int = 400,
    batch_size: int = 32,
    n_rollout_eps: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
    verbose: bool = True,
    context_len: int = 32,
    init_noise_std: float = 0.08,
    grad_clip: float = 1.0,
) -> dict[str, Any]:
    """On-policy computed-torque DAgger trainer for ``ContactHopperFaultEnv``."""
    dev = torch.device(device)
    model.to(dev)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("Model has no trainable parameters")

    total_steps = int(init_steps) + int(n_rounds) * int(dagger_steps)
    optimizer = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=1e-4)
    gen = torch.Generator().manual_seed(int(seed))

    buf_tokens: list[Tensor] = []
    buf_targets: list[Tensor] = []
    buf_valid: list[Tensor] = []
    round_logs: list[dict[str, Any]] = []
    global_step = 0
    K = min(int(context_len), env.T)

    def _set_lr(step: int) -> None:
        progress = min(max(step / max(1, total_steps), 0.0), 1.0)
        cur_lr = float(lr) * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

    def _train_steps(n_steps: int) -> tuple[float, float]:
        nonlocal global_step
        all_tok = torch.cat(buf_tokens, dim=0)
        all_tgt = torch.cat(buf_targets, dim=0)
        all_val = torch.cat(buf_valid, dim=0)
        N, T_len = all_tok.shape[0], all_tok.shape[1]
        max_start = max(0, T_len - K)

        model.train()
        start_loss = float("nan")
        end_loss = float("nan")
        for s in range(n_steps):
            _set_lr(global_step)
            ep_idx = torch.randint(0, N, (batch_size,), generator=gen)
            if max_start > 0:
                starts = torch.randint(0, max_start + 1, (batch_size,), generator=gen)
                t_grid = starts.unsqueeze(1) + torch.arange(K).unsqueeze(0)
                b_grid = ep_idx.unsqueeze(1).expand(-1, K)
                x_win = all_tok[b_grid, t_grid].to(dev)
                y_win = all_tgt[b_grid, t_grid].to(dev)
                m_win = all_val[b_grid, t_grid].to(dev)
            else:
                x_win = all_tok[ep_idx].to(dev)
                y_win = all_tgt[ep_idx].to(dev)
                m_win = all_val[ep_idx].to(dev)

            batch = TaskBatch(inputs=x_win, targets=y_win, mask=m_win, length=K)
            optimizer.zero_grad(set_to_none=True)
            loss, _ = model(batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite DAgger loss at step {global_step}: {loss.item()}")
            loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
            optimizer.step()

            lv = float(loss.item())
            if s == 0:
                start_loss = lv
            end_loss = lv
            global_step += 1

        return start_loss, end_loss

    # Round 0: noisy oracle warm-start
    tok0, tgt0, val0, cr0 = _collect_contact_dagger_rollout(
        None,
        env,
        n_episodes=n_rollout_eps,
        beta=1.0,
        noise_std=init_noise_std,
        seed=seed + 1000,
        device=dev,
        context_len=K,
    )
    buf_tokens.append(tok0)
    buf_targets.append(tgt0)
    buf_valid.append(val0)
    s0, e0 = _train_steps(init_steps)
    round_logs.append(
        {"round": 0, "beta": 1.0, "start_loss": s0, "end_loss": e0, "rollout_crash_rate": cr0}
    )
    if verbose:
        print(f"[ContactDAgger r=0] beta=1.00 loss={s0:.4f}->{e0:.4f} crash={cr0:.3f}", flush=True)

    for r in range(1, n_rounds + 1):
        beta = 0.0 if n_rounds == 1 else 0.5 * (1.0 - (r - 1) / (n_rounds - 1))
        tok_r, tgt_r, val_r, cr_r = _collect_contact_dagger_rollout(
            model,
            env,
            n_episodes=n_rollout_eps,
            beta=beta,
            noise_std=0.0,
            seed=seed + 1000 + r * 997,
            device=dev,
            context_len=K,
        )
        buf_tokens.append(tok_r)
        buf_targets.append(tgt_r)
        buf_valid.append(val_r)
        sr, er = _train_steps(dagger_steps)
        round_logs.append(
            {"round": r, "beta": float(beta), "start_loss": sr, "end_loss": er, "rollout_crash_rate": cr_r}
        )
        if verbose:
            print(f"[ContactDAgger r={r}] beta={beta:.2f} loss={sr:.4f}->{er:.4f} crash={cr_r:.3f}", flush=True)

    model.eval()
    return {
        "round_losses": round_logs,
        "initial_loss": round_logs[0]["start_loss"],
        "final_loss": round_logs[-1]["end_loss"],
        "total_steps": global_step,
        "n_buffer_episodes": sum(t.shape[0] for t in buf_tokens),
    }


@torch.no_grad()
def evaluate_contact_controller(
    controller: Any,
    env: ContactHopperFaultEnv,
    *,
    n_episodes: int = 64,
    seed: int = 15901,
    settle_thresh: float = 0.12,
) -> dict[str, float]:
    """Evaluate closed-loop controller on ``n_episodes`` shock episodes of ``ContactHopperFaultEnv``."""
    ep = env.sample_episodes(n_episodes, seed=seed)
    B = int(n_episodes)
    T = env.T
    if hasattr(controller, "reset"):
        controller.reset(B)

    state = ep["init_state"].clone()
    crashed = torch.zeros(B, dtype=torch.bool)
    err_hist = torch.zeros((B, T), dtype=torch.float64)
    u_hist = torch.zeros((B, T, env.control_dim), dtype=torch.float64)
    u_oracle_hist = torch.zeros((B, T, env.control_dim), dtype=torch.float64)
    alive_hist = torch.zeros((B, T), dtype=torch.bool)
    contact_steps = 0

    for t in range(T):
        ref = env.ref_at_step(ep, t)
        params = env.params_at_step(ep, t)

        err_hist[:, t] = env.tracking_error(state, ref, ep)
        alive_hist[:, t] = ~crashed
        contact_steps += int((state[:, 1] <= 0.0).sum().item())

        u_oracle = env.oracle_control(state, ref, params)
        u_oracle_hist[:, t, :] = u_oracle

        u_act = controller.act(state, ref, env, step_idx=t, ep=ep)
        u_act = env.clamp_control(u_act, params)
        u_hist[:, t, :] = u_act

        next_state = env.step(state, u_act, ep, t)
        next_ref = env.ref_at_step(ep, min(t + 1, T))
        crashed = crashed | env.check_crash(next_state, next_ref)
        state = torch.where(crashed.unsqueeze(-1), state, next_state)

    t_shock = ep["t_shock"]
    t_idx = torch.arange(T).unsqueeze(0).expand(B, -1)
    pre_mask = t_idx < t_shock.unsqueeze(1)
    post_mask = t_idx >= t_shock.unsqueeze(1)

    pre_rmse = float(torch.sqrt((err_hist[pre_mask] ** 2).mean()).item())
    post_rmse = float(torch.sqrt((err_hist[post_mask] ** 2).mean()).item())

    peaks: list[float] = []
    settles: list[float] = []
    for b in range(B):
        ts = int(t_shock[b].item())
        post_e = err_hist[b, ts:]
        peaks.append(float(post_e.max().item()))
        if bool(crashed[b].item()):
            settles.append(float(T - ts))
        else:
            above = torch.nonzero(post_e >= settle_thresh, as_tuple=False)
            settles.append(0.0 if above.numel() == 0 else float(int(above[-1].item()) + 1))

    post_alive = post_mask & alive_hist
    u_diff_sq = (u_hist - u_oracle_hist) ** 2
    torque_mse_post = float(u_diff_sq[post_alive].mean().item() if post_alive.any() else u_diff_sq[post_mask].mean().item())

    return {
        "pre_shock_rmse": pre_rmse,
        "post_shock_rmse": post_rmse,
        "peak_overshoot": float(sum(peaks) / max(1, B)),
        "settling_steps": float(sum(settles) / max(1, B)),
        "crash_rate": float(crashed.float().mean().item()),
        "torque_mse_post": torque_mse_post,
        "contact_fraction": float(contact_steps) / float(max(1, B * T)),
    }


# ---------------------------------------------------------------------------
# Single-Process Hot-Swap Systems Benchmark (1 Immutable Crystal -> 3 Worlds)
# ---------------------------------------------------------------------------

def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(q * len(sorted_vals))) - 1))
    return float(sorted_vals[idx])


def _param_bytes(mod: nn.Module, *, only_trainable: bool = False) -> int:
    return sum(
        p.numel() * p.element_size()
        for p in mod.parameters()
        if (not only_trainable or p.requires_grad)
    )


@torch.no_grad()
def benchmark_hot_swap_coprocessor(
    backbone: nn.Module,
    world_models: Mapping[str, nn.Module],
    world_seq_lens: Mapping[str, int] | None = None,
    *,
    device: torch.device | str = "cpu",
    n_warmup: int = 10,
    n_iters: int = 50,
    seed: int = 1542,
) -> dict[str, Any]:
    """Single-process hot-swap systems benchmark on ONE shared immutable crystal.

    Verifies that every world adapter/cartridge in ``world_models`` shares the
    EXACT same ``backbone`` instance in memory (zero weight duplication), runs
    interleaved ``B=1`` streaming steps across all worlds, and measures:
      - Resident GPU memory (MB) & backbone / per-world adapter sizes (MB / KB),
      - Per-world ``p50 / p95 / p99`` latency (ms) and throughput (Hz),
      - Hot-swap switching latency (ms, ``< 0.1 ms``),
      - Exact ``0.00%`` forgetting verification (bit-identical outputs on fixed
        reference inputs before and after swapping through all other worlds).
    """
    if not world_models:
        raise ValueError("world_models must be non-empty")
    if n_iters < 1:
        raise ValueError(f"n_iters must be >= 1, got {n_iters}")

    dev = torch.device(device)
    use_cuda = dev.type == "cuda"
    world_names = list(world_models.keys())

    # Verify strict single-crystal sharing (zero backbone duplication)
    for wname, wmod in world_models.items():
        if getattr(wmod, "backbone", None) is not backbone:
            raise ValueError(
                f"World {wname!r} does not share the exact same backbone object! "
                "Hot-swap coprocessor requires 1 resident crystal."
            )

    backbone.to(dev)
    backbone.eval()
    for wmod in world_models.values():
        wmod.to(dev)
        wmod.eval()

    seq_lens: dict[str, int] = {
        wname: int(world_seq_lens[wname]) if (world_seq_lens and wname in world_seq_lens) else 32
        for wname in world_names
    }

    # Fixed deterministic reference inputs for exact 0.00% forgetting verification
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    ref_inputs: dict[str, Tensor] = {}
    for wname, wmod in world_models.items():
        in_dim = int(getattr(wmod, "input_dim"))
        T_w = seq_lens[wname]
        ref_inputs[wname] = torch.randn((1, T_w, in_dim), generator=gen, dtype=torch.float32).to(dev)

    # 1. Capture reference outputs BEFORE interleaved hot-swapping
    if use_cuda:
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    ref_before: dict[str, Tensor] = {}
    for wname in world_names:
        y0 = _predict_sequence(world_models[wname], ref_inputs[wname])
        if not torch.isfinite(y0).all():
            raise RuntimeError(f"Non-finite output before hot-swap for world {wname!r}")
        ref_before[wname] = y0.detach().clone()

    # 2. Warmup interleaved streaming
    for _ in range(int(n_warmup)):
        for wname in world_names:
            _ = _predict_sequence(world_models[wname], ref_inputs[wname])
    if use_cuda:
        torch.cuda.synchronize(dev)

    # 3. Timed interleaved B=1 streaming & hot-swap measurement
    per_world_lat_ms: dict[str, list[float]] = {w: [] for w in world_names}
    swap_lat_ms: list[float] = []
    active_model: nn.Module | None = None

    for _ in range(int(n_iters)):
        for wname in world_names:
            # Measure hot-swap pointer/module dispatch overhead
            ts0 = time.perf_counter()
            active_model = world_models[wname]
            ts1 = time.perf_counter()
            swap_lat_ms.append((ts1 - ts0) * 1000.0)

            if use_cuda:
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            out = _predict_sequence(active_model, ref_inputs[wname])
            if use_cuda:
                torch.cuda.synchronize(dev)
            t1 = time.perf_counter()
            per_world_lat_ms[wname].append((t1 - t0) * 1000.0)
            if not torch.isfinite(out).all():
                raise RuntimeError(f"Non-finite output during hot-swap benchmark for world {wname!r}")

    # 4. Exact 0.00% forgetting verification AFTER interleaved swapping
    forgetting: dict[str, dict[str, Any]] = {}
    all_bit_identical = True
    for wname in world_names:
        y_after = _predict_sequence(world_models[wname], ref_inputs[wname])
        bit_eq = bool(torch.equal(ref_before[wname], y_after))
        max_abs = float((ref_before[wname] - y_after).abs().max().item())
        all_bit_identical = all_bit_identical and bit_eq
        forgetting[wname] = {
            "bit_identical": bit_eq,
            "max_abs_diff": max_abs,
            "forgetting_pct": 0.0 if max_abs == 0.0 else float(max_abs * 100.0),
        }

    # 5. Memory & latency summary
    backbone_mb = float(_param_bytes(backbone)) / float(1024**2)
    if use_cuda:
        resident_gpu_mb = float(torch.cuda.memory_allocated(dev)) / float(1024**2)
        peak_gpu_mb = float(torch.cuda.max_memory_allocated(dev)) / float(1024**2)
    else:
        total_adapter_bytes = sum(_param_bytes(m, only_trainable=True) for m in world_models.values())
        resident_gpu_mb = float(_param_bytes(backbone) + total_adapter_bytes) / float(1024**2)
        peak_gpu_mb = resident_gpu_mb

    per_world_stats: dict[str, dict[str, Any]] = {}
    for wname, lats in per_world_lat_ms.items():
        s_lats = sorted(lats)
        mean_ms = sum(s_lats) / float(len(s_lats))
        p50 = _percentile(s_lats, 0.50)
        p95 = _percentile(s_lats, 0.95)
        p99 = _percentile(s_lats, 0.99)
        adapter_bytes = _param_bytes(world_models[wname], only_trainable=True)
        per_world_stats[wname] = {
            "seq_len": seq_lens[wname],
            "adapter_params": int(sum(p.numel() for p in world_models[wname].parameters() if p.requires_grad)),
            "adapter_kb": float(adapter_bytes) / 1024.0,
            "adapter_mb": float(adapter_bytes) / float(1024**2),
            "latency_ms_mean": float(mean_ms),
            "latency_ms_p50": float(p50),
            "latency_ms_p95": float(p95),
            "latency_ms_p99": float(p99),
            "hz_mean": float(1000.0 / mean_ms) if mean_ms > 0.0 else float("inf"),
            "hz_p50": float(1000.0 / p50) if p50 > 0.0 else float("inf"),
        }

    s_swap = sorted(swap_lat_ms)
    return {
        "device": str(dev),
        "n_worlds": len(world_names),
        "shared_crystal_verified": True,
        "backbone_params": int(sum(p.numel() for p in backbone.parameters())),
        "backbone_mb": float(backbone_mb),
        "resident_gpu_mb": float(resident_gpu_mb),
        "peak_gpu_mb": float(peak_gpu_mb),
        "hot_swap_ms_mean": float(sum(s_swap) / max(1, len(s_swap))),
        "hot_swap_ms_p50": float(_percentile(s_swap, 0.50)),
        "hot_swap_ms_p99": float(_percentile(s_swap, 0.99)),
        "all_bit_identical": bool(all_bit_identical),
        "forgetting_pct": 0.0 if all_bit_identical else max(v["forgetting_pct"] for v in forgetting.values()),
        "forgetting_by_world": forgetting,
        "per_world": per_world_stats,
    }
