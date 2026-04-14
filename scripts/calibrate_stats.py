"""Collect mean/std of the hidden-state INPUT to layer 24 on real English text.

One-time offline job. Loads full Gemma 4 31B, forwards ~1000 tokens of prose,
grabs ``output_hidden_states[24]`` (the tensor fed into L24), and saves per-
feature mean/std (shape [hidden_size]) to ``data/gemma_stats.pt``.

Rationale (EXPERIMENT_PLAN.md §Input-statistics matcher): binary NTM inputs
are way out-of-distribution for frozen text-pretrained attention. The stats
matcher re-stamps input_enc output onto this distribution so attention doesn't
collapse on step 1. This script produces the reference distribution.

Run on H100 only:
    ~/gemma4/bin/python -m scripts.calibrate_stats
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.constants import GEMMA_LOCAL_PATH, VALLEY_START

TARGET_LAYER = VALLEY_START  # input to L24
OUT_PATH = "data/gemma_stats.pt"

# ~4000 chars of diverse English prose covering biology, physics, math, history,
# tech, philosophy, art. Aim for ~1000 BPE tokens after Gemma tokeniser.
TEXT = """
The octopus has nine brains: one central and eight distributed in its arms.
Each arm can independently explore, taste, and manipulate objects, while the
central brain loosely coordinates the ensemble. This decentralised nervous
system is a striking example of convergent intelligence: very different from
vertebrate cognition, yet capable of problem-solving, tool use, and memory.

Hydrothermal vents on the deep ocean floor support entire ecosystems that run
on chemosynthesis rather than sunlight. Tube worms near black smokers host
symbiotic bacteria that oxidise hydrogen sulphide, converting volcanic fluid
into the building blocks of life. The worms lack mouths and guts; they farm
their own food internally.

In number theory, the twin prime conjecture asks whether there are infinitely
many primes p such that p+2 is also prime. It remains unsolved. In 2013 Yitang
Zhang proved there are infinitely many prime pairs separated by at most 70
million, the first finite bound. Polymath collaborations later shrank the gap.

The Voyager 1 spacecraft, launched in 1977, crossed the heliopause in 2012 and
entered interstellar space. It still communicates with Earth using a 22-watt
transmitter. Round-trip light time exceeds 44 hours. The onboard plutonium
power supply will run out within the next decade, ending its mission.

Quantum entanglement is a phenomenon where two particles share a state so
intimate that measuring one instantly determines properties of the other,
regardless of the distance between them. Einstein famously called this
"spooky action at a distance" and never accepted it as a complete description
of reality. Bell's inequality and subsequent experiments have confirmed
entanglement is real and incompatible with local hidden-variable theories.

The Library of Alexandria, founded in the 3rd century BCE, was once the
greatest collection of human knowledge. It housed perhaps half a million
scrolls, drawn from across the Mediterranean, Mesopotamia, India, and beyond.
The library declined gradually through political turmoil, fire, and neglect
over several centuries; no single dramatic destruction event explains its end.

In machine learning, gradient descent navigates a loss landscape by following
the negative gradient. Variants like Adam, RMSProp, and AdamW add adaptive
learning rates and momentum-like terms. Modern neural networks routinely have
millions or billions of parameters, training for trillions of token-equivalent
steps on accelerators that fuse linear algebra into single fused kernels.

The Antikythera mechanism, recovered from a Greek shipwreck dated to roughly
100 BCE, is the oldest known analogue computer. It used dozens of bronze gears
to predict eclipses, model the irregular motion of the moon, and track
astronomical cycles centuries into the future. Nothing of comparable
sophistication appears again in the historical record until medieval Europe.

Migrating birds use multiple navigational cues: the position of the sun, the
pattern of polarised light at dusk, the Earth's magnetic field sensed via
cryptochromes in the retina, and remembered visual landmarks. Some species can
correct for displacement by hundreds of kilometres after a storm and still
arrive at their wintering ground. The mechanisms remain incompletely understood.

The CRISPR-Cas9 system, originally a bacterial immune defence against
bacteriophages, was repurposed in 2012 as a programmable genome editor. By
2020 it had reached clinical trials for sickle-cell disease and beta
thalassaemia. The molecular tools enabling targeted edits in living cells
have transformed biology faster than any technique since recombinant DNA.

The double-slit experiment, first performed by Thomas Young in 1801, showed
that light produces interference patterns characteristic of waves. A century
later, the same experiment with single electrons revealed wave-particle
duality: matter, too, exhibits interference. Modern variants done with
molecules of hundreds of atoms continue to push the boundary between
quantum and classical regimes.

In philosophy, the ship of Theseus poses an old puzzle about identity through
change. If every plank of a ship is gradually replaced, is it still the same
ship? If the discarded planks are then reassembled, which is the original?
The puzzle highlights that "identity" need not be a single coherent property,
and that intuitions about persistence depend heavily on framing.
"""


def main() -> None:
    print("loading Gemma 4 31B (this is the full 62GB bf16 load)...")
    tok = AutoTokenizer.from_pretrained(GEMMA_LOCAL_PATH)
    model = AutoModelForCausalLM.from_pretrained(
        GEMMA_LOCAL_PATH, dtype=torch.bfloat16, device_map="cuda:0"
    )
    model.eval()
    print(f"  VRAM alloc: {torch.cuda.memory_allocated() / 1e9:.1f}GB")

    inputs = tok(TEXT.strip(), return_tensors="pt").to("cuda:0")
    n_tok = inputs.input_ids.shape[1]
    print(f"  tokenized: {n_tok} tokens")

    print("\nforward with output_hidden_states=True...")
    with torch.no_grad():
        out = model(
            **inputs,
            output_hidden_states=True,
            use_cache=False,
        )
    hs = out.hidden_states
    # hs[0] = embedding out; hs[i] = output of layer i-1 = INPUT to layer i
    print(f"  hidden_states: {len(hs)} tensors, each shape {tuple(hs[0].shape)}")
    assert len(hs) == 61, f"expected 61 (embed + 60 layers), got {len(hs)}"

    x = hs[TARGET_LAYER].float()[0]  # [T, hidden]
    print(
        f"\nL{TARGET_LAYER} input: shape={tuple(x.shape)} "
        f"mean={x.mean().item():.4f} std={x.std().item():.4f}"
    )

    mean_ref = x.mean(dim=0)   # [hidden]
    std_ref = x.std(dim=0)     # [hidden]
    print(
        f"per-feature stats: mean in [{mean_ref.min().item():.3f}, "
        f"{mean_ref.max().item():.3f}]  std in [{std_ref.min().item():.3f}, "
        f"{std_ref.max().item():.3f}]"
    )

    import os
    os.makedirs("data", exist_ok=True)
    torch.save(
        {"mean_ref": mean_ref.cpu(), "std_ref": std_ref.cpu(),
         "layer": TARGET_LAYER, "n_tokens": n_tok},
        OUT_PATH,
    )
    print(f"\nwrote {OUT_PATH}")


if __name__ == "__main__":
    main()
