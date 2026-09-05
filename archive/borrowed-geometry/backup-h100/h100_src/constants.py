"""Gemma 4 31B text-config constants. Source of truth — verified from
/home/ubuntu/models/gemma-4-31B/config.json on 2026-04-13.

Everything downstream imports from here. No number hardcoded outside this file.
"""

GEMMA_MODEL_ID = "google/gemma-4-31B"
GEMMA_LOCAL_PATH = "/home/ubuntu/models/gemma-4-31B"

HIDDEN_DIM = 5376
NUM_LAYERS = 60
NUM_ATTN_HEADS = 32
NUM_KV_HEADS_SLIDING = 16
NUM_KV_HEADS_GLOBAL = 4
HEAD_DIM_SLIDING = 256
HEAD_DIM_GLOBAL = 512
INTERMEDIATE_SIZE = 21504
HIDDEN_ACTIVATION = "gelu_pytorch_tanh"
SLIDING_WINDOW = 1024
RMS_NORM_EPS = 1e-6
NUM_KV_SHARED_LAYERS = 0
ATTENTION_K_EQ_V = True
VOCAB_SIZE = 262144
INITIALIZER_RANGE = 0.02

# Full 60-entry layer_types list from config.json. 5 sliding + 1 full, repeating.
LAYER_TYPES = (
    ("sliding_attention",) * 5 + ("full_attention",)
) * 10
assert len(LAYER_TYPES) == NUM_LAYERS

# Global (full_attention) layer indices: {5, 11, 17, 23, 29, 35, 41, 47, 53, 59}
GLOBAL_LAYER_IDX = tuple(i for i, t in enumerate(LAYER_TYPES) if t == "full_attention")

# Valley band for Stage 1 v1: L24-29 inclusive (6 layers, tap at L29 global).
VALLEY_START = 24
VALLEY_END = 29  # inclusive
assert LAYER_TYPES[VALLEY_END] == "full_attention"
assert VALLEY_END in GLOBAL_LAYER_IDX

# Shard-selective weight prefix (verified from
# model.safetensors.index.json weight_map keys on the H100).
LANG_LAYER_PREFIX = "model.language_model.layers"


if __name__ == "__main__":
    print(f"GEMMA_MODEL_ID={GEMMA_MODEL_ID}")
    print(f"HIDDEN_DIM={HIDDEN_DIM} NUM_LAYERS={NUM_LAYERS}")
    print(f"HEAD_DIM sliding={HEAD_DIM_SLIDING} global={HEAD_DIM_GLOBAL}")
    print(f"GLOBAL_LAYER_IDX={GLOBAL_LAYER_IDX}")
    print(f"valley L{VALLEY_START}-L{VALLEY_END} "
          f"types={LAYER_TYPES[VALLEY_START:VALLEY_END+1]}")
