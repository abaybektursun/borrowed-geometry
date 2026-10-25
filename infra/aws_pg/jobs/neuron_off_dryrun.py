"""Weight-free dry run of the NEURONOFF job: a tiny random model of one architecture (built from its transformers
config class; nothing downloaded), a byte-level tokenizer trained on a few lines, fake inputs for 3 poles, and
`neuron_off.run` for one arm, writing metrics.json to a local directory.

    python -m infra.aws_pg.jobs.neuron_off_dryrun --arch gemma3 --arm A --out <dir>
"""
from __future__ import annotations

import argparse
import json
import pathlib

import torch

ARCHS = ("qwen3", "gemma3", "olmo3")
VOCAB = 384
LINES = ["import numpy as np", "import pandas as pd", "from torch import nn", "def f(x):\n    return x + 1",
         "SELECT * FROM t WHERE id = 1;", "<a title=\"home\" href=\"/\">", "The cat sat on the mat."]


def tiny_model(arch: str, seed: int = 0, dtype=torch.bfloat16, n_layers: int = 2):
    import transformers as T
    assert arch in ARCHS, arch
    torch.manual_seed(seed)
    common = dict(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=n_layers,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512,
                  bos_token_id=1, eos_token_id=2, pad_token_id=0)
    if arch == "qwen3":
        model = T.Qwen3ForCausalLM(T.Qwen3Config(**common))
    elif arch == "olmo3":
        model = T.Olmo3ForCausalLM(T.Olmo3Config(**common))
    else:
        vision = T.SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                                      image_size=32, patch_size=8)
        cfg = T.Gemma3Config(text_config=T.Gemma3TextConfig(**common, sliding_window=16), vision_config=vision,
                             mm_tokens_per_image=4, boi_token_index=VOCAB - 3, eoi_token_index=VOCAB - 2,
                             image_token_index=VOCAB - 1)
        model = T.Gemma3ForConditionalGeneration(cfg)
    return model.to(dtype).eval()


def tiny_tokenizer():
    """Byte-level BPE trained on LINES; <pad>=0, <bos>=1, <eos>=2; a BOS is prepended, as Gemma's tokenizer does."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    t.train_from_iterator(LINES * 4, trainers.BpeTrainer(vocab_size=VOCAB - 3, special_tokens=["<pad>", "<bos>", "<eos>"],
                                                         initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    t.post_processor = processors.TemplateProcessing(single="<bos> $A", special_tokens=[("<bos>", 1)])
    tok = PreTrainedTokenizerFast(tokenizer_object=t, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>")
    assert (tok.pad_token_id, tok.bos_token_id, tok.eos_token_id) == (0, 1, 2)
    assert len(tok) <= VOCAB - 3, len(tok)
    return tok
