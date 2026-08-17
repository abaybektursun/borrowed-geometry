"""§14.2 dry-run gate for the CO-A1 job's NEW pure code — weight-free, no GPU, no model.

The splitter is the piece that has to be right and cannot be checked from the artifact
afterwards: if D and C share an article block, the confirmation half is not a confirmation half
and nothing downstream can tell. So the leakage property is asserted directly.

    python3 -m pytest tests/test_copernicus_a1.py -q
"""
import types

import numpy as np
import pytest

from infra.aws_pg.jobs import copernicus_a1 as J


class _StubTok:
    """A character-level stand-in with the two behaviours the splitter depends on: offset
    mappings, and decode∘encode round-tripping."""

    def __call__(self, text, return_tensors=None, add_special_tokens=False,
                 return_offsets_mapping=False):
        ids = [ord(c) for c in text]
        # HF returns a FLAT list without return_tensors and a batched tensor with it.
        out = types.SimpleNamespace(input_ids=ids)
        if return_tensors == "pt":
            out.input_ids = np.asarray([ids])
        if return_offsets_mapping:
            out.offset_mapping = np.asarray([[[i, i + 1] for i in range(len(ids))]])
        return out

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class _StubProc:
    tokenizer = _StubTok()


def _fake_rows():
    """Five article blocks of distinguishable length; markers match the frozen '^ = .+ = $'."""
    rows = []
    for b in range(25):
        rows.append(f" = Article {b} = ")           # marker row
        rows.extend([f"body {b} " + "x" * 200 for _ in range(3)])
    return rows


@pytest.fixture
def patched(monkeypatch):
    def fake_load_dataset(*_a, **_k):
        return {"text": _fake_rows()}
    mod = types.ModuleType("datasets")
    mod.load_dataset = fake_load_dataset
    monkeypatch.setitem(__import__("sys").modules, "datasets", mod)
    return _StubProc()


def test_corpus_finds_blocks_and_assigns_windows(patched):
    windows, info = J.build_corpus(patched, window=64)
    assert info["n_blocks"] == 25
    assert len(windows) == info["n_windows"] > 25
    assert all(0 <= w["block"] < 25 for w in windows)
    # a window belongs to the block of its FIRST token => block ids are non-decreasing in order
    blocks = [w["block"] for w in windows]
    assert blocks == sorted(blocks)


def test_marker_matches_articles_and_rejects_section_headings():
    """The pre-freeze correction: the spec's frozen regex `^ = .+ = $` ALSO matched
    ' = = Gameplay = = ', which would have made blocks sections rather than articles and let two
    sections of one article straddle the D/C firewall."""
    import re
    spec_regex = re.compile(r"^ = .+ = $")
    assert spec_regex.match(" = = Gameplay = = ")        # the bug, demonstrated
    assert J.is_article_marker(" = Valkyria Chronicles III = ")
    assert J.is_article_marker(" = Valkyria Chronicles III = \n")   # rows keep their newline
    assert not J.is_article_marker(" = = Gameplay = = ")
    assert not J.is_article_marker(" = = = Sub = = = ")
    assert not J.is_article_marker("plain body text")
    assert not J.is_article_marker(" = unterminated ")


def test_dc_split_never_shares_a_block(patched):
    """THE leakage property. Blocks, not windows: adjacent windows share sentence context, so a
    window-level split would put a paraphrase of a D window into C."""
    windows, _ = J.build_corpus(patched, window=64)
    D, Cc = J.split_dc(windows, J.SPLIT_SALT)
    assert D and Cc and len(D) + len(Cc) == len(windows)
    assert not ({w["block"] for w in D} & {w["block"] for w in Cc})


def test_dc_split_is_deterministic_and_salt_sensitive(patched):
    windows, _ = J.build_corpus(patched, window=64)
    a1 = [w["idx"] for w in J.split_dc(windows, J.SPLIT_SALT)[0]]
    a2 = [w["idx"] for w in J.split_dc(windows, J.SPLIT_SALT)[0]]
    b = [w["idx"] for w in J.split_dc(windows, "another-salt")[0]]
    assert a1 == a2 and a1 != b


def test_corpus_join_is_the_anchor_construction(patched):
    """Byte-identical windowing is what makes the §6.1.1 anchor preflight meaningful: the filter
    is `t.strip()`, the join is '\\n\\n', and windows are fixed token slices."""
    rows = [r for r in _fake_rows() if r.strip()]
    expected = "\n\n".join(rows)
    windows, info = J.build_corpus(patched, window=64)
    assert info["n_chars"] == len(expected)
    assert windows[0]["text"] == expected[:64]        # char-level stub => window 0 is the prefix
    assert windows[1]["tok_start"] == 64


def test_energy_fraction_endpoints():
    g = np.diag([4.0, 1.0, 1.0, 0.0])
    e0 = np.zeros((4, 1)); e0[0, 0] = 1.0
    assert J.act_energy(g, e0) == pytest.approx(4.0 / 6.0)
    assert J.act_energy(g, np.eye(4)) == pytest.approx(1.0)
