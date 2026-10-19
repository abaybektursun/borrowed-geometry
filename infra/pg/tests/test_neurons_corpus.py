"""Offline gate for the D1 corpus: band assignment and the streamed shard read, on synthetic shards."""
import hashlib
import io
import json

import numpy as np
import zstandard

from infra.pg import neurons_corpus as NC


def encode(text):
    return [hash(w) % 50_000 for w in text.split()]


def shard(seed, n_docs, words=(5, 400)):
    rng = np.random.default_rng(seed)
    vocab = [f"w{i}" for i in range(20_000)]
    return [json.dumps({"id": f"{seed}-{i}", "text": " ".join(rng.choice(vocab, size=int(rng.integers(*words))))})
            for i in range(n_docs)]


def test_bands_are_nested_prefixes():
    T = 6_000
    shards = [shard(s, 400) for s in range(3)]
    per_shard = [NC.select_docs(lines, encode, T) for lines in shards]
    ordered = NC.order_by_band(per_shard)
    bands = NC.band_bounds([b for _, b, _, _ in ordered])
    tokens, offsets = NC.token_stream([x[3] for x in ordered], eos_id=99_999)
    for b, frac in ((1, 0.2), (2, 0.4)):
        # the band-b block = what a standalone selection with budget frac*T takes from every shard, in shard order
        alone = [NC.select_docs(lines, encode, int(frac * T)) for lines in shards]
        want = [text for rows in alone for _, text, _ in rows]
        block = [x[2] for x in ordered[:bands[b][1]]]
        assert sorted(block) == sorted(want) and len(block) == len(want)
        # it is a prefix of the full token stream
        pre, _ = NC.token_stream([x[3] for x in ordered[:bands[b][1]]], eos_id=99_999)
        assert np.array_equal(tokens[:offsets[bands[b][1]]], pre)
    for rows in per_shard:
        count = 0
        for band, _, ids in rows:
            assert band == NC.band_of(count, T)
            count += len(ids) + 1
        assert count - (len(rows[-1][2]) + 1) < T <= count          # budget exceeded by at most one document
    assert [b for _, b, _, _ in ordered] == sorted(b for _, b, _, _ in ordered)


def test_streamed_read_hashes_exactly_the_consumed_bytes():
    lines = shard(7, 20_000, words=(20, 80))
    raw = zstandard.ZstdCompressor().compress(("\n".join(lines) + "\n").encode())
    docs, n, digest = NC.read_shard(io.BytesIO(raw), encode, 3_000)
    assert docs == NC.select_docs(iter(lines), encode, 3_000)
    assert 0 < n < len(raw), (n, len(raw))                          # stopped early
    assert digest == hashlib.sha256(raw[:n]).hexdigest()


def test_pick_dirs_spreads_over_the_sorted_list():
    dirs = [f"data/d{i:03d}" for i in range(140)]
    got = NC.pick_dirs(list(reversed(dirs)))
    assert len(got) == 50 == len(set(got)) and got[0] == dirs[0] and got[-1] == dirs[137]
    assert NC.pick_dirs(dirs[:100]) == dirs[:100:2]
