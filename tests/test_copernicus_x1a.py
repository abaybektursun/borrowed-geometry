"""§14.2 dry-run gate for CO-X1a — weight-free, no network."""
import pathlib

SRC = pathlib.Path("infra/aws_pg/jobs/copernicus_x1a.py").read_text()


def test_x1a_is_a_charter_row_not_a_verdict():
    """§6.3 splits X1 into a CHARTER half and a VERDICT-BEARING half; X1a must not emit a verdict
    literal, or a described artifact would be read as a scored one."""
    assert "CHARTER" in SRC
    for lit in ("REFUTER_FIRED", "REFUTER-FIRED", "SINK-SPECIFIC", "MECHANISM-CLEAN"):
        assert lit not in SRC, f"X1a must not emit {lit}"


def test_adapter_contamination_is_checked_before_shapes():
    """§3 makes adapter/rank flags MANDATORY. A LoRA repo whose key set happens to align must still
    be rejected, so the adapter test has to come FIRST."""
    i_adapter = SRC.index("adapter_config.json")
    i_shape = SRC.index("key set does not align")
    assert i_adapter < i_shape, "the adapter check must precede the shape check"
    assert "lora" in SRC.lower()


def test_no_weights_are_downloaded():
    """A shape question does not justify pulling hundreds of checkpoints."""
    assert "get_safetensors_metadata" in SRC, "shapes must come from the headers, not a download"
    assert "snapshot_download" not in SRC
    assert "from_pretrained" not in SRC


def test_shapes_are_actually_compared_not_just_key_names():
    """The first run of this arm died on `lerobot/smolvla_base` having no index file, and the fix
    surfaced a larger defect: the index carries a weight_map with NO SHAPES, so an arm named
    "key-aligned shape validation" could never have validated a shape. The shape comparison must
    therefore be present and must disqualify a repo, not merely be recorded."""
    assert "shapes[k] != base_shapes[k]" in SRC
    assert "shape mismatch on" in SRC
    i_mismatch, i_survives = SRC.index("shape mismatch on"), SRC.index('row["survives"] = True')
    assert i_mismatch < i_survives, "a shape mismatch must be able to reject before survival"


def test_single_shard_repos_are_supported():
    """`lerobot/smolvla_base` publishes one `model.safetensors` and no index at all; an
    index-only reader asserts out on the BASE and takes the whole arm down with it."""
    assert 'filename="model.safetensors.index.json"' not in SRC, (
        "FETCHING the index file reintroduces the single-shard failure")
    # matched on the fetch call, not the bare name: the docstring names the index precisely to
    # record why it is not used, and a name-substring test would fire on its own explanation.


def test_reject_reasons_are_recorded_per_repo():
    """A survivor count with no reject list is a number nobody can check."""
    assert "reject_reasons" in SRC and '"reason"' in SRC
    assert "CENSUS_FLOOR = 12" in SRC
