from __future__ import annotations

from pathlib import Path

import lance
import pyarrow as pa
import pytest

import daft
from daft_lance import write_lance


@pytest.mark.parametrize("filtered", [False, True])
def test_transaction_properties_land_with_append(tmp_path: Path, filtered: bool) -> None:
    uri = str(tmp_path / "out.lance")
    lance.write_dataset(pa.table({"id": [1]}), uri, enable_stable_row_ids=True)
    frame = daft.from_pydict({"id": [2]})
    if filtered:
        frame = frame.where(daft.col("id") > 2)
    props = {"source_version": "17"}
    write_lance(frame, uri, mode="append", transaction_properties=props)
    ds = lance.dataset(uri)
    assert ds.version == 2
    assert ds.read_transaction(2).transaction_properties == props
    assert ds.to_table()["id"].to_pylist() == ([1] if filtered else [1, 2])
    delta = ds.delta(begin_version=1, end_version=2)
    assert delta.get_inserted_rows().read_all()["id"].to_pylist() == ([] if filtered else [2])


def test_reserved_transaction_property(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="reserved"):
        write_lance(
            daft.from_pydict({"id": [1]}),
            str(tmp_path / "out.lance"),
            mode="append",
            transaction_properties={"daft.idempotence-key": "invalid"},
        )


@pytest.mark.parametrize("stable", [True, False])
def test_create_respects_row_id_mode_through_append_and_overwrite(tmp_path: Path, stable: bool) -> None:
    uri = str(tmp_path / "target.lance")
    frame = daft.from_pydict({"id": [1, 2]})
    write_lance(frame, uri, enable_stable_row_ids=stable)
    assert lance.dataset(uri).has_stable_row_ids == stable
    write_lance(frame, uri, mode="append")
    assert lance.dataset(uri).has_stable_row_ids == stable
    write_lance(frame, uri, mode="overwrite")
    ds = lance.dataset(uri)
    assert ds.has_stable_row_ids == stable
    assert ds.to_table()["id"].to_pylist() == [1, 2]


@pytest.mark.parametrize("filtered", [False, True])
def test_checkpoint_recovers_append_progress(tmp_path: Path, filtered: bool) -> None:
    import json

    from daft_lance.lance_data_sink import DAFT_CHECKPOINT_IDS, DAFT_IDEMPOTENCE_KEY

    if not hasattr(getattr(daft.daft, "CheckpointFileFormat", None), "Lance"):
        pytest.skip("Requires Daft with Lance checkpoint recovery")
    source = tmp_path / "src.lance"
    target = tmp_path / "dst.lance"
    lance.write_dataset(pa.table({"id": [1]}), source)
    lance.write_dataset(pa.table({"id": [0]}), target)
    for _ in range(2):
        store = daft.CheckpointStore((tmp_path / "checkpoints").as_uri())
        rows = daft.read_lance(source, checkpoint=daft.CheckpointConfig(store, on="id"))
        if filtered:
            rows = rows.where(daft.col("id") > 1)
        rows.write_lance(
            target,
            mode="append",
            checkpoint=daft.IdempotentCommit(store, "batch"),
            transaction_properties={"source_version": "1"},
        )
        ds = lance.dataset(target)
        assert ds.version == 2
        props = ds.read_transaction(2).transaction_properties
        assert props["source_version"] == "1"
        assert props[DAFT_IDEMPOTENCE_KEY] == "batch"
        assert json.loads(props[DAFT_CHECKPOINT_IDS]) == [c.id for c in store.list_checkpoints()]
        assert ds.to_table()["id"].to_pylist() == ([0] if filtered else [0, 1])
