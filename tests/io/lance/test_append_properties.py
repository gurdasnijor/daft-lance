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
