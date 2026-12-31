from __future__ import annotations

import datetime
from collections.abc import Callable
from pathlib import Path
from typing import Any

import lance
import pyarrow as pa
import pytest

import daft
import daft_lance
from daft.context import get_context
from daft.daft import DistributedPhysicalPlan
from daft_lance import read_lance_changes
from daft_lance._metadata import convert_lance_schema
from daft_lance.lance_delta import ChangeMode

_MODES: tuple[ChangeMode, ...] = ("inserted", "updated", "deleted")

_MODE_READERS: dict[str, Callable[[Any], Any]] = {
    "inserted": lambda delta: delta.get_inserted_rows(),
    "updated": lambda delta: delta.get_updated_rows(),
    "deleted": lambda delta: delta.get_deleted_row_ids(),
}

_ROW_META_NAMES = ["_rowid", "_row_created_at_version", "_row_last_updated_at_version"]


def _write(table: pa.Table, uri: str, mode: str = "create") -> None:
    lance.write_dataset(table, uri, mode=mode, enable_stable_row_ids=True)


@pytest.fixture
def versioned_uri(tmp_path: Path) -> str:
    """A five-version table exercising append, repeated update, and delete.

    v1: ids 1,2,3 | v2: append 4,5 | v3: update 2 | v4: delete 3 | v5: update 2 again
    """
    uri = str(tmp_path / "versioned.lance")
    _write(pa.table({"id": [1, 2, 3], "label": ["a", "b", "c"]}), uri)
    _write(pa.table({"id": [4, 5], "label": ["d", "e"]}), uri, mode="append")
    ds = lance.dataset(uri)
    ds.update({"label": "'B'"}, where="id = 2")
    ds = lance.dataset(uri)
    ds.delete("id = 3")
    ds = lance.dataset(uri)
    ds.update({"label": "'BB'"}, where="id = 2")
    assert lance.dataset(uri).version == 5
    return uri


def _pylance_batches(uri: str, begin: int, end: int, mode: ChangeMode) -> list[pa.RecordBatch]:
    ds = lance.dataset(uri, version=end)
    delta = ds.delta(begin_version=begin, end_version=end)
    return list(_MODE_READERS[mode](delta))


def _sorted_rows(table: pa.Table) -> list[dict[str, Any]]:
    return sorted(table.to_pylist(), key=lambda row: int(row["_rowid"]))


def _int_values(column: Any) -> list[int]:
    return [int(value) for value in column.to_pylist() if value is not None]


def _live_rowids(uri: str, version: int) -> set[int]:
    table = lance.dataset(uri, version=version).to_table(columns=[], with_row_id=True)
    return set(_int_values(table["_rowid"]))


def _deleted_ids(uri: str, begin: int, end: int) -> set[int]:
    arrow = read_lance_changes(uri, begin_version=begin, end_version=end, mode="deleted").to_arrow()
    return set(_int_values(arrow["_rowid"]))


def _partitions(frame: daft.DataFrame) -> int:
    # The native runner's public num_partitions returns None. Inspect the same
    # physical plan used by the distributed runner without starting a cluster.
    config = get_context().daft_execution_config
    builder = frame._builder.optimize(config)
    plan = DistributedPhysicalPlan.from_logical_plan_builder(builder._builder, "delta-scan", config)
    return plan.num_partitions()


def test_single_append_splits_one_fragment_and_pins_end(tmp_path: Path) -> None:
    uri = str(tmp_path / "src.lance")
    _write(pa.table({"id": pa.array([], type=pa.int64())}), uri)
    _write(pa.table({"id": range(100)}), uri, mode="append")
    assert len(lance.dataset(uri).get_fragments()) == 1
    assert _partitions(read_lance_changes(uri, begin_version=1, end_version=2)) == 1
    frame = read_lance_changes(uri, begin_version=1, end_version=2, rows_per_task=10)
    _write(pa.table({"id": range(100, 110)}), uri, mode="append")
    assert _partitions(frame) == 10
    expected = pa.Table.from_batches(_pylance_batches(uri, 1, 2, "inserted"))
    assert frame.to_arrow().sort_by("_rowid").equals(expected.sort_by("_rowid"))


@pytest.mark.parametrize("compact", [False, True])
def test_ranges_after_prior_deletes_and_insert_only_merge(tmp_path: Path, compact: bool) -> None:
    uri = str(tmp_path / "merged.lance")
    ds = lance.write_dataset(
        pa.table({"id": range(12)}), uri, max_rows_per_file=4, max_rows_per_group=4, enable_stable_row_ids=True
    )
    ds.delete("id IN (1, 6, 10)")
    if compact:
        ds.optimize.compact_files()
    begin = ds.version
    ds.merge_insert("id").when_not_matched_insert_all().execute(pa.table({"id": range(11, 22)}))
    _write(pa.table({"id": range(22, 26)}), uri, mode="append")
    end = lance.dataset(uri).version
    frame = read_lance_changes(uri, begin_version=begin, end_version=end, rows_per_task=4)
    # Ranges start at a logical row count including neither prior deletions nor
    # writes after the pinned snapshot. The last task has only two rows.
    lance.dataset(uri).update({"id": "0"}, where="id = 15")
    lance.dataset(uri).delete("id = 14")
    expected = pa.Table.from_batches(_pylance_batches(uri, begin, end, "inserted"))
    assert _partitions(frame) == 4
    assert frame.to_arrow().sort_by("_rowid").equals(expected.sort_by("_rowid"))


@pytest.mark.parametrize("mode", _MODES)
def test_mixed_changes_use_native_delta(versioned_uri: str, mode: ChangeMode) -> None:
    frame = read_lance_changes(versioned_uri, begin_version=1, end_version=5, mode=mode, rows_per_task=1)
    assert _partitions(frame) == 1
    expected = pa.Table.from_batches(_pylance_batches(versioned_uri, 1, 5, mode))
    assert _sorted_rows(frame.to_arrow()) == _sorted_rows(expected)


@pytest.mark.parametrize("invalid", [True, 0, -1, 1.5])
def test_invalid_rows_per_task(versioned_uri: str, invalid: Any) -> None:
    with pytest.raises((TypeError, ValueError), match="rows_per_task"):
        read_lance_changes(versioned_uri, begin_version=1, end_version=2, rows_per_task=invalid)


def test_checkpointed_split_delta(tmp_path: Path) -> None:
    if not hasattr(getattr(daft.daft, "CheckpointFileFormat", None), "Lance"):
        pytest.skip("Requires Daft with Lance checkpoint recovery")
    source = str(tmp_path / "source.lance")
    target = str(tmp_path / "target.lance")
    table = pa.table({"id": range(10)})
    _write(table.schema.empty_table(), source)
    _write(table, source, mode="append")
    _write(table.schema.empty_table(), target)
    for _ in range(2):
        store = daft.CheckpointStore((tmp_path / "batch").as_uri())
        rows = read_lance_changes(
            source, begin_version=1, end_version=2, rows_per_task=2, checkpoint=daft.CheckpointConfig(store, on="id")
        )
        assert _partitions(rows) == 5
        rows.select("id").write_lance(target, mode="append", checkpoint=daft.IdempotentCommit(store, "batch"))
    result = lance.dataset(target)
    assert result.version == 2
    assert result.to_table().sort_by("id").equals(table)


def test_retained_endpoints_after_history_cleanup(tmp_path: Path) -> None:
    uri = str(tmp_path / "tagged.lance")
    _write(pa.table({"id": [1]}), uri)
    lance.dataset(uri).tags.create("first", 1)
    for i in range(2, 6):
        _write(pa.table({"id": [i]}), uri, mode="append")
    lance.dataset(uri).cleanup_old_versions(
        older_than=datetime.timedelta(0), delete_unverified=True, error_if_tagged_old_versions=False
    )
    assert [v["version"] for v in lance.dataset(uri).versions()] == [1, 5]
    frame = read_lance_changes(uri, begin_version=1, end_version=5, rows_per_task=1)
    expected = pa.Table.from_batches(_pylance_batches(uri, 1, 5, "inserted"))
    assert _partitions(frame) == 1
    assert frame.to_arrow().sort_by("_rowid").equals(expected.sort_by("_rowid"))


def test_public_export() -> None:
    assert daft_lance.read_lance_changes is read_lance_changes
    assert "read_lance_changes" in daft_lance.__all__


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize(("begin", "end"), [(1, 2), (1, 3), (1, 4), (1, 5), (2, 5), (3, 5), (4, 5), (2, 2)])
def test_matches_pylance(versioned_uri: str, begin: int, end: int, mode: ChangeMode) -> None:
    batches = _pylance_batches(versioned_uri, begin, end, mode)
    actual = read_lance_changes(versioned_uri, begin_version=begin, end_version=end, mode=mode).to_arrow()

    if batches:
        expected = pa.Table.from_batches(batches)
        # Daft widens Arrow strings to large_string, so compare through the
        # same schema conversion the reader uses.
        assert actual.schema == convert_lance_schema(expected.schema).to_pyarrow_schema()
        assert _sorted_rows(actual) == _sorted_rows(expected)
    else:
        assert actual.num_rows == 0


@pytest.mark.parametrize(("begin", "end"), [(1, 2), (1, 3), (1, 4), (1, 5), (2, 5), (3, 5), (4, 5)])
def test_deleted_ids_match_begin_live_minus_end_live(versioned_uri: str, begin: int, end: int) -> None:
    expected = _live_rowids(versioned_uri, begin) - _live_rowids(versioned_uri, end)
    assert _deleted_ids(versioned_uri, begin, end) == expected


def test_result_schema_includes_row_metadata(versioned_uri: str) -> None:
    dataset_schema = lance.dataset(versioned_uri).schema
    meta_fields = [pa.field(name, pa.uint64()) for name in _ROW_META_NAMES]

    for mode in ("inserted", "updated"):
        arrow = read_lance_changes(versioned_uri, begin_version=1, end_version=5, mode=mode).to_arrow()
        expected = convert_lance_schema(pa.schema([*dataset_schema, *meta_fields])).to_pyarrow_schema()
        assert arrow.schema == expected

    deleted = read_lance_changes(versioned_uri, begin_version=1, end_version=5, mode="deleted").to_arrow()
    assert deleted.schema == convert_lance_schema(pa.schema([meta_fields[0]])).to_pyarrow_schema()


def test_equal_endpoints_return_empty_results(versioned_uri: str) -> None:
    for mode in _MODES:
        arrow = read_lance_changes(versioned_uri, begin_version=3, end_version=3, mode=mode).to_arrow()
        assert arrow.num_rows == 0

    inserted = read_lance_changes(versioned_uri, begin_version=3, end_version=3).to_arrow()
    assert inserted.schema.names[-3:] == _ROW_META_NAMES
    deleted = read_lance_changes(versioned_uri, begin_version=3, end_version=3, mode="deleted").to_arrow()
    assert deleted.schema.names == ["_rowid"]


def test_reversed_endpoints_raise(versioned_uri: str) -> None:
    with pytest.raises(ValueError, match="must be <="):
        read_lance_changes(versioned_uri, begin_version=4, end_version=2)


def test_begin_version_zero_raises(versioned_uri: str) -> None:
    with pytest.raises(ValueError, match="begin_version must be >= 1"):
        read_lance_changes(versioned_uri, begin_version=0, end_version=2)


def test_non_integer_versions_raise(versioned_uri: str) -> None:
    with pytest.raises(TypeError):
        read_lance_changes(versioned_uri, begin_version=True, end_version=2)
    with pytest.raises(TypeError):
        read_lance_changes(versioned_uri, begin_version=1.0, end_version=2)  # type: ignore[arg-type]


def test_unknown_mode_raises(versioned_uri: str) -> None:
    with pytest.raises(ValueError, match="mode must be one of"):
        read_lance_changes(versioned_uri, begin_version=1, end_version=2, mode="upserted")  # type: ignore[arg-type]


def test_unavailable_end_version_raises(versioned_uri: str) -> None:
    with pytest.raises(ValueError, match="was not found"):
        read_lance_changes(versioned_uri, begin_version=1, end_version=99)


def test_unavailable_begin_version_raises(tmp_path: Path) -> None:
    uri = str(tmp_path / "cleaned.lance")
    _write(pa.table({"id": [1, 2]}), uri)
    _write(pa.table({"id": [3]}), uri, mode="append")
    lance.dataset(uri).cleanup_old_versions(older_than=datetime.timedelta(0), delete_unverified=True)

    with pytest.raises(ValueError, match="was not found"):
        read_lance_changes(uri, begin_version=1, end_version=2)


def test_stable_row_ids_required(tmp_path: Path) -> None:
    uri = str(tmp_path / "unstable.lance")
    lance.write_dataset(pa.table({"id": [1]}), uri)
    lance.write_dataset(pa.table({"id": [2]}), uri, mode="append")

    with pytest.raises(ValueError, match="stable row ids"):
        read_lance_changes(uri, begin_version=1, end_version=2)
    with pytest.raises(ValueError, match="stable row ids"):
        read_lance_changes(uri, begin_version=1, end_version=2, mode="deleted")

    # An empty range compares nothing, so it needs no stable row ids.
    assert read_lance_changes(uri, begin_version=2, end_version=2).to_arrow().num_rows == 0


def test_insert_then_delete_is_not_reported_as_deleted(tmp_path: Path) -> None:
    uri = str(tmp_path / "insert_then_delete.lance")
    _write(pa.table({"id": [1, 2]}), uri)
    _write(pa.table({"id": [3, 4]}), uri, mode="append")
    ds = lance.dataset(uri)
    ds.delete("id = 3")

    # Row 3 was created and deleted inside the interval, so it never existed
    # at the begin version and is not a deletion of the whole range.
    assert _deleted_ids(uri, 1, 3) == set()
    assert _deleted_ids(uri, 2, 3) == _live_rowids(uri, 2) - _live_rowids(uri, 3)
    inserted = read_lance_changes(uri, begin_version=1, end_version=2, mode="inserted").to_arrow()
    assert sorted(_int_values(inserted["id"])) == [3, 4]


def test_delete_then_reinsert_reports_deletion_and_insertion(tmp_path: Path) -> None:
    uri = str(tmp_path / "delete_reinsert.lance")
    _write(pa.table({"key": ["x"]}), uri)
    old_rowid = next(iter(_live_rowids(uri, 1)))

    ds = lance.dataset(uri)
    ds.delete("key = 'x'")
    _write(pa.table({"key": ["x"]}), uri, mode="append")

    assert _deleted_ids(uri, 1, 3) == {old_rowid}

    inserted = read_lance_changes(uri, begin_version=1, end_version=3, mode="inserted").to_arrow()
    assert inserted["key"].to_pylist() == ["x"]
    # The re-inserted row gets a new id; restoring the business key is not a
    # restoration of the deleted row id.
    assert inserted["_rowid"].to_pylist() != [old_rowid]


def test_whole_fragment_deletion_matches_live_difference(tmp_path: Path) -> None:
    uri = str(tmp_path / "fragment_delete.lance")
    lance.write_dataset(pa.table({"id": [0, 1, 2, 3]}), uri, max_rows_per_file=2, enable_stable_row_ids=True)
    assert lance.dataset(uri).to_table().num_rows == 4
    assert len(lance.dataset(uri).get_fragments()) == 2

    lance.dataset(uri).delete("id < 2")

    expected = _live_rowids(uri, 1) - _live_rowids(uri, 2)
    assert expected == {0, 1}
    assert _deleted_ids(uri, 1, 2) == expected


def test_compaction_does_not_look_like_deletion(tmp_path: Path) -> None:
    uri = str(tmp_path / "compaction.lance")
    lance.write_dataset(pa.table({"id": [0, 1, 2, 3]}), uri, max_rows_per_file=2, enable_stable_row_ids=True)
    ds = lance.dataset(uri)
    ds.delete("id = 1")
    before_compaction = lance.dataset(uri).version
    deleted_before = _live_rowids(uri, 1) - _live_rowids(uri, before_compaction)
    assert deleted_before

    lance.dataset(uri).optimize.compact_files()
    after_compaction = lance.dataset(uri).version
    assert after_compaction > before_compaction

    # Rewriting fragments is invisible: no rows were deleted or inserted by
    # compaction itself, and earlier deletions keep their ids.
    for mode in _MODES:
        arrow = read_lance_changes(
            uri, begin_version=before_compaction, end_version=after_compaction, mode=mode, rows_per_task=1
        ).to_arrow()
        assert arrow.num_rows == 0
    assert _deleted_ids(uri, 1, after_compaction) == deleted_before


def test_commit_after_planning_does_not_change_results(versioned_uri: str) -> None:
    frame = read_lance_changes(versioned_uri, begin_version=1, end_version=2)
    _write(pa.table({"id": [6], "label": ["f"]}), versioned_uri, mode="append")
    assert lance.dataset(versioned_uri).version == 6

    actual = frame.to_arrow()
    expected = pa.Table.from_batches(_pylance_batches(versioned_uri, 1, 2, "inserted"))
    assert _sorted_rows(actual) == _sorted_rows(expected)
    assert 6 not in actual["id"].to_pylist()


def test_new_fragments_and_progress_only_update(tmp_path: Path) -> None:
    uri = str(tmp_path / "results.lance")
    _write(pa.table({"id": [1, 2]}), uri)
    fragments = lance.fragment.write_fragments(pa.table({"id": [3]}), uri)
    for version, added in [(1, fragments), (2, [])]:
        transaction = lance.Transaction(
            version,
            lance.LanceOperation.Update(new_fragments=added),
            transaction_properties={"source_version": str(version + 1)},
        )
        lance.LanceDataset.commit(uri, transaction)
    assert read_lance_changes(uri, begin_version=1, end_version=2).select("id").to_pylist() == [{"id": 3}]
    for mode in _MODES:
        assert read_lance_changes(uri, begin_version=2, end_version=3, mode=mode).to_pylist() == []


def test_namespace_context_reconstruction(tmp_path: Path) -> None:
    root = tmp_path / "namespace_root"
    root.mkdir()
    uri = str(root / "tbl.lance")
    _write(pa.table({"id": [1, 2]}), uri)
    _write(pa.table({"id": [3]}), uri, mode="append")

    ns: dict[str, Any] = {"namespace_impl": "dir", "namespace_properties": {"root": str(root)}}
    frame = read_lance_changes(table_id=["tbl"], begin_version=1, end_version=2, **ns)
    # A commit after planning must not leak into the namespace-addressed read.
    _write(pa.table({"id": [4]}), uri, mode="append")
    actual = frame.to_arrow()

    assert sorted(_int_values(actual["id"])) == [3]
    assert actual.schema.names[-3:] == _ROW_META_NAMES


@pytest.mark.parametrize("rows_per_task", [None, 1])
def test_namespace_table_is_resolved_once_per_read(tmp_path: Path, rows_per_task: int | None) -> None:
    """Planning resolves a namespace table; neither endpoint nor the task describes it again."""
    from lance.namespace import DirectoryNamespace

    from daft_lance.namespace import get_or_create_namespace
    from daft_lance.utils import construct_lance_dataset_handle

    root = tmp_path / "namespace_root"
    root.mkdir()
    uri = str(root / "tbl.lance")
    _write(pa.table({"id": [1, 2]}), uri)
    _write(pa.table({"id": [3, 4]}), uri, mode="append")

    ns: dict[str, Any] = {
        "namespace_impl": "dir",
        "namespace_properties": {"root": str(root), "ops_metrics_enabled": "true"},
    }
    client = get_or_create_namespace(ns["namespace_impl"], ns["namespace_properties"])

    assert isinstance(client, DirectoryNamespace)

    def describes() -> int:
        return client.retrieve_ops_metrics().get("describe_table", 0)

    client.reset_ops_metrics()
    construct_lance_dataset_handle(None, table_id=["tbl"], **ns)
    one_handle = describes()
    assert one_handle > 0

    client.reset_ops_metrics()
    frame = read_lance_changes(table_id=["tbl"], begin_version=1, end_version=2, rows_per_task=rows_per_task, **ns)
    assert describes() == one_handle
    assert sorted(_int_values(frame.to_arrow()["id"])) == [3, 4]
    assert describes() == one_handle
