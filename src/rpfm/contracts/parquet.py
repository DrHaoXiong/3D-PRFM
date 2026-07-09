from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

from rpfm.errors import DependencyUnavailableError

from .schema import SCHEMA_VERSION, TABLE_CONTRACTS, validate_records


def write_parquet(
    table_name: str, records: Iterable[Mapping[str, object]], output_path: str | Path
) -> None:
    rows = list(records)
    validate_records(table_name, rows)
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise DependencyUnavailableError(
            "Parquet I/O requires pyarrow; install the declared project dependencies"
        ) from exc
    if rows:
        table = pa.Table.from_pylist(rows)
    else:
        table = pa.table(
            {column: pa.array([], type=pa.null()) for column in TABLE_CONTRACTS[table_name]}
        )
    metadata = dict(table.schema.metadata or {})
    metadata[b"rpfm_table"] = table_name.encode("utf-8")
    metadata[b"rpfm_schema_version"] = SCHEMA_VERSION.encode("utf-8")
    table = table.replace_schema_metadata(metadata)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
