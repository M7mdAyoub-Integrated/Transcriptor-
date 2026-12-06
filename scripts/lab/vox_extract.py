"""VoxConverse parquet shard -> one audio file per recording + refs.json {name: [[start, end, speaker], ...]}.
Run in a throw-away environment:  uv run --with pyarrow python -I scripts/lab/vox_extract.py <shard.parquet> <out dir>"""
import json
import pathlib
import sys

import pyarrow.parquet as pq

src, out = sys.argv[1], pathlib.Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
refs, n = {}, 0
for batch in pq.ParquetFile(src).iter_batches(batch_size=2):
    for row in batch.to_pylist():
        name = f"{out.name}_{n:03d}"
        (out / f"{name}.bin").write_bytes(row["audio"]["bytes"])
        refs[name] = sorted(zip(row["timestamps_start"], row["timestamps_end"], row["speakers"]))
        n += 1
(out / "refs.json").write_text(json.dumps(refs))
print(n, "recordings")
