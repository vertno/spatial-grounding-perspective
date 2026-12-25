"""Decode the MultihopSpatial image shards and convert the tagged training questions."""

import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from prepare_data import to_grpo_format


def main():
    snapshot_download(
        "etri-vilab/MultihopSpatial",
        repo_type="dataset",
        local_dir=".",
        revision="6c962f5227acc133d2196cbf89f09441c7ccb703",
        allow_patterns=[
            "data/multihop_train_6791.json",
            "data/multihop_test_4500.json",
            "parquet/train-00000-of-00001.parquet",
            "parquet/test-00000-of-00001.parquet",
        ],
    )
    images = Path("data/images")
    images.mkdir(exist_ok=True)
    for split, n in [("train", 6791), ("test", 4500)]:
        rows = json.loads(Path(f"data/multihop_{split}_{n}.json").read_bytes())
        filenames = {q["id"]: q["image_path"] for q in rows}
        shard = pq.ParquetFile(f"parquet/{split}-00000-of-00001.parquet")
        for batch in shard.iter_batches(batch_size=16, columns=["id", "image"]):
            for row in batch.to_pylist():
                name = Path(filenames[row["id"]]).name
                (images / name).write_bytes(row["image"]["bytes"])
        if split == "train":
            with open("data/multihop_train_6791_grpo.json", "w", encoding="utf8") as out:
                json.dump(to_grpo_format(rows), out, ensure_ascii=False)


if __name__ == "__main__":
    main()
