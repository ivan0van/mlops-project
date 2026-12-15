import argparse
import csv
import html
import json
from itertools import batched
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time

import faiss
import numpy as np

from download import prepare
from encoder import Encoder


def clean(text):
    text = re.sub(r"(?<!&)#(\d+);", r"&#\1;", text)
    return " ".join(html.unescape(text.replace("\\", " ")).split())


def articles(limit):
    seen = set()
    with Path("artifacts/train.csv").open(newline="", encoding="utf-8") as data:
        for article_id, (_, title, description) in enumerate(csv.reader(data), 1):
            title, text = clean(title), clean(description)
            key = text.casefold()
            if key and key not in seen:
                seen.add(key)
                yield {"id": article_id, "title": title, "text": text}
                if len(seen) == limit:
                    return
    raise ValueError(f"only {len(seen)} distinct descriptions")


def build(limit, dest):
    if limit < 5 or dest.exists():
        raise ValueError("use at least five items and a new output directory")
    prepare()
    start = time.perf_counter()
    encoder = Encoder()
    index = faiss.IndexIDMap2(faiss.IndexFlatIP(256))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "catalog"
        folder.mkdir()
        with (folder / "articles.jsonl").open("w", encoding="utf-8") as catalog:
            for batch in batched(articles(limit), 256):
                vectors = encoder.encode([row["text"] for row in batch])
                index.add_with_ids(vectors, np.array([row["id"] for row in batch], dtype=np.int64))
                for row in batch:
                    print(json.dumps(row, ensure_ascii=False), file=catalog)
        unique = np.unique(faiss.vector_to_array(index.id_map)).size
        assert index.ntotal == unique == limit
        file = folder / "news.faiss"
        faiss.write_index(index, str(file))
        print(f"vectors={index.ntotal} d={index.d} unique={unique} index_bytes={file.stat().st_size} seconds={time.perf_counter()-start:.2f}")
        folder.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("limit", type=int)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    build(args.limit, args.dest)
