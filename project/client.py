import argparse
import json
from pathlib import Path

import tritonclient.http as http

from encoder import Encoder


def read_catalog(folder):
    with (folder / "articles.jsonl").open(encoding="utf-8") as stream:
        rows = (json.loads(line) for line in stream)
        return {row["id"]: row for row in rows}


def neighbors(server, vector):
    request = http.InferInput("EMBEDDING", vector.shape, "FP32")
    request.set_data_from_numpy(vector)
    result = server.infer("search", [request]).as_numpy("NEIGHBOR_IDS")
    if result.dtype.name != "int64" or result.shape != (5,):
        raise ValueError("unexpected NEIGHBOR_IDS")
    return result.tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("text")
    parser.add_argument("--catalog", type=Path, default=Path("artifacts/full"))
    parser.add_argument("--url", default="localhost:18004")
    args = parser.parse_args()
    catalog = read_catalog(args.catalog)
    vector, = Encoder().encode([args.text])
    with http.InferenceServerClient(args.url) as server:
        for article_id in neighbors(server, vector):
            print(article_id, catalog[article_id]["text"])
