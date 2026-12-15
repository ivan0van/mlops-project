import argparse
import json
from pathlib import Path

import numpy as np
from tritonclient.utils import InferenceServerException
import tritonclient.http as http

from client import neighbors, read_catalog
from encoder import Encoder


def check(folder, url, expected_size):
    catalog = read_catalog(folder)
    assert len(catalog) == expected_size
    encoder = Encoder()
    queries = json.loads(Path("queries.json").read_text())
    known_texts = {row["text"].casefold() for row in catalog.values()}
    query_set = [q for q in queries if q["expected"] in catalog]
    assert query_set
    if expected_size == 100000:
        assert len(query_set) == len(queries) >= 10
    assert all(q["query"].casefold() not in known_texts for q in query_set)
    eligible = list(catalog)
    self_ids = [eligible[i] for i in np.linspace(0, len(eligible) - 1, 12, dtype=int)]
    checked = []
    results = []
    with http.InferenceServerClient(url) as server:
        assert server.is_model_ready("search")
        try:
            neighbors(server, np.ones(255, dtype=np.float32))
        except InferenceServerException as exc:
            if "shape" not in str(exc).lower():
                raise
            print("invalid dimension rejected:", exc)
        else:
            raise AssertionError("server accepted 255 coordinates")
        for article_id in self_ids:
            vector, = encoder.encode([catalog[article_id]["text"]])
            ids = neighbors(server, vector)
            assert ids[0] == article_id and set(ids) <= catalog.keys(), (article_id, ids)
            checked.append(article_id)
        for q in query_set:
            vector, = encoder.encode([q["query"]])
            ids = neighbors(server, vector)
            assert len(set(ids)) == 5 and set(ids) <= catalog.keys()
            results.append({**q, "ids": ids, "hit": q["expected"] in ids,
                            "texts": [catalog[i]["text"] for i in ids]})
    hits = sum(r["hit"] for r in results)
    print(f"self={len(checked)}/{len(self_ids)} Hit@5={hits}/{len(results)}={hits/len(results):.3f}")
    return {"size": expected_size, "self_ids": checked, "hits": hits, "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, default=Path("artifacts/full"))
    parser.add_argument("--size", type=int, default=100000)
    parser.add_argument("--url", default="localhost:18004")
    parser.add_argument("--output", type=Path, default=Path("artifacts/check.json"))
    args = parser.parse_args()
    report = check(args.catalog, args.url, args.size)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
