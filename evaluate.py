"""Rebuild the benchmark samples and evaluate released and cached representations."""

import argparse
import csv
import io
import json
import random
from functools import cache
from zipfile import ZipFile

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from fetch import CACHE, MODELS, PROMPTS, RAW, ROOT, definitions

SEED = 20261226
DRAWS = 50
GRAPHS = ("prone", "n2v-sg")


def reference(name, archive=RAW / "reference.zip"):
    with ZipFile(archive) as z:
        (path,) = [p for p in z.namelist() if p.partition("/")[2] == name]
        return z.read(path)


def shifts(archive):
    data = reference("eval/data/semshift/shift_summary.tsv", archive)
    return [
        (r["Source"], r["Target"])
        for r in csv.DictReader(io.StringIO(data.decode()), delimiter="\t")
    ]


def inventories(all_terms):
    def graph(name):
        return json.loads(reference(f"data/graphs/{name}.json"))["concept_ids"]

    full, overlap, affix = map(graph, ("fullfams", "overlapfams", "affixfams"))
    restricted = [c for c in full if c in overlap]
    assert set(restricted) <= affix.keys()
    seen = graph("clics4").keys() | graph("clips").keys()
    assert seen <= set(all_terms)
    return {
        "ids": restricted,
        "seen": sorted(seen),
        "unseen": [c for c in all_terms if c not in seen],
        "all": all_terms,
    }


def draw(terms, pairs, seed, repeats=DRAWS):
    rng = random.Random(seed)
    vocab = set(terms)
    valid = [(a, b) for a, b in pairs if a in vocab and b in vocab]
    controls = [
        [(rng.choice(terms), rng.choice([a, b])) for a, b in valid]
        for _ in range(repeats)
    ]
    return {"seed": seed, "terms": terms, "positive": valid, "controls": controls}


def ratings(rows):
    return {
        (r["CONCEPT_1"], r["CONCEPT_2"]): float(r["mean"])
        for r in rows
        if r["CONCEPT_1"] != r["CONCEPT_2"]
    }


def eat(rows):
    visited = set()
    overflow = ""
    edges = []
    for r in rows:
        source = r["CONCEPTICON_GLOSS"]
        for edge in r["EDGES"].split(";") if r["EDGES"] else []:
            if ":" not in edge:
                overflow = edge.replace("&#39", "'")
                continue
            target, weight = edge.split(":")
            target = overflow + target
            overflow = ""
            if int(weight) > 5 and target not in visited:
                edges.append((source, target))
        visited.add(source)
    return edges


def sources():
    rows = list(
        csv.DictReader(io.StringIO(reference("eval/data/msl/multisimlex.csv").decode()))
    )
    for r in rows:
        assert (
            abs(sum(map(float, list(r.values())[3:-1])) / 9 - float(r["mean"])) < 1e-12
        )
    m = ratings(rows)
    with (RAW / "Kiss-1973-EAT.tsv").open(encoding="utf-8") as f:
        stimuli = list(csv.DictReader(f, delimiter="\t"))
    assert len({r["CONCEPTICON_ID"] for r in stimuli}) == len(stimuli)
    edges = eat(stimuli)
    print(
        "LSIM rows, self, ordered, unordered",
        len(rows),
        sum(r["CONCEPT_1"] == r["CONCEPT_2"] for r in rows),
        len(m),
        len(set(map(frozenset, m))),
    )
    print("WA stimuli, retained", len(stimuli), len(edges))
    return m, edges


def subset(pairs, vocab):
    return [(a, b) for a, b in pairs if a in vocab and b in vocab]


def sample(vocab, m, edges, controls):
    ls = subset(m, vocab)
    wa = subset(edges, vocab)
    return {
        "ls": ls,
        "ratings": [m[p] for p in ls],
        "positive": wa,
        "controls": controls,
    }


def normalized(x):
    x = np.asarray(x, dtype=float)
    scale = np.linalg.norm(x, axis=1, keepdims=True)
    assert np.isfinite(x).all() and (scale > 0).all()
    return x / scale


def pair_cos(x, pairs):
    # Unit vectors. Bound temporary memory even for 2,560-dimensional inputs.
    return np.concatenate(
        [
            np.einsum("ij,ij->i", x[a], x[b])
            for a, b in (pairs[i : i + 512].T for i in range(0, len(pairs), 512))
        ]
    )


def scores(pos, neg):
    # Only the literal graph run has more positives than controls.
    x = np.r_[pos, neg][:, None]
    y = np.repeat([1, 0], [len(pos), len(neg)])
    return LogisticRegression().fit(x, y).score(x, y), roc_auc_score(y, x[:, 0])


@cache
def graph_vectors(name):
    path = f"eval/data/transductive-embeddings/full-affix/{name}.json"
    return json.loads(reference(path))["embeddings"]


def models(args, terms):
    if "graphs" in args.models:
        for name in GRAPHS:
            data = graph_vectors(name)
            yield name, "original", list(data), normalized(list(data.values()))
    for key in args.models:
        if key == "graphs":
            continue
        name = MODELS[key][0].split("/")[-1]
        for condition in ["plain"] if key == "mpnet" else args.conditions:
            x = np.load(CACHE / f"{name}-{condition}.npy")
            assert x.shape == (
                len(terms),
                {"mpnet": 768, "0.6B": 1024, "4B": 2560}[key],
            )
            if key == "mpnet":
                yield name, "original", terms, normalized(x)
                root = "src/conceptembeddings/modelweights/"
                assert reference(root + "encoder.txt").decode().strip() == name
                w = np.loadtxt(io.BytesIO(reference(root + "weights.txt")))
                yield "Rubehn", "original", terms, normalized(x.astype(float) @ w.T)
            else:
                for d in sorted(
                    {x.shape[1] if s == "native" else int(s) for s in args.dimensions}
                ):
                    yield name, condition, terms, normalized(x[:, :d])


def benchmark(terms):
    m, edges = sources()
    pairs = shifts(RAW / "reference.zip")
    for i, (label, vocab) in enumerate(inventories(terms).items()):
        shift = draw(vocab, pairs, SEED + i)
        controls = draw(vocab, edges, SEED + 4 + i)["controls"]
        yield label, shift, sample(set(vocab), m, edges, controls)
        if label == "ids":
            # The released graph evaluator restricts controls but uses all
            # dictionary keys for LSIM and WA positives.
            for name in GRAPHS:
                keys = graph_vectors(name).keys()
                yield name, shift, sample(keys, m, edges, controls)


def evaluate(matrix, terms, shift, wa):
    loc = {t: i for i, t in enumerate(terms)}

    def cos(pairs):
        return pair_cos(matrix, np.array([(loc[a], loc[b]) for a, b in pairs]))

    result = {
        "lsim_n": len(wa["ls"]),
        "lsim": spearmanr(wa["ratings"], cos(wa["ls"])).statistic,
    }
    for task, data in (("shift", shift), ("wa", wa)):
        pos = cos(data["positive"])
        neg = cos([p for block in data["controls"] for p in block]).reshape(DRAWS, -1)
        result[task + "_n"] = len(pos)
        result[task + "_controls"] = neg.shape[1]
        values = np.array([scores(pos, c) for c in neg])
        for metric, column in zip(("accuracy", "auc"), values.T):
            result[f"{task}_{metric}"] = column.mean()
            result[f"{task}_{metric}_sd"] = column.std(ddof=1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", nargs="+", choices=["graphs", *MODELS], default=["graphs", "mpnet"]
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=["plain", *PROMPTS],
        default=["plain", *PROMPTS],
    )
    parser.add_argument(
        "--dimensions",
        nargs="+",
        choices=["128", "256", "512", "1024", "native"],
        default=["256", "native"],
    )
    parser.add_argument("--output", default="scores.csv")
    args = parser.parse_args()
    terms = [r[1] for r in definitions()]
    samples = list(benchmark(terms))
    rows = []
    for name, condition, vocab, matrix in models(args, terms):
        print(name, condition, matrix.shape, flush=True)
        for label, shift, wa in samples:
            if label in GRAPHS and label != name:
                continue
            if name in GRAPHS and label not in ("ids", name):
                continue
            row = {
                "model": name,
                "condition": condition,
                "dim": matrix.shape[1],
                "inventory": "literal" if label == name else label,
            }
            rows.append({**row, **evaluate(matrix, vocab, shift, wa)})
    with (ROOT / args.output).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
