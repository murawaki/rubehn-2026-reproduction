# Reproducing Rubehn (2026) and comparing definition encoders

This package reproduces Tables 2 and 3 of Arne Rubehn’s [*Inductive Learning of Concept Embeddings from Cross-Linguistic Colexification Patterns with Textual Attributes*](https://arxiv.org/abs/2610.22638v1). It also evaluates Qwen3 definition embeddings on the same lexical similarity (LSIM), semantic shift (SemShift) and word association (WA) samples. It uses the released projection and graph vectors without training.

## Run

Use [uv](https://docs.astral.sh/uv/) and curl from this directory. The lock targets Python 3.12. The initial setup and downloads require network access. Check the data terms below before downloading.

### Published systems

```sh
uv sync --locked
uv run --locked python fetch.py --models mpnet
uv run --locked python encode.py mpnet --device cpu
uv run --locked python evaluate.py --output scores-paper.csv
```

This evaluates MPNet, its released projection (labelled `Rubehn`), ProNE and Node2Vec skip-gram. For graphs alone, run `fetch.py` without arguments and `evaluate.py --models graphs`. No encoder is needed for graphs.

### Small Qwen comparison without 4B

After setup, these commands also work independently of MPNet. They cover unprompted definitions and all four fixed instructions at 256 and 1,024 dimensions.

```sh
uv run --locked python fetch.py --models 0.6B
uv run --locked python encode.py 0.6B --device cpu --batch-size 8
uv run --locked python evaluate.py --models 0.6B --output scores-small.csv
```

To include the published systems after running both sets of commands, use `--models graphs mpnet 0.6B` in the final evaluation. For a shorter run, pass `--conditions plain colexification` to **both** the Qwen encoding and evaluation commands.

### Both sizes and all prefix widths

After the preceding runs, add the larger encoder and rescore all systems.

```sh
uv run --locked python fetch.py --models 4B
uv run --locked python encode.py 4B --device cuda --batch-size 32
uv run --locked python evaluate.py --models graphs mpnet 0.6B 4B \
    --dimensions 128 256 512 1024 native --output scores-all.csv
```

CPU is supported throughout. Change `--device` to `cpu` and reduce batch size if needed. The 4B model is slow on CPU and its FP32 parameters alone require roughly 16 GB. The reference runs used Ubuntu 22.04, Python 3.12.3, an NVIDIA RTX A6000 (48 GB), driver 550.54.14, PyTorch 2.6.0+cu124 and batch size 32. Hardware and batch size can affect rounding.

## Inputs and outputs

- `fetch.py` checks SHA-256 on new and existing files in `data/` and `models/`. It always fetches the benchmarks and release, and only the requested encoders. `models.sha256` lists the exact inference files and model cards.
- `encode.py` uses SentenceTransformers 5.1.2, Transformers 4.57.6, seed 20261226 and FP32 without quantization. Input is the unmodified English definition in Concepticon TSV order, without a gloss. MPNet uses mean pooling (768 dimensions), Qwen last-token pooling (1,024 or 2,560). Both use the released L2 normalization module. Qwen receives either the definition alone or `Instruct: {instruction}\nQuery:{definition}` with a real newline and no space after the second colon. Both endpoints receive the same [instruction](instructions.json).
- Each `cache/<model>-<condition>.npy` contains 4,033 native-width vectors. Existing files are reused by name. Remove affected files before changing inputs or inference settings. Evaluation reads these arrays offline and normalizes each selected prefix again in float64. Native widths are evaluated once. The released projection multiplies MPNet rows by the transposed weight matrix before normalization.
- `evaluate.py` replaces the requested CSV (default `scores.csv`). Each row identifies model, condition, dimension and inventory. `lsim` is Spearman ρ. For each binary task, `_n` counts positives, `_controls` counts controls per draw, `_accuracy` and `_auc` are means and `_sd` denotes sample standard deviation over draws. `lsim_n` counts rated pairs. The [reference CSV](reference.csv) contains archived scores for the default widths. The wider sweep originally covered SemShift only at the extra widths. The script also computes LSIM and WA there for convenience.

## Reading the results

Scores below are LSIM ρ / SemShift accuracy / WA accuracy. The first seven rows reproduce the paper at its printed precision. Qwen and the common graph rows are additional comparisons.

| Table | System | Inventory | Published | Reference run |
|---|---|---|---|---|
| 2 | ProNE | literal | .72 / .83 / .79 | .7169 / .8342 / .7867 |
| 2 | Node2Vec | literal | .69 / .83 / .78 | .6905 / .8340 / .7755 |
| 2 | Projection | ids | .57 / .80 / .82 | .5693 / .8016 / .8201 |
| 2 | MPNet | ids | .49 / .74 / .81 | .4917 / .7402 / .8137 |
| 3 | Projection | seen | .57 / .79 / .81 | .5727 / .7905 / .8093 |
| 3 | Projection | unseen | .59 / .81 / .79 | .5866 / .8124 / .7916 |
| 3 | Projection | all | .59 / .78 / .79 | .5938 / .7844 / .7947 |
| — | ProNE | ids | — | .7370 / .8342 / .8253 |
| — | Node2Vec | ids | — | .7329 / .8340 / .8105 |
| — | Qwen 0.6B plain, native | ids | — | .4124 / .7646 / .7981 |
| — | Qwen 0.6B colexification, native | ids | — | .4526 / .8006 / .8318 |
| — | Qwen 4B colexification, native | ids | — | .6073 / .7993 / .8492 |

### Literal and common coverage

| Inventory | Concepts | LSIM | SemShift positives | WA positives | WA controls |
|---|---:|---:|---:|---:|---:|
| ids | 888 | 156 | 130 | 346 | 346 |
| seen | 1,728 | 318 | 352 | 1,064 | 1,064 |
| unseen | 2,305 | 44 | 25 | 109 | 109 |
| all | 4,033 | 538 | 547 | 1,647 | 1,647 |
| literal (graphs only) | 1,246 keys | 265 | 130 | 743 | 346 |

For Table 2, the released evaluator uses all available graph keys for LSIM and WA positives, while SemShift and WA controls use the restricted IDS vocabulary. This changes both coverage and WA class balance. Use `literal` for those two graph rows and `ids` for the text systems. For a common comparison use `ids` for **every** system. Graphs are omitted from the other inventories.

IDS intersects the released full and overlap family graphs in full-graph order. All these concepts occur in the affix graph. Seen is the sorted union of CLICS4 and CLIPS graph keys. Unseen is its complement in Concepticon order. Seen status concerns graph training. Both endpoints must qualify, so only the full inventory includes mixed seen/unseen pairs among the three Table 3 inventories.

### Scoring conventions

- **LSIM** uses the release’s mapped Multi-SimLex CSV and its nine-language mean (English excluded). Self-pairs are dropped and reverse ordered pairs retained. Spearman correlation compares ratings with cosine.
- **SemShift** uses the ordered pairs in the released DatSemShift summary. Its extraction keeps mapped examples with different source and target language names. This criterion alone does not establish historical change. Counts and shift types do not weight scores.
- **WA** reads the NoRaRe Edinburgh Associative Thesaurus in file order. It uses stimulus glosses and literal response labels, keeps weights above five and skips targets already visited as stimuli. Self-links can remain.
- **Binary tasks** use 50 replacement draws shared across systems. The paper’s draws were unavailable. Our Python random seeds are 20261226–20261229 for SemShift and 20261230–20261233 for WA, in ids, seen, unseen, all order. For each eligible positive, sample a uniform vocabulary item then a random endpoint of the positive. Keep duplicates, self-pairs and accidental positives. Fit scikit-learn’s default logistic regression on cosine and score accuracy on those same examples for each draw. This measures in-sample discrimination. Supplementary ROC-AUC uses cosine directly.

## Attribution and use

- [Rubehn’s v2.0.1 release](https://github.com/calc-project/concept-embeddings/tree/471d0e74ee092c3915f6d9d8c2bfe88ad329e854) supplies graph inventories, full-affix embeddings, projection weights and prepared [Multi-SimLex](https://multisimlex.com/) and [DatSemShift](https://datsemshift.ru/) files. Its software metadata lists MIT. Check the original resource terms separately before redistributing data or parameters.
- [Concepticon 3.4.0](https://github.com/concepticon/concepticon-data/tree/918bc44e123952a6ab5733be36c2d463799c23b4) (List et al., CC BY 4.0) supplies definitions. [NoRaRe 1.0.1](https://github.com/concepticon/norare-data/tree/4d6090515ea5422570ed62651ec58240b2a5e66a/datasets/Kiss-1973-EAT) (CC BY-NC 4.0) supplies the automatic mapping of Kiss et al. (1973).
- Model cards for [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/tree/e8c3b32edf5434bc2275fc9bab85f82640a19130), [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3) and [Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B/tree/5cf2132abc99cad020ac570b19d031efec650f2b) list Apache 2.0. All third-party resources are downloaded separately. Please cite the paper and the resources you use.
