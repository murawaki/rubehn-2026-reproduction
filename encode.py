"""Cache normalized native-width vectors in Concepticon row order."""

import argparse

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from fetch import CACHE, MODELS, PROMPTS, ROOT, definitions


def load_model(name, device):
    torch.manual_seed(20261226)
    torch.set_float32_matmul_precision("highest")
    model = SentenceTransformer(
        str(ROOT / "models" / name),
        device=device,
        local_files_only=True,
        model_kwargs={"torch_dtype": torch.float32},
    )
    assert model.default_prompt_name is None
    assert next(model.parameters()).dtype == torch.float32
    return model


def encode(model, texts, condition, batch_size):
    prompt = None if condition == "plain" else f"Instruct: {PROMPTS[condition]}\nQuery:"
    inputs = [(prompt or "") + text for text in texts]
    lengths = model.tokenizer(inputs, truncation=False)["input_ids"]
    if max(map(len, lengths)) > model.max_seq_length:
        raise ValueError("An input exceeds the model context.")
    # The published SentenceTransformers modules include pooling and Normalize.
    x = model.encode(
        texts,
        prompt=prompt,
        batch_size=batch_size,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    assert x.dtype == np.float32 and len(x) == len(texts)
    assert np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--conditions", nargs="+", choices=["plain", *PROMPTS])
    args = parser.parse_args()
    name = MODELS[args.model][0].split("/")[-1]
    conditions = args.conditions or (
        ["plain"] if args.model == "mpnet" else ["plain", *PROMPTS]
    )
    if args.model == "mpnet" and conditions != ["plain"]:
        parser.error("MPNet uses plain definitions only.")
    texts = [row[2] for row in definitions()]
    CACHE.mkdir(exist_ok=True)
    model = None
    for condition in conditions:
        path = CACHE / f"{name}-{condition}.npy"
        if path.exists():
            print("Reusing", path.name)
            continue
        if model is None:
            model = load_model(name, args.device)
        vectors = encode(model, texts, condition, args.batch_size)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, vectors)
        tmp.replace(path)


if __name__ == "__main__":
    main()
