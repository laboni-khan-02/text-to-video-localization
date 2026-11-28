"""Final temporal evaluation and known-video search."""

import json
from pathlib import Path

import torch

from .alignment import load_adapter
from .data import FeatureBank, pooled_text
from .inference import predict, export_predictions
from .metrics import evaluate_predictions
from .phase2_buckets import ProductBucketIndex
from .retrieval import encode, retrieve
from .runtime import cuda, load_model, load_rows, load_split


def evaluate(config, split="validation", checkpoint=None):
    device = cuda(config)
    rows, candidates = load_split(config, split)
    bank = FeatureBank(config, rows)
    model = load_model(config, device, checkpoint)
    predictions = predict(model, rows, candidates, bank, config, device)
    metrics, _ = evaluate_predictions(rows, predictions)
    output = Path(config.output_dir).parent / 'evaluation' / Path(checkpoint or config.checkpoint).parent.name
    output.mkdir(parents=True, exist_ok=True)
    export_predictions(output / f'{split}.predictions.jsonl', rows, predictions)
    (output / f'{split}.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps(metrics, indent=2))
    return metrics


@torch.inference_mode()
def search(config, split="validation", qid=None, checkpoint=None):
    device = cuda(config)
    rows = load_rows(config, split)
    row = rows[0] if qid is None else next(r for r in rows if r['qid'] == qid)
    query = {key: row[key] for key in ('qid', 'query', 'vid', 'duration')}
    adapter = load_adapter(config, device)
    encoded = encode(adapter, pooled_text(config, row), device, config.encode_batch_size, text=True)[0]
    index = ProductBucketIndex.load(Path(config.index_root) / f'{split}.index.npz')
    _, windows, _ = retrieve(index, encoded, query, config)
    candidates = {query['qid']: {'windows': windows}}
    model = load_model(config, device, checkpoint)
    predictions = predict(model, [query], candidates, FeatureBank(config, [query]), config, device)
    print(json.dumps({**query, 'predicted_windows': predictions[query['qid']]}, indent=2))
