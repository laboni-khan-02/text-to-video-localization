"""Configuration, CUDA initialization, and saved weights."""

import json
import os
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .data import load_annotations
from .phase3_localizer import BoundaryLocalizer


def settings(path):
    path = Path(path).resolve()
    values = json.loads(path.read_text())
    if values.get('localizer_features', 'clip') not in ('adapter', 'clip'):
        raise ValueError('localizer_features must be adapter or clip')
    for key in ('candidate_dir', 'output_dir', 'feature_root', 'annotation_root',
                'index_root', 'adapter_checkpoint', 'checkpoint'):
        values[key] = str((path.parent / values[key]).resolve())
    return SimpleNamespace(**values)


def cuda(config):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; use the working GPU terminal.')
    torch.set_num_threads(config.cpu_threads)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    return torch.device('cuda')


def load_rows(config, split):
    names = {'train': 'highlight_train_release.jsonl',
             'validation': 'highlight_val_release.jsonl', 'test': 'highlight_test_with_gt.jsonl'}
    return load_annotations(Path(config.annotation_root) / names[split])


def load_split(config, split):
    rows = load_rows(config, split)
    records = load_annotations(Path(config.candidate_dir) / f'{split}.candidates.jsonl')
    candidates = {r['qid']: r for r in records}
    if len(candidates) != len(records) or set(candidates) != {r['qid'] for r in rows}:
        raise ValueError('Candidates must contain each split query exactly once.')
    if any(candidates[r['qid']]['vid'] != r['vid'] for r in rows):
        raise ValueError('Candidate and annotation videos differ.')
    return rows, candidates


def make_model(config):
    return BoundaryLocalizer(config.input_dim, config.hidden_dim, config.heads,
                             config.dropout, config.quality_hidden_dim, config.cross_attention_layers)


def load_model(config, device, checkpoint=None):
    saved = torch.load(checkpoint or config.checkpoint, map_location='cpu', weights_only=True)
    model = make_model(config).to(device)
    model.load_state_dict(saved['model_state'], strict=True)
    return model.eval()
