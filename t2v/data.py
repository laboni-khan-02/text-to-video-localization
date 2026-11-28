"""Load CLIP arrays, select observed features inside a crop, and pad batches."""

import json
from pathlib import Path

import numpy as np
import torch


def load_annotations(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def clip_labels(bounds, targets, boundary_margin=2.):
    centers = bounds.mean(1)
    positive = np.zeros(len(bounds), dtype=bool)
    ambiguous = np.zeros(len(bounds), dtype=bool)
    for start, end in targets:
        positive |= (centers >= start) & (centers < end)
        ambiguous |= (centers >= start - boundary_margin) & (centers < end + boundary_margin)
    return positive, positive | ~ambiguous


def crop_features(record, tokens, window):
    start, end = window[:2]
    bounds = record['bounds']
    centers = bounds.mean(1)
    keep = (centers >= start) & (centers < end)
    if not keep.any():  # A sub-bin crop can overlap a bin without containing its center.
        keep = (bounds[:, 1] > start) & (bounds[:, 0] < end)
    if not keep.any():  # Do not invent observations in missing feature tails.
        return None
    return {'video': torch.from_numpy(record['video'][keep]),
            'tokens': torch.from_numpy(tokens),
            'positions': torch.from_numpy(np.clip((centers[keep] - start) / (end - start), 0, 1).astype(np.float32))}


def load_video(config, row):
    with np.load(Path(config.feature_root) / 'clip' / f"{row['vid']}.npz") as data:
        video = data['features'].astype(np.float32)
    expected = int(np.ceil(row['duration'] / config.cadence_seconds))
    if not 0 <= expected - len(video) <= config.max_missing_tail_bins:
        raise ValueError(f"Feature cadence mismatch: {row['vid']}")
    starts = np.arange(len(video)) * config.cadence_seconds
    bounds = np.stack([starts, np.minimum(starts + config.cadence_seconds, row['duration'])], axis=1)
    return {'video': video, 'bounds': bounds}


def pooled_text(config, row):
    with np.load(Path(config.feature_root) / 'clip_text' / f"qid{row['qid']}.npz") as data:
        return data['pooler_output'].astype(np.float32).reshape(-1)


class FeatureBank:
    def __init__(self, config, rows):
        root = Path(config.feature_root)
        self.videos, self.tokens = {}, {}
        for row in rows:
            if row['vid'] not in self.videos:
                self.videos[row['vid']] = load_video(config, row)
            with np.load(root / 'clip_text' / f"qid{row['qid']}.npz") as data:
                self.tokens[row['qid']] = data['last_hidden_state'].astype(np.float32)

        if getattr(config, 'localizer_features', 'clip') == 'adapter':
            # Freeze and cache the same adapter representations used by retrieval.
            from .alignment import load_adapter
            from .retrieval import encode
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA is required for frozen adapter features.')
            device = torch.device('cuda')
            adapter = load_adapter(config, device)
            adapter.requires_grad_(False)
            for record in self.videos.values():
                record['video'] = encode(adapter, record['video'], device, config.encode_batch_size)
            for qid, tokens in self.tokens.items():
                self.tokens[qid] = encode(adapter, tokens, device, config.encode_batch_size, text=True)
        if any(record['video'].shape[1] != config.input_dim for record in self.videos.values()):
            raise ValueError('Localizer input_dim does not match the selected video features.')
        if any(tokens.shape[1] != config.input_dim for tokens in self.tokens.values()):
            raise ValueError('Localizer input_dim does not match the selected text features.')

    def crop(self, row, window):
        return crop_features(self.videos[row['vid']], self.tokens[row['qid']], window)


def collate_crops(examples):
    batch, dimension = len(examples), examples[0]['video'].shape[1]
    frames = max(len(e['video']) for e in examples)
    words = max(len(e['tokens']) for e in examples)
    result = {'video': torch.zeros(batch, frames, dimension),
              'text_tokens': torch.zeros(batch, words, dimension),
              'video_mask': torch.zeros(batch, frames, dtype=torch.bool),
              'text_mask': torch.zeros(batch, words, dtype=torch.bool),
              'positions': torch.zeros(batch, frames)}
    for i, example in enumerate(examples):
        n, t = len(example['video']), len(example['tokens'])
        result['video'][i, :n] = example['video']
        result['text_tokens'][i, :t] = example['tokens']
        result['video_mask'][i, :n] = True
        result['text_mask'][i, :t] = True
        result['positions'][i, :n] = example['positions']
    if 'target' in examples[0]:
        result['targets'] = torch.tensor(np.asarray([e['target'] for e in examples]), dtype=torch.float32)
        result['positive'] = torch.tensor([e['positive'] for e in examples], dtype=torch.bool)
    return result


def model_inputs(batch, device):
    return {key: batch[key].to(device) for key in ('video', 'text_tokens', 'video_mask', 'text_mask', 'positions')}
