"""Final model: two text cross-attention blocks, temporal boundaries, quality score.

Read forward() first. The grid/decoding/loss functions below explain how the
per-position scores become one ordered interval. No experimental parent classes.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F
from .data import model_inputs


class BoundaryLocalizer(nn.Module):
    def __init__(self, input_dim=256, hidden_dim=256, heads=4, dropout=.1,
                 quality_hidden_dim=128, cross_attention_layers=2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.video_projection = nn.Linear(input_dim, hidden_dim)
        self.text_projection = nn.Linear(input_dim, hidden_dim)
        self.attention = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.convs = nn.ModuleList([nn.Conv1d(hidden_dim, hidden_dim, 3, padding=1) for _ in range(2)])
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, 3)

        self.quality_head = nn.Sequential(nn.Linear(hidden_dim + 2, quality_hidden_dim),
                                          nn.GELU(), nn.Linear(quality_hidden_dim, 1))

        self.extra_blocks = nn.ModuleList([
            nn.ModuleDict({'attention': nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True),
                           'norm': nn.LayerNorm(hidden_dim)})
            for _ in range(cross_attention_layers - 1)])

        # Keep the control's foreground initialization, remove its unused span
        # regressors. Shared encoder/quality parameters also initialize equally
        # when both experiments start from the same random seed.
        previous = self.head
        self.head = nn.Linear(hidden_dim, 1)
        with torch.no_grad():
            self.head.weight.copy_(previous.weight[2:3])
            self.head.bias.copy_(previous.bias[2:3])
        self.boundary_scores = nn.Linear(hidden_dim, 2)

    def forward(self, video, text_tokens, video_mask=None, text_mask=None, positions=None):
        video_mask = torch.ones(video.shape[:2], dtype=torch.bool, device=video.device) if video_mask is None else video_mask.bool()
        text_mask = torch.ones(text_tokens.shape[:2], dtype=torch.bool, device=video.device) if text_mask is None else text_mask.bool()
        length = video_mask.sum(1, keepdim=True)
        if positions is None:
            positions = (torch.arange(video.shape[1], device=video.device)[None, :] + .5) / length
        # 1. Project the input feature vectors and add time order to the video.
        frequency = torch.exp(torch.arange(0, self.hidden_dim, 2, device=video.device) * (-math.log(10000.) / self.hidden_dim))
        angles = positions[:, :, None] * 100 * frequency
        encoding = torch.stack([angles.sin(), angles.cos()], dim=-1).flatten(-2)
        mask = video_mask[:, :, None]
        visual = (self.video_projection(F.normalize(video, dim=-1)) + encoding) * mask
        tokens = self.text_projection(F.normalize(text_tokens, dim=-1))
        # 2. Each video position attends to the query's text tokens, twice.
        attended, _ = self.attention(visual, tokens, tokens, key_padding_mask=~text_mask, need_weights=False)
        hidden = self.norm(visual + self.dropout(attended)) * mask
        for block in self.extra_blocks:
            attended, _ = block['attention'](hidden, tokens, tokens, key_padding_mask=~text_mask, need_weights=False)
            hidden = block['norm'](hidden + self.dropout(attended)) * mask
        # 3. Two temporal convolutions mix neighboring visual positions.
        for conv in self.convs:
            hidden = F.gelu(conv(hidden.transpose(1, 2)).transpose(1, 2)) * mask
        pooled = hidden.sum(1) / length
        # 4. Predict start/end scores BEFORE collapsing the time dimension.
        edges, edge_mask = boundary_grid(positions, video_mask)
        logits = self.boundary_scores(edge_features(hidden, video_mask))
        # The final edge cannot start a positive-length interval; the first
        # cannot end one. Padding has zero probability for both roles.
        index = torch.arange(edges.shape[1], device=video.device)[None, :]
        start_logits = logits[:, :, 0].masked_fill(index >= length, -torch.inf)
        end_logits = logits[:, :, 1].masked_fill(~edge_mask | (index == 0), -torch.inf)
        spans = decode_boundaries(start_logits, end_logits, edges, edge_mask)
        # 5. Pool only for crop-level foreground and localization quality.
        foreground_logits = self.head(pooled).squeeze(-1)
        foreground = foreground_logits.sigmoid()
        quality_logits = self.quality_head(torch.cat([pooled, spans.detach()], dim=1)).squeeze(-1)
        quality = quality_logits.sigmoid()
        return {'spans': spans, 'confidence_logits': foreground_logits,
                'quality': quality, 'confidence': foreground * quality,
                'start_logits': start_logits, 'end_logits': end_logits,
                'edges': edges, 'edge_mask': edge_mask}


def boundary_grid(positions, video_mask):
    """Return normalized edge times and a mask, with right-padded sequences."""
    lengths = video_mask.sum(1)
    # Midpoints preserve the real feature cadence, including off-center crops.
    middle = (positions[:, :-1] + positions[:, 1:]) / 2
    edges = F.pad(middle, (1, 1), value=0.)
    edge_index = torch.arange(edges.shape[1], device=positions.device)[None, :]
    edges = torch.where(edge_index >= lengths[:, None], 1., edges)
    return edges, edge_index <= lengths[:, None]


def edge_features(hidden, video_mask):
    """Interior edges see both neighbors; crop edges see the nearest feature."""
    batch, frames, dimension = hidden.shape
    index = torch.arange(frames + 1, device=hidden.device)[None, :].expand(batch, -1)
    last = video_mask.sum(1, keepdim=True) - 1
    left = torch.minimum((index - 1).clamp_min(0), last)
    right = torch.minimum(index, last)
    return (hidden.gather(1, left[:, :, None].expand(-1, -1, dimension)) +
            hidden.gather(1, right[:, :, None].expand(-1, -1, dimension))) / 2


def valid_pairs(edges, edge_mask):
    return (edge_mask[:, :, None] & edge_mask[:, None, :] &
            (edges[:, None, :] > edges[:, :, None]))


def pair_scores(start_logits, end_logits, valid):
    # Maximizing this sum is equivalent to maximizing the product of the two
    # endpoint probabilities, restricted to strictly ordered valid intervals.
    return (start_logits[:, :, None] + end_logits[:, None, :]).masked_fill(~valid, -torch.inf)


def decode_boundaries(start_logits, end_logits, edges, edge_mask):
    """One joint maximum-score pair, never independently reversed endpoints."""
    scores = pair_scores(start_logits, end_logits, valid_pairs(edges, edge_mask))
    choice = scores.flatten(1).argmax(1)
    size = edges.shape[1]
    starts, ends = choice // size, choice % size
    spans = torch.stack([edges.gather(1, starts[:, None]).squeeze(1),
                         edges.gather(1, ends[:, None]).squeeze(1)], dim=1)
    return spans


def nearest_target_pairs(edges, valid, targets):
    """Closest ordered grid endpoints in total absolute error.

    Joint assignment avoids zero-length labels when both event boundaries are
    nearest to the same grid edge. Ties use the first (start, end) pair.
    """
    cost = ((edges[:, :, None] - targets[:, 0, None, None]).abs() +
            (edges[:, None, :] - targets[:, 1, None, None]).abs())
    choice = cost.masked_fill(~valid, torch.inf).flatten(1).argmin(1)
    return choice // edges.shape[1], choice % edges.shape[1]


def boundary_losses(outputs, targets, positive):
    """Mean endpoint CE and expected (1-IoU), using positive crops only.

    The hard argmax decoder has no gradient. Expected IoU under the normalized
    valid-pair distribution trains the logits without differentiating argmax.
    Quality supervision separately uses the actual hard-decoded interval.
    """
    positive = positive.bool()
    if not positive.any():
        # Some endpoint logits are -inf (padding / impossible endpoint roles).
        zero = outputs['start_logits'][:, 0].sum() * 0.
        return zero, zero
    edges, mask = outputs['edges'][positive], outputs['edge_mask'][positive]
    start, end = outputs['start_logits'][positive], outputs['end_logits'][positive]
    truth = targets[positive]
    valid = valid_pairs(edges, mask)
    start_target, end_target = nearest_target_pairs(edges, valid, truth)
    ce = (F.cross_entropy(start, start_target) + F.cross_entropy(end, end_target)) / 2
    probability = pair_scores(start, end, valid).flatten(1).softmax(1).reshape_as(valid)
    left, right = edges[:, :, None], edges[:, None, :]
    overlap = (torch.minimum(right, truth[:, 1, None, None]) -
               torch.maximum(left, truth[:, 0, None, None])).clamp_min(0.)
    union = (right - left).clamp_min(0.) + (truth[:, 1] - truth[:, 0])[:, None, None] - overlap
    iou = overlap / union.clamp_min(1e-8)
    expected_iou_loss = (probability * (1 - iou)).sum((1, 2)).mean()
    return ce, expected_iou_loss


def quality_regression_loss(outputs, targets, positive):
    """Positive-only MSE to assigned-target IoU; classification handles negatives."""
    positive = positive.bool()
    if not positive.any():
        return outputs['quality'].sum() * 0.
    pred, truth = outputs['spans'][positive].detach(), targets[positive].detach()
    overlap = (torch.minimum(pred[:, 1], truth[:, 1]) - torch.maximum(pred[:, 0], truth[:, 0])).clamp_min(0.)
    union = pred[:, 1] - pred[:, 0] + truth[:, 1] - truth[:, 0] - overlap
    target_iou = (overlap / union.clamp_min(1e-8)).clamp(0., 1.)
    return F.mse_loss(outputs['quality'][positive], target_iou)



def objective(model, batch, device):
    outputs = model(**model_inputs(batch, device))
    targets, positive = batch['targets'].to(device), batch['positive'].to(device)
    confidence = F.binary_cross_entropy_with_logits(outputs['confidence_logits'], positive.float())
    boundary, iou = boundary_losses(outputs, targets, positive)
    quality = quality_regression_loss(outputs, targets, positive)
    return confidence + boundary + iou + quality
