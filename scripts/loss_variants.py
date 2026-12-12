"""Loss variants for the class-balanced / geometry-aware study (README direction A).

B  : original loss (baseline)
C  : class weights only      -> ultralytics built-in cls_pw=0.5 (inverse-sqrt train frequency, mean-normalised);
                                applied to BCE classification terms of both one-to-many and one-to-one branches.
G  : geometry weighting only -> positive-anchor box (CIoU+DFL) terms scaled by g(AR) of the assigned GT box:
                                g = clamp(sqrt(AR)/GEO_NORM, GEO_LO, GEO_HI),  AR = max(w/h, h/w).
                                GEO_NORM=1.6 ~ mean sqrt(AR) over TRAIN boxes (1.63), so mean g ~ 1.
                                Normaliser target_scores_sum is left unchanged.
CG : both.
"""
import torch
from ultralytics.utils import loss as L

GEO_NORM, GEO_LO, GEO_HI = 1.6, 0.75, 1.5
_orig_forward = L.BboxLoss.forward
_state = {'geo': False}


def geo_factor(target_bboxes):
    w = (target_bboxes[..., 2] - target_bboxes[..., 0]).clamp(min=1e-6)
    h = (target_bboxes[..., 3] - target_bboxes[..., 1]).clamp(min=1e-6)
    ar = torch.maximum(w / h, h / w)
    return (ar.sqrt() / GEO_NORM).clamp(GEO_LO, GEO_HI).unsqueeze(-1)


def _forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum,
             fg_mask, imgsz, stride):
    if _state['geo']:
        target_scores = target_scores * geo_factor(target_bboxes)  # only fg anchors have non-zero scores
    return _orig_forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores,
                         target_scores_sum, fg_mask, imgsz, stride)


def enable_geometry(on=True):
    _state['geo'] = on
    L.BboxLoss.forward = _forward if on else _orig_forward
