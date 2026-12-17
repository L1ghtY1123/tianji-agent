"""Normalized bounds of measured image masks."""
import numpy as np

from ...orchestration.visual_api import VisualDecisionError


def mask_box(mask):
    rows, cols = np.nonzero(mask)
    if not len(rows):
        raise VisualDecisionError('visual_candidate_empty_mask')
    height, width = mask.shape
    return [float(cols.min()/width), float(rows.min()/height),
            float((cols.max()+1)/width), float((rows.max()+1)/height)]
