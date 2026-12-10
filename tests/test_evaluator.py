"""COCO metric edge cases: undefined metrics must be None, never -100."""
import os
import sys

import numpy as np
from pycocotools import mask as mask_util
from pycocotools.coco import COCO

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mars.engine.evaluator import coco_eval


def _gt_with_only_medium_objects():
    """One 200x200 image, one medium (~48x48) 'dent'; category 'scratch' has no GT."""
    m = np.zeros((200, 200), dtype=np.uint8)
    m[50:98, 50:98] = 1
    rle = mask_util.encode(np.asfortranarray(m))
    rle["counts"] = rle["counts"].decode()
    gt = COCO()
    gt.dataset = {
        "images": [{"id": 1, "width": 200, "height": 200}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "segmentation": rle,
                         "area": float(m.sum()), "bbox": [50.0, 50.0, 48.0, 48.0], "iscrowd": 0}],
        "categories": [{"id": 1, "name": "dent"}, {"id": 2, "name": "scratch"}],
    }
    gt.createIndex()
    return gt, rle


def test_undefined_metrics_are_none_not_minus_100():
    gt, rle = _gt_with_only_medium_objects()
    res = [{"image_id": 1, "category_id": 1, "segmentation": rle, "score": 0.9}]
    out = coco_eval(gt, res, "segm")
    assert round(out["AP"], 6) == 100.0 and round(out["APm"], 6) == 100.0   # perfect prediction
    assert out["APs"] is None and out["APl"] is None        # no small/large objects -> undefined
    assert all(v is None or v >= 0 for k, v in out.items() if k != "per_class_AP")
    assert round(out["per_class_AP"]["dent"], 6) == 100.0
    assert out["per_class_AP"]["scratch"] is None           # no GT for this class -> undefined, not 0
