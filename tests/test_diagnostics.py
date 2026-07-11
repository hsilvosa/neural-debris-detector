import numpy as np

from neural_debris.diagnostics import pairwise_iou, xywh_to_xyxy


def test_xywh_conversion_and_iou():
    box = xywh_to_xyxy(np.array([[10, 20, 30, 40]], dtype=np.float32))
    assert box.tolist() == [[10, 20, 40, 60]]
    assert pairwise_iou(box, box)[0, 0] == 1.0

