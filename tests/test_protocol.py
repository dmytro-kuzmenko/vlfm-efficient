import base64
import io
import json

import numpy as np
import pytest
from PIL import Image

from vlfm_efficient.policy.efficient_policy import HM3D_ID_TO_NAME, MP3D_ID_TO_NAME, coco_targets
from vlfm_efficient.serving import protocol as p


def test_jpeg_and_upstream_channel_order(monkeypatch):
    monkeypatch.setattr(p, "optional_cv2", lambda: None)
    frame = np.full((32, 40, 3), [201, 61, 23], np.uint8)
    encoded = p.image_to_str(frame)
    wire = np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded))))
    np.testing.assert_allclose(wire, frame[:, :, ::-1], atol=3)
    np.testing.assert_allclose(p.str_to_image(encoded), frame, atol=3)


def test_mask_is_raw_full_size():
    mask = np.array([[0, 1, 1], [1, 0, 1]], bool)
    payload = p.bool_arr_to_str(mask)
    assert base64.b64decode(payload) == bytes([0, 1, 1, 1, 0, 1])
    result = p.str_to_bool_arr(payload, mask.shape)
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, mask)
    with pytest.raises(ValueError):
        p.str_to_bool_arr(payload, (2, 2))


def test_detections_json_and_filters():
    raw = dict(
        boxes=[[0.1, 0.2, 0.3, 0.4], [0, 0, 1, 1], [0.3, 0.3, 0.7, 0.7]],
        logits=[0.7, 0.8, 0.9],
        phrases=["bed", "bed", "chair"],
    )
    det = p.ObjectDetections.from_json(raw)
    assert json.loads(json.dumps(det.to_json())) == raw
    det.filter_by_class(["bed"])
    det.filter_by_conf(0.8)
    assert det.to_json() == dict(boxes=[[0, 0, 1, 1]], logits=[0.8], phrases=["bed"])
    det.filter_by_conf(0.9)
    empty = p.ObjectDetections.from_json(det.to_json())
    assert empty.num_detections == 0 and empty.boxes.shape == (0, 4)
    with pytest.raises(ValueError):
        p.ObjectDetections([[0, 0, 2, 1]], [1], ["bed"])


def test_category_order():
    assert len(set(p.COCO_CLASSES)) == len(p.COCO_CLASSES) == 80
    assert [p.COCO_CLASSES[i] for i in [56, 59, 58, 61, 62, 57]] == HM3D_ID_TO_NAME
    assert len(MP3D_ID_TO_NAME) == 21
    assert coco_targets(MP3D_ID_TO_NAME[1]) == ["dining table"]
    assert not coco_targets(MP3D_ID_TO_NAME[17])
