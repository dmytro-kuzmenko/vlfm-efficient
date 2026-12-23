from urllib.error import HTTPError

import numpy as np
import pytest

from vlfm_efficient.config import Config
from vlfm_efficient.detectors.yolov7 import YOLOv7Client
from vlfm_efficient.segmentation.mobile_sam import MobileSAMClient
from vlfm_efficient.serving.protocol import image_to_str, request_json, running_server
from vlfm_efficient.serving.runtime import MOCKS
from vlfm_efficient.vlm.openclip_itm import OpenCLIPClient
from vlfm_efficient.vqa.nanollava import NanoLLaVAClient

RGB = np.full((30, 40, 3), 127, np.uint8)
IMAGE = image_to_str(RGB)


@pytest.mark.parametrize("client", [OpenCLIPClient, YOLOv7Client, MobileSAMClient, NanoLLaVAClient])
def test_health(client):
    service = client.service
    assert client.default_port == getattr(Config(), service).port
    with running_server(service, MOCKS[service]()) as port:
        h = client(port).health()
        assert h["status"] == "ok" and h["service"] == service and h["model"].startswith("mock")
        assert h["vram_mib"] == h["params_m"] == 0


def test_cosine_alias_and_errors():
    with running_server("vlm", MOCKS["vlm"]()) as port:
        client = OpenCLIPClient(port)
        assert client.url.endswith("/blip2itm")
        assert client.cosine(RGB, "chair") == pytest.approx(127 / 255)
        assert request_json(client.base + "/clip_itm", dict(image=IMAGE, txt="chair")) == {
            "response": 127 / 255
        }
        for path, code in [("/blip2itm", 400), ("/other", 404)]:
            with pytest.raises(HTTPError) as error:
                request_json(client.base + path, dict(image=IMAGE))
            assert error.value.code == code


def test_detector():
    with running_server("detector", MOCKS["detector"]()) as port:
        client = YOLOv7Client(port)
        result = client.predict(RGB)
        assert result.image_source is RGB
        assert (
            request_json(client.base + "/yolov7", {"image": IMAGE})
            == result.to_json()
            == {"boxes": [[0.25, 0.25, 0.75, 0.75]], "logits": [0.95], "phrases": ["chair"]}
        )


def test_segment_pixel_coords():
    with running_server("segmentation", MOCKS["segmentation"]()) as port:
        client = MobileSAMClient(port)
        assert client.url.endswith("/mobile_sam")
        mask = client.segment_bbox(RGB, [2.0, 3, 8, 7])
        assert mask.shape == (30, 40) and mask.dtype == np.uint8
        assert mask.sum() == 24 and mask[3:7, 2:8].all()


def test_prompt_priority_and_alias(monkeypatch):
    class Echo:
        def ask(self, image, prompt):
            return prompt

    with running_server("vqa", Echo()) as port:
        client = NanoLLaVAClient(port)
        assert client.url.endswith("/blip2")
        assert client.ask(RGB) == ""
        assert client.ask(RGB, "question") == "question"
        assert request_json(client.url, dict(image=IMAGE, prompt="yes", txt="no")) == {
            "response": "yes"
        }
        assert request_json(client.base + "/vqa", dict(image=IMAGE, txt="fallback")) == {
            "response": "fallback"
        }
        monkeypatch.setattr(client, "post", lambda image, **kwargs: {"response": kwargs["prompt"]})
        assert client.ask(RGB, "label") == "label"
