"""VLFM JSON transport. Public images are H×W×3 uint8 RGB arrays."""

from __future__ import annotations

import base64
import io
import json
import logging
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
from PIL import Image

COCO_CLASSES = (
    "person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,"
    "stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,"
    "backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,"
    "baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,"
    "cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,"
    "donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,"
    "keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,"
    "teddy bear,hair drier,toothbrush"
).split(",")

ROUTES = {
    "vlm": ("/blip2itm", "/clip_itm"),
    "detector": ("/yolov7",),
    "segmentation": ("/mobile_sam",),
    "vqa": ("/blip2", "/vqa"),
}


@lru_cache(maxsize=1)
def optional_cv2():
    try:
        import cv2
    except (ImportError, OSError):
        return None
    return cv2


def image_to_str(img_np: np.ndarray, quality: float = 90) -> str:
    if img_np.dtype != np.uint8 or img_np.ndim != 3 or img_np.shape[2] != 3:
        raise ValueError("Expected uint8 RGB")
    cv = optional_cv2()
    if cv is None:
        # VLFM passes RGB directly to OpenCV, whose JPEG encoder interprets it as BGR.
        buffer = io.BytesIO()
        Image.fromarray(img_np[:, :, ::-1]).save(buffer, "JPEG", quality=int(quality))
        raw = buffer.getvalue()
    else:
        ok, raw = cv.imencode(".jpg", img_np, [cv.IMWRITE_JPEG_QUALITY, int(quality)])
        if not ok:
            raise ValueError("Cannot encode JPEG")
    return base64.b64encode(raw).decode("ascii")


def str_to_image(img_str: str) -> np.ndarray:
    raw = base64.b64decode(img_str, validate=True)
    cv = optional_cv2()
    if not raw.startswith(b"\xff\xd8"):
        raise ValueError("Invalid JPEG")
    if cv is None:
        with Image.open(io.BytesIO(raw)) as im:
            return np.asarray(im.convert("RGB"))[:, :, ::-1].copy()
    image = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid JPEG")
    return image


def bool_arr_to_str(arr: np.ndarray) -> str:
    return base64.b64encode(np.asarray(arr, dtype=np.uint8).tobytes()).decode("ascii")


def str_to_bool_arr(s: str, shape: tuple) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s, validate=True), dtype=np.uint8).reshape(shape)


@dataclass
class ObjectDetections:
    boxes: np.ndarray
    logits: np.ndarray
    phrases: list[str]
    image_source: np.ndarray | None = None
    fmt: str = "xyxy"

    def __post_init__(self):
        self.boxes = np.asarray(self.boxes, dtype=float)
        self.logits = np.asarray(self.logits, dtype=float)
        self.phrases = list(self.phrases)
        n = len(self.phrases)
        if self.boxes.shape == (0,):
            self.boxes = self.boxes.reshape(0, 4)
        if self.fmt != "xyxy" or self.boxes.shape != (n, 4) or self.logits.shape != (n,):
            raise ValueError("Expected aligned xyxy boxes, logits and phrases")
        if (
            not np.isfinite(self.logits).all()
            or not ((self.boxes >= 0) & (self.boxes <= 1)).all()
            or (self.boxes[:, :2] > self.boxes[:, 2:]).any()
        ):
            raise ValueError("Invalid scores or normalized xyxy boxes")

    @property
    def num_detections(self):
        return len(self.phrases)

    def _filter(self, keep):
        self.boxes = self.boxes[keep]
        self.logits = self.logits[keep]
        self.phrases = [label for label, ok in zip(self.phrases, keep) if ok]

    def filter_by_conf(self, conf_thresh: float):
        self._filter(self.logits >= conf_thresh)

    def filter_by_class(self, classes: list[str]):
        self._filter(np.array([p in classes for p in self.phrases], dtype=bool))

    def to_json(self):
        return dict(boxes=self.boxes.tolist(), logits=self.logits.tolist(), phrases=self.phrases)

    @classmethod
    def from_json(cls, json_dict: dict, image_source=None):
        return cls(json_dict["boxes"], json_dict["logits"], json_dict["phrases"], image_source)


@lru_cache(maxsize=1)
def _opener():
    return build_opener(ProxyHandler({}))


def request_json(url: str, payload: dict | None = None, timeout: float = 60) -> dict:
    data = None if payload is None else json.dumps(payload, allow_nan=False).encode()
    req = Request(url, data, {"Content-Type": "application/json"})
    with _opener().open(req, timeout=timeout) as response:
        return json.load(response)


class Client:
    service: str
    default_port: int

    def __init__(self, port: int | None = None, host: str = "127.0.0.1", timeout: float = 60):
        self.base = f"http://{host}:{port or self.default_port}"
        self.url = self.base + ROUTES[self.service][0]
        self.timeout = timeout

    def health(self):
        return request_json(self.base + "/health", timeout=self.timeout)

    def post(self, image, **kwargs):
        return request_json(self.url, dict(image=image_to_str(image), **kwargs), self.timeout)


def _process(service, backend, payload):
    image = str_to_image(payload["image"])
    if service == "vlm":
        return {"response": float(backend.cosine(image, payload["txt"]))}
    if service == "detector":
        return backend.predict(image).to_json()
    if service == "segmentation":
        box = np.asarray(payload["bbox"], dtype=float)
        if box.shape != (4,) or not np.isfinite(box).all() or (box[:2] > box[2:]).any():
            raise ValueError("Expected four ordered pixel coordinates")
        mask = backend.segment_bbox(image, box.tolist())
        if mask.shape != image.shape[:2]:
            raise RuntimeError("Mask must cover the full frame")
        return {"cropped_mask": bool_arr_to_str(mask)}
    return {"response": backend.ask(image, payload.get("prompt", payload.get("txt", "")))}


def make_server(service: str, backend, port: int = 0, host: str = "127.0.0.1"):
    paths = ROUTES[service]
    lock = threading.Lock()  # SAM's predictor retains the current image.

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, body):
            data = json.dumps(body, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/health":
                return self.reply(404, {"error": "Unknown endpoint"})
            torch = getattr(backend, "torch", None)
            memory = 0.0
            if torch is not None and torch.cuda.is_available():
                memory = round(torch.cuda.memory_allocated() / 2**20, 2)
            self.reply(
                200,
                dict(
                    status="ok",
                    service=service,
                    model=getattr(backend, "name", type(backend).__name__),
                    params_m=getattr(backend, "params_m", 0.0),
                    vram_mib=memory,
                ),
            )

        def do_POST(self):
            if self.path not in paths:
                return self.reply(404, {"error": "Unknown endpoint"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 32 * 1024**2:
                    return self.reply(413, {"error": "Invalid request size"})
                payload = json.loads(self.rfile.read(size))
                with lock:
                    result = _process(service, backend, payload)
            except (ValueError, TypeError, KeyError, OSError) as exc:
                return self.reply(400, {"error": str(exc)})
            except Exception:
                logging.exception("Inference error")
                return self.reply(500, {"error": "Inference failed"})
            self.reply(200, result)

    return ThreadingHTTPServer((host, port), Handler)


@contextmanager
def running_server(service, backend, port=0):
    with make_server(service, backend, port) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def count_params(*models) -> float:
    return round(sum(p.numel() for model in models for p in model.parameters()) / 1e6, 3)
