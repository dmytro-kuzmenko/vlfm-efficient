"""Download selected public model weights. Dry runs never open a network connection."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vlfm_efficient.config import YOLO_MODELS, load_config

SAM_URL = "https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/f706ad9c4eb7f219c00d9050e46328518ffb65d2/weights/mobile_sam.pt"
YOLO_URL = "https://github.com/WongKinYiu/yolov7/releases/download/v0.1/"
SIZES = {
    "yolov7": 75587165,
    "yolov7-w6": 141255765,
    "yolov7-e6": 195040397,
    "yolov7-e6e": 304425133,
}


def download(url, destination, size, dry):
    if dry:
        print(f"Would download {url} -> {destination.as_posix()}")
        return
    if destination.exists():
        if destination.stat().st_size != size:
            raise SystemExit(
                f"Unexpected size for {destination}. Check the checkpoint before reusing it."
            )
        print(f"Keeping existing {destination}")
        return
    destination.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as file:
        tmp = Path(file.name)
        try:
            with urlopen(url, timeout=120) as response:
                shutil.copyfileobj(response, file)
                if file.tell() != size:
                    raise ValueError(f"Truncated checkpoint from {url}")
        except BaseException:
            file.close()
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(destination)
    print(f"Saved {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default_clip_w6.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--all-yolo", action="store_true")
    parser.add_argument(
        "--prefetch", action="store_true", help="Also cache OpenCLIP and enabled nanoLLaVA"
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    for model in YOLO_MODELS if args.all_yolo else [cfg.detector.model]:
        download(
            YOLO_URL + model + ".pt", Path("data") / (model + ".pt"), SIZES[model], args.dry_run
        )
    download(SAM_URL, Path(cfg.segmentation.checkpoint), 40728226, args.dry_run)
    if args.prefetch and cfg.vlm.backend in ("openclip", "hybrid"):
        print(f"OpenCLIP cache request for {cfg.vlm.model} / {cfg.vlm.pretrained}")
        if not args.dry_run:
            try:
                import open_clip
            except ImportError as exc:
                raise SystemExit("Install .[gpu] to prefetch OpenCLIP") from exc
            open_clip.download_pretrained(
                open_clip.get_pretrained_cfg(cfg.vlm.model, cfg.vlm.pretrained)
            )
    if args.prefetch and cfg.vqa.enabled:
        print(f"Hugging Face cache request for {cfg.vqa.model} @ {cfg.vqa.revision}")
        if not args.dry_run:
            try:
                from huggingface_hub import snapshot_download
            except ImportError as exc:
                raise SystemExit("Install .[vqa] to prefetch nanoLLaVA") from exc
            snapshot_download(cfg.vqa.model, revision=cfg.vqa.revision)
            if cfg.vqa.model == "qnguyen3/nanoLLaVA":
                snapshot_download(
                    "google/siglip-so400m-patch14-384", allow_patterns=["*.json", "*.safetensors"]
                )
    print("Habitat uses data/pointnav_weights.pth from the upstream VLFM checkout.")
    print("Run python -m vlfm.utils.generate_dummy_policy there before evaluation.")


if __name__ == "__main__":
    main()
