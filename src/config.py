"""Shared experiment settings. All class IDs follow official DeepPCB order."""
from pathlib import Path
import os

CLASSES = ["open", "short", "mousebite", "spur", "spurious copper", "pin hole"]
SHIFTS = (0, 2, 4, 8, 16)
SEEDS = (42, 123, 2026)
SPLIT_SEED = 42
IMAGE_SIZE = 640
CONFIDENCE = 0.25
MATCH_IOU = 0.50
NMS_IOU = 0.70
MODELS = {
    "image_scratch": ("image", "yolov8n.yaml"),
    "image_transfer": ("image", "yolov8n.pt"),
    "template_transfer": ("template", "yolov8n.pt"),
}
ROOT = Path(os.environ.get("PIXELS_ROOT", Path(__file__).resolve().parents[1])).resolve()
