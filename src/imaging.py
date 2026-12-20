"""Identical, lossless three-channel representation for training and inference."""
from PIL import Image
import numpy as np


def load_gray(path_or_file):
    with Image.open(path_or_file) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8).copy()


def shift_template(template, pixels):
    """Translate right by fixed pixels; repeat left border, never wrap."""
    if pixels < 0 or pixels >= template.shape[1]:
        raise ValueError("Shift must be nonnegative and smaller than image width.")
    if pixels == 0:
        return template.copy()
    return np.pad(template, ((0, 0), (pixels, 0)), mode="edge")[:, :template.shape[1]]


def compose(inspected, template=None, shift=0):
    """[I,I,I] baseline; [I,T,I] guidance. RGB and BGR order equivalent."""
    if inspected.ndim != 2:
        raise ValueError("Expected a grayscale inspection image.")
    if template is None:
        if shift:
            raise ValueError("Cannot shift a missing template.")
        template = inspected
    if template.shape != inspected.shape:
        raise ValueError("Inspection and template must have identical dimensions and alignment.")
    return np.stack([inspected, shift_template(template, shift), inspected], axis=-1)


def yolo_box(box, width, height):
    x1, y1, x2, y2, cls = box
    return [int(cls), (x1+x2)/(2*width), (y1+y2)/(2*height),
            (x2-x1)/width, (y2-y1)/height]
