"""EfficientNet-B0 input transforms for full RGB images and RGB object crops."""

import numpy as np
import torch
from PIL import Image
from torchvision.models import EfficientNet_B0_Weights
from torchvision.transforms import RandomHorizontalFlip
from torchvision.transforms import functional as TF

RGBImage = Image.Image | np.ndarray


def as_rgb(image: RGBImage) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if (
        isinstance(image, np.ndarray) and image.dtype == np.uint8 and image.ndim == 3
        and image.shape[2] == 3 and image.size > 0
    ):
        return Image.fromarray(image)
    raise ValueError("Expected a PIL image or a nonempty H×W×3 uint8 RGB array")


class EfficientNetInput:
    def __init__(self, flip_probability: float = 0.0):
        if not 0 <= flip_probability <= 1:
            raise ValueError("Flip probability must be between zero and one")
        reference = EfficientNet_B0_Weights.IMAGENET1K_V1.transforms()
        self.size = reference.crop_size[0]
        self.interpolation = reference.interpolation
        self.mean = tuple(reference.mean)
        self.std = tuple(reference.std)
        self.fill = tuple(round(channel * 255) for channel in self.mean)
        self.flip = RandomHorizontalFlip(flip_probability)

    def __call__(self, image: RGBImage) -> torch.Tensor:
        rgb = as_rgb(image)
        width, height = rgb.size
        if not width or not height:
            raise ValueError("RGB image dimensions must be positive")
        scale = self.size / max(width, height)
        resized_width = max(1, round(width * scale))
        resized_height = max(1, round(height * scale))
        resized = TF.resize(rgb, [resized_height, resized_width], self.interpolation)
        horizontal = self.size - resized_width
        vertical = self.size - resized_height
        left, top = horizontal // 2, vertical // 2
        padded = TF.pad(resized, [left, top, horizontal - left, vertical - top], fill=self.fill)
        # Flip the padded image so odd padding still mirrors the complete tensor.
        if self.flip.p:
            padded = self.flip(padded)
        return TF.normalize(TF.to_tensor(padded), self.mean, self.std)


def build_transforms(flip_probability: float = 0.5):
    return {
        "train": EfficientNetInput(flip_probability),
        "validation": EfficientNetInput(),
        "test": EfficientNetInput(),
    }
