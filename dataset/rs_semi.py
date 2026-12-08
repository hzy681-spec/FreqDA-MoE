"""Remote-sensing semi-supervised datasets and protocols for FreqDA-MoE.

Supported benchmarks (5 datasets):
  * WHDLD   : 6 classes, raw mask ids 1..6 remapped to 0..5 (5%, 10% splits).
  * LOVEDA  : 7 classes, raw mask ids 1..7 remapped to 0..6 (5%, 10% splits).
  * POTSDAM : 6 classes, raw mask ids 1..6 remapped to 0..5; raw 0 is ignored (5%, 10% splits).
  * MER     : 9 classes, raw mask ids 0..8 without offset (1_8, 1_4 splits).
  * GID     : 15 classes (GID-15), raw mask ids 0..14 without offset (1_8, 1_4 splits).

Invalid pixels are mapped to ignore_index=255.
"""

import os
import random
from typing import Dict

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF


# ImageNet normalization statistics (matching the pretrained SAM ViT-B backbone).
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


DATASET_META: Dict[str, dict] = {
    "WHDLD": {
        "num_classes": 6,
        "label_offset": -1,
        "ratios": ("5%", "10%"),
        "default_ratio": "5%",
        "name_classes": [
            "Building",
            "Road",
            "Pavement",
            "Vegetation",
            "Bare soil",
            "Water",
        ],
    },
    "LOVEDA": {
        "num_classes": 7,
        "label_offset": -1,
        "ratios": ("5%", "10%"),
        "default_ratio": "5%",
        "name_classes": [
            "background",
            "building",
            "road",
            "water",
            "barren",
            "forest",
            "agriculture",
        ],
    },
    "POTSDAM": {
        "num_classes": 6,
        "label_offset": -1,
        "ratios": ("5%", "10%"),
        "default_ratio": "5%",
        "name_classes": [
            "Impervious surfaces",
            "Building",
            "Low vegetation",
            "Tree",
            "Car",
            "Clutter/background",
        ],
    },
    "MER": {
        "num_classes": 9,
        "label_offset": 0,
        "ratios": ("1_8", "1_4"),
        "default_ratio": "1_8",
        "name_classes": [
            "Martian Soil",
            "Sands",
            "Gravel",
            "Bedrock",
            "Rocks",
            "Tracks",
            "Shadows",
            "Unknown",
            "Background",
        ],
    },
    "GID": {
        "num_classes": 15,
        "label_offset": 0,
        "ratios": ("1_8", "1_4"),
        "default_ratio": "1_8",
        "name_classes": [
            "industrial_land",
            "urban_residential",
            "rural_residential",
            "traffic_land",
            "paddy_field",
            "irrigated_land",
            "dry_cropland",
            "garden_plot",
            "arbor_woodland",
            "shrub_land",
            "natural_grassland",
            "artificial_grassland",
            "river",
            "lake",
            "pond",
        ],
    },
}


PALETTES: Dict[str, np.ndarray] = {
    "WHDLD": np.array([
        [230, 25, 75],    # Building
        [90, 90, 90],     # Road
        [255, 225, 25],   # Pavement
        [60, 180, 75],    # Vegetation
        [245, 130, 48],   # Bare soil
        [0, 130, 200],    # Water
    ], dtype=np.uint8),
    "LOVEDA": np.array([
        [255, 255, 255],
        [255, 0, 0],
        [255, 255, 0],
        [0, 0, 255],
        [159, 129, 183],
        [0, 255, 0],
        [255, 195, 128],
    ], dtype=np.uint8),
    "POTSDAM": np.array([
        [255, 255, 255],
        [0, 0, 255],
        [0, 255, 255],
        [0, 255, 0],
        [255, 255, 0],
        [255, 0, 0],
    ], dtype=np.uint8),
    "MER": np.array([
        [128, 0, 0],
        [0, 128, 0],
        [128, 128, 0],
        [0, 0, 128],
        [128, 0, 128],
        [0, 128, 128],
        [128, 128, 128],
        [64, 0, 0],
        [192, 0, 0],
    ], dtype=np.uint8),
    "GID": np.array([
        [200, 0, 0],
        [250, 0, 150],
        [200, 150, 150],
        [250, 150, 150],
        [0, 200, 0],
        [150, 250, 0],
        [150, 200, 150],
        [200, 0, 200],
        [150, 0, 250],
        [150, 150, 250],
        [250, 200, 0],
        [200, 200, 0],
        [0, 0, 200],
        [0, 150, 200],
        [0, 200, 250],
    ], dtype=np.uint8),
}


_ALIASES = {
    "whdld": "WHDLD",
    "loveda": "LOVEDA",
    "love_da": "LOVEDA",
    "potsdam": "POTSDAM",
    "isprs_potsdam": "POTSDAM",
    "isprs-potsdam": "POTSDAM",
    "mer": "MER",
    "mars-seg": "MER",
    "gid": "GID",
    "gid-15": "GID",
    "gid15": "GID",
    "gid_15": "GID",
}


def canonical_dataset_name(name: str) -> str:
    """Normalize a dataset name or alias to one of the five supported keys."""
    key = str(name).strip()
    if key in DATASET_META:
        return key
    lower = key.lower()
    if lower in _ALIASES:
        return _ALIASES[lower]
    upper = key.upper()
    if upper in DATASET_META:
        return upper
    raise ValueError(
        "Unsupported dataset '{}'. Expected one of: {}".format(
            name, ", ".join(DATASET_META.keys())
        )
    )


def get_dataset_meta(name: str) -> dict:
    """Return metadata dictionary for one of the five supported datasets."""
    return DATASET_META[canonical_dataset_name(name)]


def normalize_ratio_tag(ratio, dataset=None) -> str:
    """Normalize a labeled-ratio tag and validate it against the dataset protocol."""
    dataset = canonical_dataset_name(dataset) if dataset is not None else None
    if ratio is None:
        if dataset is not None:
            return DATASET_META[dataset]["default_ratio"]
        return "5%"

    text = str(ratio).strip()
    aliases = {
        "0.05": "5%",
        ".05": "5%",
        "5": "5%",
        "5%": "5%",
        "0.1": "10%",
        "0.10": "10%",
        ".1": "10%",
        "10": "10%",
        "10%": "10%",
        "1_8": "1_8",
        "1/8": "1_8",
        "1_4": "1_4",
        "1/4": "1_4",
    }
    if text not in aliases:
        raise ValueError(
            "Unsupported ratio '{}'. Use 5%/10% (WHDLD, LOVEDA, POTSDAM) or 1_8/1_4 (MER, GID).".format(ratio)
        )
    tag = aliases[text]
    if dataset is not None and tag not in DATASET_META[dataset]["ratios"]:
        raise ValueError(
            "Dataset {} only supports labeled ratios: {} (got '{}').".format(
                dataset, ", ".join(DATASET_META[dataset]["ratios"]), ratio
            )
        )
    return tag


def _has_images_labels(path: str) -> bool:
    return os.path.isdir(os.path.join(path, "images")) and os.path.isdir(
        os.path.join(path, "labels")
    )


def resolve_data_root(data_root: str, dataset: str) -> str:
    """Return the concrete directory containing images/ and labels/ for dataset."""
    dataset = canonical_dataset_name(dataset)
    root = os.path.abspath(os.path.expanduser(os.path.expandvars(data_root)))
    if _has_images_labels(root):
        return root

    direct = os.path.join(root, dataset)
    if _has_images_labels(direct):
        return direct

    if os.path.isdir(root):
        for child in sorted(os.listdir(root)):
            candidate = os.path.join(root, child)
            if not _has_images_labels(candidate):
                continue
            try:
                if canonical_dataset_name(child) == dataset:
                    return candidate
            except ValueError:
                continue

    raise FileNotFoundError(
        "Could not find images/ and labels/ for {} under '{}'.".format(dataset, root)
    )


def split_file(split_dir: str, dataset: str, ratio: str, kind: str) -> str:
    """Locate splits/<dataset>/<ratio>/<kind>.txt."""
    dataset = canonical_dataset_name(dataset)
    ratio = normalize_ratio_tag(ratio, dataset)
    path = os.path.join(
        os.path.abspath(os.path.expanduser(os.path.expandvars(split_dir))),
        dataset,
        ratio,
        "{}.txt".format(kind),
    )
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return path


def remap_label_array(label, dataset: str, ignore_index: int = 255) -> np.ndarray:
    """Map raw label IDs to compact [0, K) IDs and invalid pixels to ignore_index."""
    meta = get_dataset_meta(dataset)
    num_classes = int(meta["num_classes"])
    arr = np.asarray(label).astype(np.int64)
    if arr.ndim == 3:
        arr = arr[..., 0]
    original_ignore = arr == ignore_index
    arr = arr + int(meta["label_offset"])
    invalid = original_ignore | (arr < 0) | (arr >= num_classes)
    arr[invalid] = int(ignore_index)
    return arr.astype(np.int64)


def colorize_mask(mask, dataset: str) -> np.ndarray:
    """Colorize a [H, W] class-index mask using the dataset RGB palette."""
    pal = PALETTES[canonical_dataset_name(dataset)]
    arr = np.asarray(mask).astype(np.int64)
    out = np.zeros((arr.shape[0], arr.shape[1], 3), dtype=np.uint8)
    valid = (arr >= 0) & (arr < len(pal))
    out[valid] = pal[arr[valid]]
    return out


def _normalize(img_pil):
    """Convert a PIL RGB image to a normalized tensor [3, H, W]."""
    t = TF.to_tensor(img_pil)
    return TF.normalize(t, IMAGENET_MEAN, IMAGENET_STD)


def denormalize(t):
    """Convert a normalized tensor back to the [0, 1] image range."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (t.cpu() * std + mean).clamp(0, 1)


def _strong_photometric(img_pil):
    """Apply SimCLR-style strong photometric augmentations to an unlabeled image."""
    if random.random() < 0.8:
        img_pil = T.ColorJitter(0.5, 0.5, 0.5, 0.25)(img_pil)
    if random.random() < 0.2:
        img_pil = TF.rgb_to_grayscale(img_pil, num_output_channels=3)
    if random.random() < 0.5:
        img_pil = img_pil.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.1, 2.0)))
    return img_pil


class _BaseRS(Dataset):
    """Base dataset reading split lines of 'image_path label_path'."""

    def __init__(self, data_root, split_path, crop_size=512, train=True,
                 label_offset=0, ignore_index=255, num_classes=None):
        self.data_root = data_root
        self.crop = crop_size
        self.train = train
        self.label_offset = label_offset
        self.ignore_index = ignore_index
        self.num_classes = num_classes
        with open(split_path, "r", encoding="utf-8") as f:
            self.items = [line.strip().split() for line in f if line.strip()]

    def __len__(self):
        return len(self.items)

    def _load(self, idx):
        img_rel, lab_rel = self.items[idx][:2]
        img = Image.open(os.path.join(self.data_root, img_rel)).convert("RGB")
        lab = Image.open(os.path.join(self.data_root, lab_rel))
        return img, lab

    def _geom(self, img, lab):
        """Apply random scale/pad/crop/flip during training or resize during validation."""
        if self.train:
            scale = random.uniform(0.8, 1.2)
            ns = int(self.crop * scale)
            img = TF.resize(img, ns, interpolation=TF.InterpolationMode.BILINEAR)
            lab = TF.resize(lab, ns, interpolation=TF.InterpolationMode.NEAREST)
            if ns < self.crop:
                pad = self.crop - ns
                img = TF.pad(img, [0, 0, pad, pad], fill=0)
                lab = TF.pad(lab, [0, 0, pad, pad], fill=self.ignore_index)
            i, j, h, w = T.RandomCrop.get_params(img, (self.crop, self.crop))
            img = TF.crop(img, i, j, h, w)
            lab = TF.crop(lab, i, j, h, w)
            if random.random() < 0.5:
                img, lab = TF.hflip(img), TF.hflip(lab)
            if random.random() < 0.5:
                img, lab = TF.vflip(img), TF.vflip(lab)
        else:
            img = TF.resize(img, [self.crop, self.crop], interpolation=TF.InterpolationMode.BILINEAR)
            lab = TF.resize(lab, [self.crop, self.crop], interpolation=TF.InterpolationMode.NEAREST)
        return img, lab

    def _label_to_tensor(self, lab_pil):
        """Convert a PIL mask to a long tensor and map invalid IDs to ignore_index."""
        arr = np.array(lab_pil).astype(np.int64)
        if arr.ndim == 3:
            arr = arr[..., 0]
        original_ignore = arr == self.ignore_index
        arr = arr + self.label_offset
        invalid = original_ignore | (arr < 0)
        if self.num_classes is not None:
            invalid |= arr >= self.num_classes
        arr[invalid] = self.ignore_index
        return torch.from_numpy(arr)


class RSLabeled(_BaseRS):
    """Labeled dataset returning a weakly augmented image and its target mask."""

    def __getitem__(self, idx):
        img, lab = self._load(idx)
        img, lab = self._geom(img, lab)
        return _normalize(img), self._label_to_tensor(lab)


class RSUnlabeled(_BaseRS):
    """Unlabeled dataset returning paired weak and strong image views."""

    def __getitem__(self, idx):
        img, lab = self._load(idx)
        img, _ = self._geom(img, lab)
        img_w = _normalize(img)
        img_s = _normalize(_strong_photometric(img))
        return img_w, img_s


class RSVal(_BaseRS):
    """Validation dataset returning resized image and mask tensors."""

    def __init__(self, *args, **kwargs):
        kwargs["train"] = False
        super().__init__(*args, **kwargs)

    def __getitem__(self, idx):
        img, lab = self._load(idx)
        img, lab = self._geom(img, lab)
        return _normalize(img), self._label_to_tensor(lab)


def build_semi_loaders(data_root, split_dir, dataset_name, ratio_tag,
                       crop_size=512, batch_size=4, num_workers=4):
    """Build labeled, unlabeled, and validation dataloaders for the supported datasets."""
    from torch.utils.data import DataLoader

    dataset_name = canonical_dataset_name(dataset_name)
    ratio_tag = normalize_ratio_tag(ratio_tag, dataset_name)
    data_root = resolve_data_root(data_root, dataset_name)
    meta = DATASET_META[dataset_name]
    off = meta["label_offset"]
    num_classes = meta["num_classes"]

    ds_l = RSLabeled(data_root, split_file(split_dir, dataset_name, ratio_tag, "labeled"),
                     crop_size, True, off, num_classes=num_classes)
    ds_u = RSUnlabeled(data_root, split_file(split_dir, dataset_name, ratio_tag, "unlabeled"),
                       crop_size, True, off, num_classes=num_classes)
    ds_v = RSVal(data_root, split_file(split_dir, dataset_name, ratio_tag, "val"),
                 crop_size, label_offset=off, num_classes=num_classes)

    common = dict(num_workers=num_workers, pin_memory=True, drop_last=True)
    return dict(
        labeled=DataLoader(ds_l, batch_size=batch_size, shuffle=True, **common),
        unlabeled=DataLoader(ds_u, batch_size=batch_size, shuffle=True, **common),
        val=DataLoader(ds_v, batch_size=batch_size, shuffle=False,
                       num_workers=num_workers, pin_memory=True, drop_last=False),
        meta=meta,
    )
