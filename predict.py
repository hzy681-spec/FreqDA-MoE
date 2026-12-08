"""FreqDA-MoE standalone inference and visualization script."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from dataset.rs_semi import (
    DATASET_META,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PALETTES,
    canonical_dataset_name,
    colorize_mask,
    normalize_ratio_tag,
    remap_label_array,
    resolve_data_root,
    split_file,
)
from test import find_checkpoint, load_freqda_model, resolve_device


def read_pairs(list_path):
    pairs = []
    with open(list_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) == 1:
                pairs.append((parts[0], None))
            elif len(parts) >= 2:
                pairs.append((parts[0], parts[1]))
    return pairs


def resolve_item_path(value, data_root):
    value = os.path.expanduser(os.path.expandvars(value))
    if os.path.isfile(value) or os.path.isabs(value):
        return os.path.abspath(value)
    return os.path.join(data_root, value)


def single_image_iou(pred, gt, num_classes, ignore_index=255):
    pred = np.asarray(pred).astype(np.int64)
    gt = np.asarray(gt).astype(np.int64)
    valid = gt != ignore_index
    ious = []
    for c in range(num_classes):
        p = (pred == c) & valid
        g = (gt == c) & valid
        union = p | g
        if union.any():
            ious.append(float((p & g).sum()) / float(union.sum()))
    return 100.0 * float(np.mean(ious)) if ious else 0.0


def _class_distribution(mask, num_classes, ignore_index=255):
    arr = np.asarray(mask).astype(np.int64)
    valid = arr != ignore_index
    total = int(valid.sum())
    counts = [int(((arr == c) & valid).sum()) for c in range(num_classes)]
    if total <= 0:
        return counts, [0.0 for _ in counts]
    return counts, [100.0 * c / total for c in counts]


def _safe_font(size=14):
    try:
        return ImageFont.truetype('arial.ttf', size=size)
    except Exception:
        return ImageFont.load_default()


def save_visual(img, pred, dataset, out_path, gt=None):
    """Save a side-by-side visualization panel with class color legend."""
    meta = DATASET_META[dataset]
    names = meta['name_classes']
    pal = PALETTES[dataset]

    pred_rgb = Image.fromarray(colorize_mask(pred, dataset))
    if pred_rgb.size != img.size:
        pred_rgb = pred_rgb.resize(img.size, Image.NEAREST)

    title_h = 28
    row_h = 24
    legend_w = 330 if gt is not None else 280
    legend_h = title_h + 10 + row_h * len(names) + 20
    num_panels = 3 if gt is not None else 2
    canvas_h = max(img.height + title_h, legend_h)
    canvas_w = img.width * num_panels + legend_w

    canvas = Image.new('RGB', (canvas_w, canvas_h), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    font = _safe_font(14)
    small_font = _safe_font(12)

    canvas.paste(img, (0, title_h))
    draw.text((8, 5), 'Image', fill=(245, 245, 245), font=font)

    if gt is not None:
        gt_rgb = Image.fromarray(colorize_mask(gt, dataset))
        if gt_rgb.size != img.size:
            gt_rgb = gt_rgb.resize(img.size, Image.NEAREST)
        canvas.paste(gt_rgb, (img.width, title_h))
        canvas.paste(pred_rgb, (img.width * 2, title_h))
        draw.text((img.width + 8, 5), 'Ground Truth', fill=(245, 245, 245), font=font)
        draw.text((img.width * 2 + 8, 5), 'Prediction', fill=(245, 245, 245), font=font)
        _, gt_pct = _class_distribution(gt, len(names))
    else:
        canvas.paste(pred_rgb, (img.width, title_h))
        draw.text((img.width + 8, 5), 'Prediction', fill=(245, 245, 245), font=font)
        gt_pct = None

    _, pred_pct = _class_distribution(pred, len(names))
    lx = img.width * num_panels + 14
    draw.text((lx, 7), f'{dataset} legend', fill=(245, 245, 245), font=font)
    y = title_h + 8
    for cls_id, name in enumerate(names):
        color = tuple(int(v) for v in pal[cls_id])
        draw.rectangle((lx, y + 3, lx + 18, y + 21), fill=color, outline=(255, 255, 255))
        if gt_pct is not None:
            text = f'{name}  GT {gt_pct[cls_id]:5.1f}%  Pred {pred_pct[cls_id]:5.1f}%'
        else:
            text = f'{name}  {pred_pct[cls_id]:5.1f}%'
        draw.text((lx + 26, y + 4), text, fill=(235, 235, 235), font=small_font)
        y += row_h

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    canvas.save(out_path)


def make_arg_parser():
    ap = argparse.ArgumentParser(description='Run FreqDA-MoE inference and save segmentation masks.')
    ap.add_argument('--dataset', default='WHDLD', type=canonical_dataset_name,
                    choices=list(DATASET_META.keys()),
                    help='Benchmark dataset: WHDLD, LOVEDA, POTSDAM, MER, or GID (alias: GID-15).')
    ap.add_argument('--data-root', default='data',
                    help='Root directory containing dataset folders (images/ and labels/).')
    ap.add_argument('--split-dir', default='splits',
                    help='Directory containing dataset split lists.')
    ap.add_argument('--ratio', default=None,
                    choices=['5%', '10%', '0.05', '0.1', '1_8', '1_4', '1/8', '1/4'],
                    help='Labeled ratio: 5%%/10%% for WHDLD/LOVEDA/POTSDAM, 1_8/1_4 for MER/GID.')
    ap.add_argument('--list', default=None,
                    help='Optional image list file (one image or image/label pair per line).')
    ap.add_argument('--image', default=None,
                    help='Single image path for inference; omit to run on --list or validation split.')
    ap.add_argument('--label', default=None,
                    help='Optional ground-truth mask path for --image.')
    ap.add_argument('--checkpoint', default=None,
                    help='Path to trained checkpoint (.pth). Auto-searches checkpoints/ and exp/ if omitted.')
    ap.add_argument('--output-dir', default=None,
                    help='Output directory (default: predictions/ beside the checkpoint).')
    ap.add_argument('--limit', type=int, default=0,
                    help='Maximum number of images to predict (0 processes all).')
    ap.add_argument('--device', default='0', help='GPU id (e.g., 0) or cpu.')
    return ap


@torch.no_grad()
def main():
    args = make_arg_parser().parse_args()
    args.dataset = canonical_dataset_name(args.dataset)
    args.ratio = normalize_ratio_tag(args.ratio, args.dataset)

    if args.label and not args.image:
        raise ValueError('--label requires --image.')
    if args.image and args.list:
        raise ValueError('Specify either --image or --list, not both.')
    if args.limit < 0:
        raise ValueError('--limit must be non-negative.')

    device = resolve_device(args.device)
    meta = DATASET_META[args.dataset]
    num_classes = meta['num_classes']

    checkpoint_path = find_checkpoint(args.dataset, args.ratio, args.checkpoint)
    model, img_size = load_freqda_model(checkpoint_path, num_classes, device)

    try:
        data_root = resolve_data_root(args.data_root, args.dataset)
    except FileNotFoundError:
        if not (args.image or args.list):
            raise
        data_root = os.path.abspath(os.path.expanduser(os.path.expandvars(args.data_root)))

    if args.image:
        pairs = [(args.image, args.label)]
    else:
        if args.list:
            list_path = os.path.abspath(os.path.expanduser(os.path.expandvars(args.list)))
        else:
            split_dir = args.split_dir
            if not os.path.isabs(split_dir):
                split_dir = os.path.join(_THIS_DIR, split_dir)
            list_path = split_file(split_dir, args.dataset, args.ratio, 'val')
        pairs = read_pairs(list_path)

    if args.limit:
        pairs = pairs[:args.limit]
    if not pairs:
        raise ValueError('No images found to predict.')

    out_dir = args.output_dir or os.path.join(os.path.dirname(checkpoint_path), 'predictions')
    os.makedirs(out_dir, exist_ok=True)

    records = []
    for idx, (img_rel, lab_rel) in enumerate(pairs):
        img_path = resolve_item_path(img_rel, data_root)
        img = Image.open(img_path).convert('RGB')
        gt = None
        if lab_rel is not None:
            gt = remap_label_array(Image.open(resolve_item_path(lab_rel, data_root)), args.dataset)

        infer_img = img.resize((img_size, img_size), Image.BILINEAR)
        x = TF.normalize(TF.to_tensor(infer_img), IMAGENET_MEAN, IMAGENET_STD).unsqueeze(0).to(device)

        logits = model(x)['logits']
        if logits.shape[-2:] != (img_size, img_size):
            logits = F.interpolate(logits, size=(img_size, img_size), mode='bilinear', align_corners=False)
        pred = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

        target_size = (gt.shape[1], gt.shape[0]) if gt is not None else img.size
        if (pred.shape[1], pred.shape[0]) != target_size:
            pred = np.asarray(Image.fromarray(pred).resize(target_size, Image.NEAREST))

        stem = Path(img_path).stem
        name = stem if args.image else f'{idx:05d}_{stem}'
        ids_path = os.path.join(out_dir, f'{name}_ids.png')
        pred_path = os.path.join(out_dir, f'{name}_pred.png')
        vis_path = os.path.join(out_dir, f'{name}_visual.png')

        Image.fromarray(pred).save(ids_path)
        Image.fromarray(colorize_mask(pred, args.dataset)).save(pred_path)
        save_visual(img, pred, args.dataset, vis_path, gt=gt)

        miou = None
        if gt is not None:
            miou = single_image_iou(pred, gt, num_classes)
            print(f'{img_rel}  image_mIoU={miou:.2f}')

        records.append({
            'image': img_rel,
            'label': lab_rel,
            'image_mIoU': miou,
            'ids': os.path.basename(ids_path),
            'prediction': os.path.basename(pred_path),
            'visual': os.path.basename(vis_path),
        })

    with open(os.path.join(out_dir, 'predictions.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'dataset': args.dataset,
            'checkpoint': checkpoint_path,
            'class_names': meta['name_classes'],
            'predictions': records,
        }, f, indent=2)

    print(f'[done] saved {len(records)} predictions to {out_dir}')


if __name__ == '__main__':
    main()
