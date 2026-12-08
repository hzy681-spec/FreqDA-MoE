"""FreqDA-MoE standalone evaluation script for the 5 benchmark datasets."""

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from dataset.rs_semi import (
    DATASET_META,
    RSVal,
    canonical_dataset_name,
    normalize_ratio_tag,
    resolve_data_root,
    split_file,
)
from models import FreqDAMoE
from utils.utils_metrics import SegMetric


def resolve_device(device_arg):
    value = str(device_arg).strip()
    if value.lower() == 'cpu':
        return torch.device('cpu')
    if value.startswith('cuda:'):
        value = value.split(':', 1)[1]
    os.environ['CUDA_VISIBLE_DEVICES'] = value
    if not torch.cuda.is_available():
        raise RuntimeError(
            f'CUDA is not available after setting CUDA_VISIBLE_DEVICES={value}. '
            'Check the requested GPU id or pass --device cpu.'
        )
    torch.cuda.set_device(0)
    return torch.device('cuda:0')


def strip_prefixes(state):
    out = {}
    for key, value in state.items():
        k = str(key)
        changed = True
        while changed:
            changed = False
            for prefix in ('module.', 'model.'):
                if k.startswith(prefix):
                    k = k[len(prefix):]
                    changed = True
        out[k] = value
    return out


def extract_teacher_state(ckpt):
    if not isinstance(ckpt, dict):
        return ckpt
    for key in ('teacher', 'student', 'model', 'state_dict'):
        state = ckpt.get(key)
        if isinstance(state, dict):
            return state
    return ckpt


def find_checkpoint(dataset, ratio, checkpoint=None):
    if checkpoint:
        path = os.path.abspath(os.path.expanduser(os.path.expandvars(checkpoint)))
        if not os.path.isfile(path):
            raise FileNotFoundError(f'Checkpoint not found: {path}')
        return path

    for root_name in ('checkpoints', 'exp'):
        root = Path(_THIS_DIR) / root_name / dataset / ratio
        direct = root / 'best.pth'
        if direct.is_file():
            return str(direct)
        if root.exists():
            matches = sorted(root.rglob('best.pth'), key=lambda p: p.stat().st_mtime, reverse=True)
            if matches:
                print(f'[ckpt] auto-selected {matches[0]}')
                return str(matches[0])

    raise FileNotFoundError(
        f'Could not find best.pth under checkpoints/{dataset}/{ratio} or exp/{dataset}/{ratio}. '
        'Pass --checkpoint PATH/TO/best.pth.'
    )


def load_freqda_model(checkpoint_path, num_classes, device):
    """Instantiate FreqDA-MoE and strictly load EMA teacher weights."""
    try:
        ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    except TypeError:
        ckpt = torch.load(checkpoint_path, map_location='cpu')
    state = strip_prefixes(extract_teacher_state(ckpt))
    if 'head.pos_embed' in state:
        img_size = int(state['head.pos_embed'].shape[-1]) * 16
    else:
        img_size = 512

    model = FreqDAMoE(num_classes=num_classes, img_size=img_size, sam_checkpoint=None)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    print(f'[ckpt] loaded {checkpoint_path} (img_size={img_size}, strict=True)')
    return model, img_size


def make_arg_parser():
    ap = argparse.ArgumentParser(description='Evaluate a trained FreqDA-MoE checkpoint.')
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
                    help='Optional explicit evaluation list file, overriding --split-dir/--ratio.')
    ap.add_argument('--checkpoint', default=None,
                    help='Path to trained checkpoint (.pth). Auto-searches checkpoints/ and exp/ if omitted.')
    ap.add_argument('--batch-size', type=int, default=4, help='Evaluation batch size.')
    ap.add_argument('--num-workers', type=int, default=4, help='DataLoader worker processes.')
    ap.add_argument('--device', default='0', help='GPU id (e.g., 0) or cpu.')
    return ap


@torch.no_grad()
def main():
    args = make_arg_parser().parse_args()
    args.dataset = canonical_dataset_name(args.dataset)
    args.ratio = normalize_ratio_tag(args.ratio, args.dataset)

    device = resolve_device(args.device)
    meta = DATASET_META[args.dataset]
    num_classes, label_offset, class_names = (
        meta['num_classes'],
        meta['label_offset'],
        meta['name_classes'],
    )

    checkpoint_path = find_checkpoint(args.dataset, args.ratio, args.checkpoint)
    model, img_size = load_freqda_model(checkpoint_path, num_classes, device)

    data_root = resolve_data_root(args.data_root, args.dataset)
    if args.list:
        list_path = os.path.abspath(os.path.expanduser(os.path.expandvars(args.list)))
    else:
        split_dir = args.split_dir
        if not os.path.isabs(split_dir):
            split_dir = os.path.join(_THIS_DIR, split_dir)
        list_path = split_file(split_dir, args.dataset, args.ratio, 'val')

    ds = RSVal(data_root, list_path, crop_size=img_size,
               label_offset=label_offset, num_classes=num_classes)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    print(f'[eval] dataset={args.dataset} ratio={args.ratio} samples={len(ds)} '
          f'input_size={img_size} list={list_path}')

    metric = SegMetric(num_classes, ignore_index=255)
    for img, mask in loader:
        img = img.to(device, non_blocking=True)
        logits = model(img)['logits']
        if logits.shape[-2:] != img.shape[-2:]:
            logits = F.interpolate(logits, size=img.shape[-2:], mode='bilinear', align_corners=False)
        pred = logits.argmax(dim=1).cpu()
        metric.add_batch(pred, mask)

    return metric.evaluate(class_names, verbose=True)


if __name__ == '__main__':
    main()
