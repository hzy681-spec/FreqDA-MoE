"""FreqDA-MoE semi-supervised training entry."""

import argparse
import csv
import json
import os
import random
import re
import sys
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from dataset.rs_semi import (
    DATASET_META,
    RSLabeled,
    RSUnlabeled,
    RSVal,
    canonical_dataset_name,
    normalize_ratio_tag,
    resolve_data_root,
    split_file,
)
from models import (
    AmplitudePhaseDecouple,
    EMATeacher,
    FreqDAMoE,
    cosine_rampup,
    moe_balance_loss,
    phase_anchored_pseudo,
    supervised_loss,
    weighted_consistency_loss,
)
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


class _TeeStream:
    def __init__(self, stream, log_file):
        self.stream = stream
        self.log_file = log_file
        self._rs_tee = True

    def write(self, data):
        self.stream.write(data)
        self.log_file.write(data)

    def flush(self):
        self.stream.flush()
        self.log_file.flush()

    def isatty(self):
        return self.stream.isatty()


def tee_output(output_dir, filename='train.log', mode='w'):
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, filename)
    if getattr(sys.stdout, '_rs_tee', False):
        return log_path
    log_file = open(log_path, mode, buffering=1, encoding='utf-8')
    sys.stdout = _TeeStream(sys.stdout, log_file)
    sys.stderr = _TeeStream(sys.stderr, log_file)
    return log_path


def safe_token(value):
    token = re.sub(r'[^A-Za-z0-9_.+-]+', '-', str(value)).strip('-')
    return token or 'none'


def compact_float(value):
    text = f'{float(value):.4g}'
    return safe_token(text.replace('.', 'p').replace('-', 'm'))


def default_save_dir(dataset, ratio, args):
    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    run_name = (
        f'{timestamp}_crop{args.crop}_bs{args.batch_size}_it{args.total_iters}'
        f'_lr{compact_float(args.lr)}_cf{compact_float(args.conf_thresh)}'
        f'_apd{compact_float(args.lambda_apd)}_bal{compact_float(args.lambda_bal)}'
        f'_probe{args.num_probe}'
    )
    base = os.path.join(_THIS_DIR, 'exp', dataset, ratio)
    path = os.path.join(base, safe_token(run_name))
    candidate = path
    idx = 2
    while os.path.exists(candidate) and os.listdir(candidate):
        candidate = f'{path}-{idx}'
        idx += 1
    os.makedirs(candidate, exist_ok=True)
    return candidate


def write_json(path, payload):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def metrics_fieldnames(class_names):
    fields = ['step', 'mIoU', 'mF1', 'OA', 'Kappa', 'mPA']
    fields.extend(f'IoU_{safe_token(name)}' for name in class_names)
    fields.extend(f'F1_{safe_token(name)}' for name in class_names)
    return fields


def flatten_metrics(step, result, class_names):
    row = {
        'step': step,
        'mIoU': result.get('mIoU'),
        'mF1': result.get('mF1'),
        'OA': result.get('OA'),
        'Kappa': result.get('Kappa'),
        'mPA': result.get('mPA'),
    }
    for key, prefix in [('IoU_per_class', 'IoU'), ('F1_per_class', 'F1')]:
        values = result.get(key, [])
        for name, value in zip(class_names, values):
            row[f'{prefix}_{safe_token(name)}'] = value
    return row


def cycle(loader):
    if len(loader) == 0:
        raise ValueError('Training loader has no batches; check split size and batch size.')
    while True:
        for batch in loader:
            yield batch


@torch.no_grad()
def validate(model, val_loader, num_classes, name_classes, device):
    model.eval()
    metric = SegMetric(num_classes, ignore_index=255)
    for img, mask in val_loader:
        img = img.to(device)
        logits = model(img)['logits']
        pred = logits.argmax(1)
        metric.add_batch(pred, mask)
    return metric.evaluate(name_classes, verbose=True)


def backward_views(student, x_l, y_l, x_us, x_apd, pseudo, weight,
                   num_classes, args, ramp):
    """Accumulate the three-view FreqDA-MoE training objective."""
    out_l = student(x_l, need_routing=True)
    sup, ce, dc = supervised_loss(out_l['logits'], y_l, num_classes)
    bal_l = moe_balance_loss(out_l['routing'])
    if args.sequential_backward:
        (sup + args.lambda_bal * bal_l / 3.0).backward()
        sup, bal_l = sup.detach(), bal_l.detach()
        del out_l

    out_s = student(x_us, need_routing=True)
    fix = weighted_consistency_loss(out_s['logits'], pseudo, weight)
    bal_s = moe_balance_loss(out_s['routing'])
    if args.sequential_backward:
        (args.lambda_fix * ramp * fix + args.lambda_bal * bal_s / 3.0).backward()
        fix, bal_s = fix.detach(), bal_s.detach()
        del out_s

    out_a = student(x_apd, need_routing=True)
    apd_loss = weighted_consistency_loss(out_a['logits'], pseudo, weight)
    bal_a = moe_balance_loss(out_a['routing'])
    if args.sequential_backward:
        (args.lambda_apd * ramp * apd_loss + args.lambda_bal * bal_a / 3.0).backward()
        apd_loss, bal_a = apd_loss.detach(), bal_a.detach()
        del out_a

    bal = (bal_l + bal_s + bal_a) / 3.0
    loss = sup + args.lambda_fix * ramp * fix + args.lambda_apd * ramp * apd_loss + args.lambda_bal * bal
    if not args.sequential_backward:
        loss.backward()
    return tuple(v.detach() for v in (loss, sup, ce, dc, fix, apd_loss, bal))


def make_arg_parser():
    ap = argparse.ArgumentParser(description='Train FreqDA-MoE for semi-supervised RS segmentation.')
    # Dataset & I/O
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
    ap.add_argument('--sam-checkpoint', default=None,
                    help='Path to pretrained SAM ViT-B weights (default: backbone/sam_vit_b_01ec64.pth).')
    ap.add_argument('--save-dir', default=None,
                    help='Output directory for checkpoints and logs (default: exp/<dataset>/<ratio>/<run>).')

    # Training & non-structural method hyperparameters (paper defaults)
    ap.add_argument('--crop', type=int, default=512, help='Training crop and evaluation resize size.')
    ap.add_argument('--batch-size', type=int, default=4, help='Mini-batch size per dataloader.')
    ap.add_argument('--total-iters', type=int, default=80000, help='Total training iterations.')
    ap.add_argument('--eval-every', type=int, default=1000, help='Validation interval in iterations.')
    ap.add_argument('--lr', type=float, default=1e-3, help='Initial AdamW learning rate.')
    ap.add_argument('--wd', type=float, default=1e-4, help='AdamW weight decay.')
    ap.add_argument('--ema-alpha', type=float, default=0.999, help='Maximum EMA teacher decay.')
    ap.add_argument('--conf-thresh', type=float, default=0.95, help='PAP confidence threshold tau.')
    ap.add_argument('--num-probe', type=int, default=2, help='Number of independent APD teacher probes M.')
    ap.add_argument('--apd-radius', type=float, default=0.1, help='Low-frequency APD radius ratio delta.')
    ap.add_argument('--apd-beta', type=float, default=0.5, help='Upper bound beta for APD amplitude mixing.')
    ap.add_argument('--bank-size', type=int, default=128, help='FIFO labeled-amplitude memory bank size.')
    ap.add_argument('--lambda-fix', type=float, default=1.0, help='Weight for strong-view consistency loss.')
    ap.add_argument('--lambda-apd', type=float, default=1.0, help='Weight for APD-view consistency loss.')
    ap.add_argument('--lambda-bal', type=float, default=0.01, help='Weight for SB-MoE balance regularization.')

    # Runtime options
    ap.add_argument('--num-workers', type=int, default=4, help='DataLoader worker processes.')
    ap.add_argument('--device', default='0', help='GPU id (e.g., 0) or cpu.')
    ap.add_argument('--seed', type=int, default=None, help='Optional random seed for reproducibility.')
    ap.add_argument('--sequential-backward', action='store_true',
                    help='Release each view graph after backward to reduce peak GPU memory.')
    return ap


def main():
    ap = make_arg_parser()
    args = ap.parse_args()

    args.dataset = canonical_dataset_name(args.dataset)
    args.ratio = normalize_ratio_tag(args.ratio, args.dataset)

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    device = resolve_device(args.device)
    print(f'[device] requested={args.device} visible={os.environ.get("CUDA_VISIBLE_DEVICES")} using={device}')

    if args.save_dir is None:
        args.save_dir = default_save_dir(args.dataset, args.ratio, args)
    else:
        args.save_dir = os.path.abspath(os.path.expanduser(os.path.expandvars(args.save_dir)))
        if os.path.exists(os.path.join(args.save_dir, 'best.pth')):
            raise FileExistsError('Use a new --save-dir to avoid overwriting existing weights: ' + args.save_dir)
        os.makedirs(args.save_dir, exist_ok=True)

    log_path = tee_output(args.save_dir, mode='w')
    print(f'[output] save_dir={args.save_dir} log={log_path}')

    meta = DATASET_META[args.dataset]
    num_classes, label_offset, class_names = (
        meta['num_classes'],
        meta['label_offset'],
        meta['name_classes'],
    )

    data_root = resolve_data_root(args.data_root, args.dataset)
    split_dir = args.split_dir
    if not os.path.isabs(split_dir):
        split_dir = os.path.join(_THIS_DIR, split_dir)

    labeled_txt = split_file(split_dir, args.dataset, args.ratio, 'labeled')
    unlabeled_txt = split_file(split_dir, args.dataset, args.ratio, 'unlabeled')
    val_txt = split_file(split_dir, args.dataset, args.ratio, 'val')

    ds_l = RSLabeled(data_root, labeled_txt, args.crop, True, label_offset, num_classes=num_classes)
    ds_u = RSUnlabeled(data_root, unlabeled_txt, args.crop, True, label_offset, num_classes=num_classes)
    ds_v = RSVal(data_root, val_txt, args.crop, label_offset=label_offset, num_classes=num_classes)

    dl_l = DataLoader(ds_l, args.batch_size, shuffle=True, num_workers=args.num_workers,
                      pin_memory=True, drop_last=True)
    dl_u = DataLoader(ds_u, args.batch_size, shuffle=True, num_workers=args.num_workers,
                      pin_memory=True, drop_last=True)
    dl_v = DataLoader(ds_v, args.batch_size, shuffle=False, num_workers=args.num_workers,
                      pin_memory=True)

    print(f'[data] dataset={args.dataset} ratio={args.ratio} K={num_classes} '
          f'labeled={len(ds_l)} unlabeled={len(ds_u)} val={len(ds_v)}')
    print(f'[data] root={data_root} split_dir={split_dir}')

    write_json(os.path.join(args.save_dir, 'args.json'), {
        'args': vars(args),
        'paths': {
            'data_root': data_root,
            'split_dir': split_dir,
            'labeled_txt': labeled_txt,
            'unlabeled_txt': unlabeled_txt,
            'val_txt': val_txt,
        },
        'dataset_meta': meta,
    })

    it_l, it_u = cycle(dl_l), cycle(dl_u)

    sam_checkpoint = args.sam_checkpoint
    if sam_checkpoint is None:
        default_sam = os.path.join(_THIS_DIR, 'backbone', 'sam_vit_b_01ec64.pth')
        if os.path.isfile(default_sam):
            sam_checkpoint = default_sam
        else:
            print(f'[WARNING] Pretrained SAM weights not found at {default_sam}. '
                  'Pass --sam-checkpoint or download sam_vit_b_01ec64.pth into backbone/.')

    student = FreqDAMoE(num_classes=num_classes, img_size=args.crop,
                        sam_checkpoint=sam_checkpoint).to(device)
    teacher = EMATeacher(student, alpha=args.ema_alpha)
    teacher.model.to(device)
    apd = AmplitudePhaseDecouple(radius_ratio=args.apd_radius, beta=args.apd_beta,
                                 bank_size=args.bank_size)

    trainable = student.trainable_parameters()
    n_tr, n_all = student.count_trainable()
    print(f'[model] FreqDA-MoE trainable={n_tr / 1e6:.2f}M / total={n_all / 1e6:.2f}M '
          f'({100 * n_tr / n_all:.1f}%)')

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.total_iters)

    best_miou = 0.0
    best_step = 0
    metrics_path = os.path.join(args.save_dir, 'metrics.csv')
    metric_fields = metrics_fieldnames(class_names)
    with open(metrics_path, 'w', newline='', encoding='utf-8') as f:
        csv.DictWriter(f, fieldnames=metric_fields).writeheader()

    student.train()
    for step in range(1, args.total_iters + 1):
        x_l, y_l = next(it_l)
        x_uw, x_us = next(it_u)
        x_l, y_l = x_l.to(device), y_l.to(device)
        x_uw, x_us = x_uw.to(device), x_us.to(device)

        apd.update_bank(x_l.detach())

        pseudo, weight, rho, _ = phase_anchored_pseudo(
            teacher, apd, x_uw, num_probe=args.num_probe, conf_thresh=args.conf_thresh
        )

        x_apd = apd.synthesize(x_uw)
        w_ramp = cosine_rampup(step, args.total_iters, up_ratio=0.2, peak=1.0)
        optimizer.zero_grad()
        loss, l_sup, ce, dc, l_fix, l_apd, l_bal = backward_views(
            student, x_l, y_l, x_us, x_apd, pseudo, weight, num_classes, args, w_ramp
        )
        torch.nn.utils.clip_grad_norm_(trainable, 5.0)
        optimizer.step()
        scheduler.step()
        teacher.update(student, step)

        if step % 50 == 0 or step == 1:
            print(
                f'[{step}/{args.total_iters}] L={loss.item():.3f} '
                f'sup={l_sup.item():.3f}(ce{ce.item():.2f}/dc{dc.item():.2f}) '
                f'fix={l_fix.item():.3f} apd={l_apd.item():.3f} bal={l_bal.item():.3f} '
                f'| ramp={w_ramp:.2f} rho={rho.mean().item():.3f} '
                f'keep={(weight > 0).float().mean().item():.3f}'
            )

        if step % args.eval_every == 0 or step == args.total_iters:
            res = validate(teacher.model, dl_v, num_classes, class_names, device)
            student.train()

            with open(metrics_path, 'a', newline='', encoding='utf-8') as f:
                csv.DictWriter(f, fieldnames=metric_fields).writerow(
                    flatten_metrics(step, res, class_names)
                )

            checkpoint = {
                'student': student.state_dict(),
                'teacher': teacher.model.state_dict(),
                'step': step,
                'miou': res['mIoU'],
                'metrics': res,
                'args': vars(args),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
            }
            torch.save(checkpoint, os.path.join(args.save_dir, 'latest.pth'))

            if res['mIoU'] > best_miou:
                best_miou = res['mIoU']
                best_step = step
                torch.save(checkpoint, os.path.join(args.save_dir, 'best.pth'))
                print(f'  >> new best mIoU={best_miou:.2f} saved at step {best_step}.')

    write_json(os.path.join(args.save_dir, 'summary.json'), {
        'best_miou': float(best_miou),
        'best_step': int(best_step),
        'save_dir': args.save_dir,
        'metrics_csv': metrics_path,
        'total_iters': args.total_iters,
    })
    print(f'[done] best mIoU={best_miou:.2f} at step {best_step}')


if __name__ == '__main__':
    main()
