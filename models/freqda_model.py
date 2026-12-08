"""FreqDA-MoE model definition.

Architecture:
  Frozen SAM ViT-B image encoder + rank-4 LoRA (QKV) + Scale-Band MoE
  band-conditioned two-way transformer semantic decoder.
"""

from functools import partial
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.scale_band_moe import ScaleBandMoE
from segment_anything.modeling.image_encoder import ImageEncoderViT
from segment_anything.modeling.transformer import TwoWayTransformer


class LoRALinear(nn.Module):
    """Low-rank trainable residual injected into a frozen linear projection."""

    def __init__(self, base_linear: nn.Linear, r: int = 4, alpha: int = 4):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        in_f, out_f = base_linear.in_features, base_linear.out_features
        self.A = nn.Linear(in_f, r, bias=False)
        self.B = nn.Linear(r, out_f, bias=False)
        self.scale = alpha / r
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.base(x) + self.B(self.A(x)) * self.scale


def _unwrap_checkpoint_state(ckpt):
    if not isinstance(ckpt, dict):
        return ckpt
    for key in ('model', 'state_dict', 'module', 'teacher', 'student', 'checkpoint'):
        state = ckpt.get(key)
        if isinstance(state, dict):
            return state
    return ckpt


def _strip_image_encoder_prefix(key):
    for prefix in ('module.', 'model.', 'image_encoder.'):
        if key.startswith(prefix):
            key = key[len(prefix):]
    return key


def build_sam_vit_b_image_encoder() -> ImageEncoderViT:
    """Build the SAM ViT-B image encoder."""
    return ImageEncoderViT(
        depth=12,
        embed_dim=768,
        img_size=1024,
        mlp_ratio=4,
        norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
        num_heads=12,
        patch_size=16,
        qkv_bias=True,
        use_rel_pos=True,
        global_attn_indexes=[2, 5, 8, 11],
        window_size=14,
        out_chans=256,
    )


def load_sam_image_encoder(encoder: ImageEncoderViT, checkpoint_path: str):
    """Load image-encoder weights from an official SAM ViT-B checkpoint."""
    if checkpoint_path is None or not checkpoint_path:
        return
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f'SAM checkpoint not found: {checkpoint_path}. '
            'Download sam_vit_b_01ec64.pth into backbone/ or pass --sam-checkpoint.'
        )

    try:
        ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    except TypeError:
        ckpt = torch.load(checkpoint_path, map_location='cpu')
    state = _unwrap_checkpoint_state(ckpt)
    own = encoder.state_dict()
    mapped = {}
    skipped = 0
    for key, value in state.items():
        key = _strip_image_encoder_prefix(str(key))
        if key in own and tuple(own[key].shape) == tuple(value.shape):
            mapped[key] = value
        else:
            skipped += 1
    missing, unexpected = encoder.load_state_dict(mapped, strict=False)
    print(
        f'[SAM] loaded image encoder tensors={len(mapped)} from {checkpoint_path}; '
        f'missing={len(missing)} unexpected={len(unexpected)} skipped={skipped}'
    )


class SamImageEncoderAdapter(nn.Module):
    """SAM image encoder wrapper with bicubic position-embedding interpolation."""

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.img_size = getattr(encoder, 'img_size', None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enc = self.encoder
        x = enc.patch_embed(x)
        if enc.pos_embed is not None:
            pos = enc.pos_embed
            if pos.shape[1:3] != x.shape[1:3]:
                pos = F.interpolate(
                    pos.permute(0, 3, 1, 2),
                    size=x.shape[1:3],
                    mode='bicubic',
                    align_corners=False,
                ).permute(0, 2, 3, 1)
            x = x + pos
        for blk in enc.blocks:
            x = blk(x)
        return enc.neck(x.permute(0, 3, 1, 2))


class TokenMLP(nn.Module):
    """Multi-layer perceptron mapping class tokens to dynamic mask filters."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, depth: int = 3):
        super().__init__()
        layers = []
        dims = [input_dim] + [hidden_dim] * (depth - 1) + [output_dim]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.GELU())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class SAMFreqBandDecoder(nn.Module):
    """SAM-style two-way transformer semantic decoder with SB-MoE and band tokens."""

    def __init__(self, in_dim: int = 256, num_classes: int = 6, spatial_size: int = 32,
                 num_bands: int = 3, transformer_dim: int = 256,
                 transformer_depth: int = 2, num_heads: int = 8):
        super().__init__()
        self.num_classes = num_classes
        self.num_bands = num_bands
        self.transformer_dim = transformer_dim
        self.spatial_size = spatial_size

        self.input_proj = nn.Sequential(
            nn.Conv2d(in_dim, transformer_dim, 1),
            nn.GroupNorm(min(32, transformer_dim), transformer_dim),
            nn.GELU(),
        )
        self.band_moe = ScaleBandMoE(
            dim=transformer_dim, spatial_size=spatial_size, num_bands=num_bands
        )
        self.quality_token = nn.Embedding(1, transformer_dim)
        self.class_tokens = nn.Embedding(num_classes, transformer_dim)
        self.band_tokens = nn.Embedding(num_bands, transformer_dim)
        self.global_to_class = nn.Linear(transformer_dim, transformer_dim)
        self.band_token_proj = nn.Sequential(
            nn.LayerNorm(transformer_dim),
            nn.Linear(transformer_dim, transformer_dim),
            nn.GELU(),
            nn.Linear(transformer_dim, transformer_dim),
        )
        self.pos_embed = nn.Parameter(
            torch.zeros(1, transformer_dim, spatial_size, spatial_size)
        )
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.transformer = TwoWayTransformer(
            depth=transformer_depth,
            embedding_dim=transformer_dim,
            num_heads=num_heads,
            mlp_dim=transformer_dim * 8,
            attention_downsample_rate=2,
        )
        self.class_band_router = nn.Linear(transformer_dim, num_bands)
        self.class_token_norm = nn.LayerNorm(transformer_dim)
        up_dim = transformer_dim // 8
        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(transformer_dim, transformer_dim // 4, kernel_size=2, stride=2),
            nn.GroupNorm(min(32, transformer_dim // 4), transformer_dim // 4),
            nn.GELU(),
            nn.ConvTranspose2d(transformer_dim // 4, up_dim, kernel_size=2, stride=2),
            nn.GELU(),
        )
        self.class_hypernet = TokenMLP(transformer_dim, transformer_dim, up_dim, depth=3)
        self.mask_refine = nn.Sequential(
            nn.Conv2d(num_classes, num_classes, 3, padding=1, groups=num_classes),
            nn.Conv2d(num_classes, num_classes, 1),
        )

    def _image_pe(self, x):
        if self.pos_embed.shape[-2:] == x.shape[-2:]:
            return self.pos_embed
        return F.interpolate(
            self.pos_embed, size=x.shape[-2:], mode='bicubic', align_corners=False
        )

    def _band_descriptors(self, x, routing):
        feat = x.flatten(2)
        route = routing.flatten(2)
        denom = route.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return torch.einsum('bns,bcs->bnc', route, feat) / denom

    def forward(self, f, out_size):
        x = self.input_proj(f)
        x, routing = self.band_moe(x, return_routing=True)
        b = x.shape[0]

        class_tokens = self.class_tokens.weight.unsqueeze(0).expand(b, -1, -1)
        class_tokens = class_tokens + self.global_to_class(x.mean(dim=(2, 3))).unsqueeze(1)
        quality_token = self.quality_token.weight.unsqueeze(0).expand(b, -1, -1)

        band_desc = self._band_descriptors(x, routing)
        band_tokens = self.band_tokens.weight.unsqueeze(0).expand(b, -1, -1)
        band_tokens = band_tokens + self.band_token_proj(band_desc)
        tokens = torch.cat([quality_token, class_tokens, band_tokens], dim=1)

        token_out, image_out = self.transformer(x, self._image_pe(x), tokens)

        class_out = token_out[:, 1:1 + self.num_classes]
        band_out = token_out[:, 1 + self.num_classes:1 + self.num_classes + self.num_bands]
        band_weights = F.softmax(self.class_band_router(class_out), dim=-1)
        band_context = torch.einsum('bkn,bnc->bkc', band_weights, band_out)
        class_out = self.class_token_norm(class_out + band_context)

        _, c, h, w = x.shape
        image_out = image_out.transpose(1, 2).reshape(b, c, h, w)
        upscaled = self.output_upscaling(image_out)
        hyper = self.class_hypernet(class_out)
        logits = torch.einsum('bkc,bchw->bkhw', hyper, upscaled)
        logits = logits + self.mask_refine(logits)
        logits = F.interpolate(logits, size=out_size, mode='bilinear', align_corners=False)
        return logits, routing


class FreqDAMoE(nn.Module):
    """FreqDA-MoE: LoRA-adapted SAM ViT-B encoder with SB-MoE semantic decoder."""

    def __init__(self, num_classes: int, img_size: int = 512, sam_checkpoint: str = None):
        super().__init__()
        self.num_classes = num_classes
        self.img_size = img_size
        grid = img_size // 16

        encoder = build_sam_vit_b_image_encoder()
        load_sam_image_encoder(encoder, sam_checkpoint)
        for p in encoder.parameters():
            p.requires_grad = False
        self._inject_lora_sam(encoder, r=4, alpha=4)

        self.backbone = SamImageEncoderAdapter(encoder)
        self.feat_dim = 256
        self.head = SAMFreqBandDecoder(
            in_dim=self.feat_dim,
            num_classes=num_classes,
            spatial_size=grid,
            num_bands=3,
            transformer_dim=256,
            transformer_depth=2,
            num_heads=8,
        )

    @staticmethod
    def _inject_lora_sam(encoder, r: int = 4, alpha: int = 4):
        for blk in encoder.blocks:
            if hasattr(blk, 'attn') and hasattr(blk.attn, 'qkv'):
                blk.attn.qkv = LoRALinear(blk.attn.qkv, r=r, alpha=alpha)

    def forward(self, img, need_routing: bool = False):
        f = self.backbone(img)
        logits, routing = self.head(f, out_size=img.shape[-2:])
        out = {'logits': logits}
        if need_routing:
            out['routing'] = routing
        return out

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def count_trainable(self):
        n_train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in self.parameters())
        return n_train, n_total


if __name__ == '__main__':
    torch.manual_seed(0)
    model = FreqDAMoE(num_classes=6, img_size=512, sam_checkpoint=None)
    img = torch.randn(1, 3, 512, 512)
    out = model(img, need_routing=True)
    n_train, n_tot = model.count_trainable()
    print(f'input={tuple(img.shape)} logits={tuple(out["logits"].shape)} routing={tuple(out["routing"].shape)}')
    print(f'trainable={n_train / 1e6:.2f}M / total={n_tot / 1e6:.2f}M ({100 * n_train / n_tot:.1f}%)')
