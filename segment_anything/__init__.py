"""Minimal SAM exports used by FreqDA-MoE.

The paper model uses only the image encoder and the two-way transformer. The
original prompt encoder, mask decoder, predictor, and automatic mask generator
are intentionally not imported into the active runtime path.
"""

from .modeling.image_encoder import ImageEncoderViT
from .modeling.transformer import TwoWayTransformer

__all__ = ['ImageEncoderViT', 'TwoWayTransformer']
