"""WARPJEPA: unified multimodal joint-embedding predictive architecture (research prototype)."""
from .model import OmniJEPA, build_model, count_params
from .data import SyntheticMultimodalDataset, make_batch
from .train import train, evaluate_model, save_checkpoint, load_checkpoint
__all__ = ['OmniJEPA', 'build_model', 'count_params', 'SyntheticMultimodalDataset', 'make_batch',
           'train', 'evaluate_model', 'save_checkpoint', 'load_checkpoint']
