"""The pinned sentence-transformers model as an encoder (config EMBED: model, revision, batch size).
Kept apart from vn.embed so that importing vn.embed (or vn.load) does not load torch.
Device: the Mac GPU (torch "mps") when available, otherwise the CPU; if encoding on mps fails, the
model is reloaded on the cpu and the call repeated.
"""
import torch
from sentence_transformers import SentenceTransformer


def pick_device():
    """The Mac GPU (torch 'mps') when available, otherwise the CPU."""
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


def load_model(cfg, device='cpu'):
    """The pinned model at config EMBED['revision']."""
    return SentenceTransformer(cfg['model'], revision=cfg['revision'], device=device)


class Encoder:
    """encoder(list of str) -> unit-norm float32 vectors (one row per text)."""

    def __init__(self, cfg, device, log=print):
        self.cfg, self.device, self.log = cfg, device, log
        self.model = load_model(cfg, device)

    def __call__(self, texts):
        kw = dict(batch_size=self.cfg['batch_size'], normalize_embeddings=True, show_progress_bar=len(texts) > 50_000)
        try:
            return self.model.encode(texts, **kw)
        except RuntimeError as e:
            if self.device == 'cpu':
                raise
            self.log(f'encoding on {self.device} failed ({e}); falling back to cpu')
            self.model, self.device = load_model(self.cfg, 'cpu'), 'cpu'
            return self.model.encode(texts, **kw)
