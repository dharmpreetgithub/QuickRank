"""Two-tower retrieval encoder (PyTorch).

Input featurisation (both towers): hashed word uni/bi-grams + hashed character
3-5-grams (sklearn HashingVectorizer, MurmurHash3, deterministic across processes).
Character n-grams make the encoder robust to typos, morphology and transliteration
("pyaaz" / "pyaz"), which matters for both ESCI's noisy queries and Hinglish.

Architecture: a shared sparse EmbeddingBag over the hashed vocabulary (the
"fastText/DSSM" family), then separate query and product projection heads, then
L2 normalisation. Scoring is a dot product, so product vectors are precomputed and
served from an ANN index.

Training: softmax over in-batch negatives plus one mined hard negative per query
(a product the annotators labelled Irrelevant or Complement for that query), with
a learned temperature. No pretrained weights are used, so nothing depends on
external model downloads.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import HashingVectorizer

log = logging.getLogger("quickrank.two_tower")


class Featurizer:
    def __init__(self, n_word: int = 2 ** 18, n_char: int = 2 ** 18):
        self.n_word, self.n_char = n_word, n_char
        self.word = HashingVectorizer(n_features=n_word, ngram_range=(1, 2), alternate_sign=False, norm=None,
                                      token_pattern=r"(?u)\b\w+\b", lowercase=True)
        self.char = HashingVectorizer(n_features=n_char, analyzer="char_wb", ngram_range=(3, 5),
                                      alternate_sign=False, norm=None, lowercase=True)

    @property
    def dim(self) -> int:
        return self.n_word + self.n_char

    def transform(self, texts: list[str]) -> sp.csr_matrix:
        X = sp.hstack([self.word.transform(texts), self.char.transform(texts)], format="csr")
        X.data = np.log1p(X.data)                         # damp repeated n-grams
        norms = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()) + 1e-9
        X = sp.diags(1.0 / norms) @ X                     # each text's weights have unit L2 norm
        return X.tocsr().astype(np.float32)


def csr_to_bag(X: sp.csr_matrix):
    return (torch.from_numpy(X.indices.astype(np.int64)), torch.from_numpy(X.indptr[:-1].astype(np.int64)),
            torch.from_numpy(X.data.astype(np.float32)))


class TwoTower(nn.Module):
    def __init__(self, vocab: int, dim: int = 128):
        super().__init__()
        self.emb = nn.EmbeddingBag(vocab, dim, mode="sum", sparse=True)
        nn.init.normal_(self.emb.weight, std=0.05)
        self.q_head = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, dim))
        self.p_head = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, dim))
        self.log_temp = nn.Parameter(torch.tensor(math.log(0.05)))

    def _enc(self, bag, head):
        idx, off, w = bag
        return F.normalize(head(self.emb(idx, off, per_sample_weights=w)), dim=-1)

    def query(self, bag):
        return self._enc(bag, self.q_head)

    def product(self, bag):
        return self._enc(bag, self.p_head)


@dataclass
class TrainReport:
    epochs: int
    pairs: int
    seconds: float
    loss_by_epoch: list
    val_metric_by_epoch: list
    best_epoch: int = 0


class TwoTowerEncoder:
    """Featurizer + model + training loop + batched encoding."""

    def __init__(self, dim: int = 128, seed: int = 0, threads: int | None = None):
        torch.manual_seed(seed)
        if threads:
            torch.set_num_threads(threads)
        self.seed = seed
        self.feat = Featurizer()
        self.model = TwoTower(self.feat.dim, dim)

    def encode(self, texts: list[str], side: str, batch: int = 8192) -> np.ndarray:
        self.model.eval()
        out = []
        fn = self.model.query if side == "query" else self.model.product
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                out.append(fn(csr_to_bag(self.feat.transform(texts[i:i + batch]))).numpy())
        return np.vstack(out) if out else np.zeros((0, self.model.q_head[-1].out_features), np.float32)

    def fit(self, queries: list[str], pos_texts: list[str], hard_neg_texts: list[str | None], epochs: int = 4,
            batch: int = 512, lr: float = 3e-3, emb_lr: float = 3e-2, val_fn=None, patience: int = 1) -> TrainReport:
        rng = np.random.default_rng(self.seed)
        # Featurise per batch, not up front: at 970k pairs the precomputed sparse matrices alone
        # exceeded the 7 GB memory limit. HashingVectorizer is stateless, so this is equivalent.
        queries = np.asarray(queries, dtype=object)
        pos_texts = np.asarray(pos_texts, dtype=object)
        hard_neg_texts = np.asarray(hard_neg_texts, dtype=object)
        has_neg = np.array([t is not None for t in hard_neg_texts])
        dense = [p for n, p in self.model.named_parameters() if not n.startswith("emb.")]
        opt_dense = torch.optim.Adam(dense, lr=lr)
        opt_sparse = torch.optim.SparseAdam(list(self.model.emb.parameters()), lr=emb_lr)
        n = len(queries)
        steps_per_epoch = n // batch
        losses, vals = [], []
        best_val, best_state, best_epoch = -np.inf, None, 0
        t0 = time.time()
        for ep in range(epochs):
            self.model.train()
            perm = rng.permutation(n)
            tot = 0.0
            for s in range(steps_per_epoch):
                ix = perm[s * batch:(s + 1) * batch]
                q = self.model.query(csr_to_bag(self.feat.transform(queries[ix].tolist())))
                p = self.model.product(csr_to_bag(self.feat.transform(pos_texts[ix].tolist())))
                hn_ix = ix[has_neg[ix]]
                cands = p
                if len(hn_ix):
                    neg = self.model.product(csr_to_bag(self.feat.transform(hard_neg_texts[hn_ix].tolist())))
                    cands = torch.cat([p, neg])
                logits = q @ cands.T / self.model.log_temp.exp().clamp(min=0.01)
                # mask in-batch "negatives" that are the same query text (duplicates are false negatives)
                qtext = queries[ix]
                dup = torch.from_numpy((qtext[:, None] == qtext[None, :]) & ~np.eye(len(ix), dtype=bool))
                logits[:, : len(ix)] = logits[:, : len(ix)].masked_fill(dup, -1e4)
                loss = F.cross_entropy(logits, torch.arange(len(ix)))
                opt_dense.zero_grad()
                opt_sparse.zero_grad()
                loss.backward()
                opt_dense.step()
                opt_sparse.step()
                tot += float(loss.detach())
            losses.append(tot / max(steps_per_epoch, 1))
            v = val_fn(self) if val_fn else None
            vals.append(v)
            log.info("  two-tower epoch %d: loss %.4f  val %s  (%.0fs)", ep + 1, losses[-1], v, time.time() - t0)
            if v is not None:
                if v > best_val:          # keep the best epoch by validation metric (early stopping)
                    best_val, best_epoch = v, ep + 1
                    best_state = {k: t.detach().clone() for k, t in self.model.state_dict().items()}
                elif ep + 1 - best_epoch >= patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
            log.info("  restored epoch %d (val %.4f)", best_epoch, best_val)
        return TrainReport(len(losses), n, time.time() - t0, losses, vals, best_epoch)

    def save(self, path, half: bool = False) -> None:
        """half=True stores weights as float16 (deployment bundle: halves the 256 MB embedding table)."""
        state = self.model.state_dict()
        if half:
            state = {k: v.half() if v.is_floating_point() else v for k, v in state.items()}
        torch.save({"state": state, "dim": self.model.q_head[-1].out_features,
                    "n_word": self.feat.n_word, "n_char": self.feat.n_char}, path)

    @classmethod
    def load(cls, path, threads: int | None = None) -> TwoTowerEncoder:
        d = torch.load(path, map_location="cpu", weights_only=True)
        enc = cls(d["dim"], threads=threads)
        enc.feat = Featurizer(d["n_word"], d["n_char"])
        enc.model = TwoTower(enc.feat.dim, d["dim"])
        enc.model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in d["state"].items()})
        enc.model.eval()
        return enc
