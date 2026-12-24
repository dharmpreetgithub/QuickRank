"""Hashed word + character n-gram features for the two-tower encoders.

Kept free of PyTorch so the torch-free serving path (quickrank/serving/catalog_lite.py) uses the very same
featuriser as training and the FastAPI engine. `quickrank.models.two_tower` re-exports it.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer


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
