"""Embedders: text -> vectors, so "similar meaning" becomes "nearby vectors".

Two kinds, deliberately, so we can compare them:

  tfidf   Keyword vectors. Each dimension is a word (or word pair); weight = how often it appears
          in this text, times how rare it is across all texts (TF x IDF). Fast, explainable, no
          download. Weakness: "brute force" and "password guessing" share no words, so no match.
  minilm  A small neural sentence model (sentence-transformers/all-MiniLM-L6-v2, 384 numbers per
          text, about 90 MB, free, runs on a laptop CPU). Places texts with similar MEANING close
          together even when the words differ. Weakness: a black box; reads at most about 256 word
          pieces per text (our chunks are at most 900 characters to stay near that).

Both return L2-normalised vectors, so a dot product equals cosine similarity (1 = same direction).
"""
from __future__ import annotations

import logging

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

log = logging.getLogger(__name__)

MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True, min_df=1,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9]+\b",
        )
        self.fitted = False

    def fit(self, texts: list[str]) -> TfidfEmbedder:
        self.vectorizer.fit(texts)
        self.fitted = True
        return self

    def encode(self, texts: list[str]) -> sparse.csr_matrix:
        if not self.fitted:
            raise RuntimeError("TfidfEmbedder must be fitted on the knowledge texts first")
        return self.vectorizer.transform(texts)   # rows already L2-normalised

    def describe(self) -> dict:
        return {"embedder": self.name, "vocabulary": len(self.vectorizer.vocabulary_)}


class MiniLMEmbedder:
    name = "minilm"

    def __init__(self, model_name: str = MINILM_MODEL, model=None, batch_size: int = 64):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = model          # tests inject a fake model here

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "The minilm embedder needs sentence-transformers:  pip install -e \".[rag]\""
                ) from exc
            log.info("Loading %s (downloaded once, then cached)", self.model_name)
            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def fit(self, texts: list[str]) -> MiniLMEmbedder:   # nothing to learn: the model is pretrained
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self._load().encode(list(texts), batch_size=self.batch_size,
                                   normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)

    def describe(self) -> dict:
        return {"embedder": self.name, "model": self.model_name}

    def __getstate__(self):   # never pickle the neural model itself; reload it by name
        state = self.__dict__.copy()
        state["_model"] = None
        return state


def make_embedder(name: str):
    if name == "tfidf":
        return TfidfEmbedder()
    if name == "minilm":
        return MiniLMEmbedder()
    raise ValueError(f"Unknown embedder {name!r}; choose tfidf or minilm")
