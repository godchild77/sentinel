"""Autoencoder anomaly detector (PyTorch).

Idea in one sentence: squeeze each flow through a narrow "bottleneck" and try to rebuild it.
If the network has only ever seen NORMAL traffic, it becomes good at rebuilding normal flows and
bad at rebuilding anything else, so a big rebuild error means "this does not look normal".

    flow x  ->  encoder  ->  small code z (8 numbers)  ->  decoder  ->  rebuilt x_hat
    error(x) = mean over features of (x - x_hat) ** 2        <- this is the anomaly score

Why this can beat Isolation Forest: it learns how features move TOGETHER (for example packet
sizes and byte counts), so a flow whose features are individually normal but jointly odd still
rebuilds badly. Like Isolation Forest it can miss attacks that look like ordinary small flows.

Training modes (labels are never used to learn weights, only to choose which rows to use):
  benign_only=True   train on benign rows only (needs trusted normal data)
  benign_only=False  train on every row and hope attacks are rare enough to be ignored

Leakage rules kept here:
  * The early-stopping holdout is carved out of the TRAINING benign rows, never from validation.
  * The score scale ("ref") comes from that same holdout.
  * The decision threshold is chosen later, on the validation split, in train.py.

Score for the shared (fit / predict_proba) interface, squashed into (0, 1):
    s = err / (err + ref),  ref = 99th percentile of holdout benign error
so s = 0.5 means "error equals what only 1% of normal training flows reach". This is a handy
default, but it is NOT a probability; the real threshold is tuned on validation.
"""
from __future__ import annotations

import logging
import time

import numpy as np

log = logging.getLogger(__name__)


def _require_torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - exercised only without torch
        raise ImportError(
            "The autoencoder needs PyTorch. Install it with:  pip install torch\n"
            "(or  pip install -e \".[dev,explain,deep]\")"
        ) from exc
    return torch


def build_network(n_features: int, hidden: tuple[int, ...], bottleneck: int):
    """Mirror-image MLP: n -> hidden... -> bottleneck -> ...hidden reversed -> n."""
    torch = _require_torch()
    nn = torch.nn

    sizes = [n_features, *hidden, bottleneck]
    enc: list = []
    for a, b in zip(sizes[:-2], sizes[1:-1], strict=True):
        enc += [nn.Linear(a, b), nn.ReLU()]
    enc.append(nn.Linear(sizes[-2], sizes[-1]))  # the code itself: linear, no ReLU

    rsizes = sizes[::-1]
    dec: list = []
    for a, b in zip(rsizes[:-2], rsizes[1:-1], strict=True):
        dec += [nn.Linear(a, b), nn.ReLU()]
    dec.append(nn.Linear(rsizes[-2], rsizes[-1]))  # output: linear, rebuilds standardized values

    class _AE(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(*enc)
            self.decoder = nn.Sequential(*dec)

        def forward(self, x):
            return self.decoder(self.encoder(x))

    return _AE()


class AutoencoderDetector:
    def __init__(
        self,
        benign_only: bool = True,
        hidden: tuple[int, ...] = (64, 32),
        bottleneck: int = 8,
        epochs: int = 30,
        batch_size: int = 512,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        patience: int = 3,
        holdout_fraction: float = 0.1,
        clip: float = 10.0,
        ref_quantile: float = 0.99,
        seed: int = 42,
    ):
        self.benign_only = benign_only
        self.hidden = tuple(hidden)
        self.bottleneck = bottleneck
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.patience = patience
        self.holdout_fraction = holdout_fraction
        self.clip = clip
        self.ref_quantile = ref_quantile
        self.seed = seed

    # ---- helpers ---------------------------------------------------------------------------
    def _to_array(self, X) -> np.ndarray:
        """float32 matrix, clipped so a few extreme flows cannot dominate the loss."""
        arr = np.asarray(X, dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ValueError(
                "Autoencoder input contains NaN or inf; run the feature pipeline first"
            )
        return np.clip(arr, -self.clip, self.clip)

    # ---- training --------------------------------------------------------------------------
    def fit(self, X, y=None):
        torch = _require_torch()
        self.feature_names_ = list(X.columns) if hasattr(X, "columns") else None

        if self.benign_only and y is not None:
            keep = np.flatnonzero(np.asarray(y) == 0)
            if len(keep) == 0:
                raise ValueError("benign_only=True but no benign rows (y == 0) were given")
            X = X.iloc[keep] if hasattr(X, "iloc") else np.asarray(X)[keep]
        data = self._to_array(X)
        n, d = data.shape
        self.n_features_ = d
        if n < 20:
            raise ValueError(f"Need at least 20 training rows, got {n}")

        rng = np.random.default_rng(self.seed)
        order = rng.permutation(n)
        n_hold = max(int(n * self.holdout_fraction), 1)
        hold, train = data[order[:n_hold]], data[order[n_hold:]]
        self.n_fit_rows_ = len(train)

        torch.manual_seed(self.seed)
        net = build_network(d, self.hidden, self.bottleneck)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        train_t, hold_t = torch.from_numpy(train), torch.from_numpy(hold)

        best_loss, best_state, bad_epochs = float("inf"), None, 0
        self.history_: list[dict] = []
        t0 = time.time()
        for epoch in range(1, self.epochs + 1):
            net.train()
            perm = torch.from_numpy(rng.permutation(len(train)))
            running = 0.0
            for start in range(0, len(train), self.batch_size):
                batch = train_t[perm[start:start + self.batch_size]]
                opt.zero_grad()
                loss = torch.mean((net(batch) - batch) ** 2)
                loss.backward()
                opt.step()
                running += loss.item() * len(batch)
            net.eval()
            with torch.no_grad():
                hold_loss = float(torch.mean((net(hold_t) - hold_t) ** 2))
            train_loss = running / len(train)
            self.history_.append({"epoch": epoch, "train_loss": round(train_loss, 5),
                                  "holdout_loss": round(hold_loss, 5)})
            log.info("epoch %2d  train %.5f  holdout %.5f", epoch, train_loss, hold_loss)

            if hold_loss < best_loss - 1e-6:
                best_loss = hold_loss
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    log.info("early stop at epoch %d (best holdout %.5f)", epoch, best_loss)
                    break

        net.load_state_dict(best_state)
        net.eval()
        self.net_ = net
        self.best_holdout_loss_ = best_loss
        self.fit_seconds_ = round(time.time() - t0, 1)

        hold_err = self._errors(hold)
        self.ref_ = float(max(np.quantile(hold_err, self.ref_quantile), 1e-12))
        return self

    # ---- saving ----------------------------------------------------------------------------
    # The network class is built inside a function (so importing this file does not need torch),
    # and Python cannot pickle such a class. So we save the plain weights and rebuild the
    # network when loading.
    def __getstate__(self):
        state = self.__dict__.copy()
        net = state.pop("net_", None)
        state["_weights"] = None if net is None else net.state_dict()
        return state

    def __setstate__(self, state):
        weights = state.pop("_weights", None)
        self.__dict__.update(state)
        if weights is not None:
            net = build_network(self.n_features_, self.hidden, self.bottleneck)
            net.load_state_dict(weights)
            net.eval()
            self.net_ = net

    # ---- scoring ---------------------------------------------------------------------------
    def _errors(self, arr: np.ndarray, per_feature: bool = False, chunk: int = 65_536):
        torch = _require_torch()
        out = []
        with torch.no_grad():
            for start in range(0, len(arr), chunk):
                batch = torch.from_numpy(arr[start:start + chunk])
                sq = (self.net_(batch) - batch) ** 2
                out.append(sq.numpy() if per_feature else sq.mean(dim=1).numpy())
        if not out:
            return np.empty((0, arr.shape[1])) if per_feature else np.empty(0)
        return np.concatenate(out).astype(np.float64)

    def anomaly_score(self, X) -> np.ndarray:
        """Mean squared rebuild error per flow. Higher = less normal. Unbounded."""
        return self._errors(self._to_array(X))

    def feature_errors(self, X) -> np.ndarray:
        """Squared rebuild error per flow AND feature: shape (n_rows, n_features)."""
        return self._errors(self._to_array(X), per_feature=True)

    def top_error_features(self, X, k: int = 5) -> list[list[tuple[str, float]]]:
        """For each row, the k features the network could not rebuild (explanation of an alert)."""
        names = self.feature_names_ or [
            f"f{i}" for i in range(self._first_layer().in_features)
        ]
        errs = self.feature_errors(X)
        result = []
        for row in errs:
            idx = np.argsort(row)[::-1][:k]
            result.append([(names[i], float(row[i])) for i in idx])
        return result

    def _first_layer(self):
        return self.net_.encoder[0]

    def predict_proba(self, X) -> np.ndarray:
        err = self.anomaly_score(X)
        s = err / (err + self.ref_)
        return np.column_stack([1.0 - s, s])
