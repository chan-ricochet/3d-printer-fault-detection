"""Anomaly scorers. All are trained on normal windows only.

Audio-only references
  A_knn  pooled log-mel embedding, mean distance to the k nearest normal windows
  A_ae   frame autoencoder with a constant (dummy) context of the same size as C
Commands-only
  P      kNN on the context vector alone (the leakage baseline)
Multimodal
  LF     late fusion: z(A_knn) + z(P), i.e. simply adding the two scores
  B      context-gated kNN: audio kNN among the normal windows with the most similar commands
  C      FiLM autoencoder: context scales and shifts every hidden layer
  D      consistency: predict the context from the audio; score = standardised prediction error
  DA     z(D) + z(A_knn)
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def _t(x, device):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)


# --------------------------------------------------------------------------- embeddings
class AudioEmbedder:
    """Per-window mean and std of each mel band, standardised, then PCA."""

    def __init__(self, pca_dim: int):
        self.pca_dim = pca_dim

    @staticmethod
    def pooled(logmel: np.ndarray) -> np.ndarray:
        x = logmel.astype(np.float32)
        return np.concatenate([x.mean(axis=2), x.std(axis=2)], axis=1)

    def fit(self, logmel_train: np.ndarray):
        z = self.pooled(logmel_train)
        self.mu, self.sd = z.mean(0), z.std(0) + 1e-6
        zs = (z - self.mu) / self.sd
        _, _, vt = np.linalg.svd(zs - zs.mean(0), full_matrices=False)
        self.center = zs.mean(0)
        self.components = vt[: min(self.pca_dim, vt.shape[0])]
        return self

    def standardized(self, logmel: np.ndarray) -> np.ndarray:
        return (self.pooled(logmel) - self.mu) / self.sd

    def transform(self, logmel: np.ndarray) -> np.ndarray:
        return (self.standardized(logmel) - self.center) @ self.components.T


class Standardizer:
    def fit(self, x: np.ndarray):
        self.mu, self.sd = x.mean(0), np.maximum(x.std(0), 1e-3)
        return self

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mu) / self.sd


# --------------------------------------------------------------------------- kNN family
def knn_score(train: np.ndarray, query: np.ndarray, k: int, device: str, chunk: int = 2048) -> np.ndarray:
    tr = _t(train, device)
    out = []
    for s in range(0, len(query), chunk):
        d = torch.cdist(_t(query[s:s + chunk], device), tr)
        out.append(d.topk(k, dim=1, largest=False).values.mean(1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def gated_knn_score(emb_tr, ctx_tr, emb_q, ctx_q, k: int, m: int, device: str, chunk: int = 512):
    """Audio distance to the k nearest normal windows among the m with the closest context."""
    et, ct = _t(emb_tr, device), _t(ctx_tr, device)
    m = min(m, len(et))
    out = []
    for s in range(0, len(emb_q), chunk):
        cq = _t(ctx_q[s:s + chunk], device)
        nn_idx = torch.cdist(cq, ct).topk(m, dim=1, largest=False).indices          # [q, m]
        cand = et[nn_idx]                                                            # [q, m, d]
        eq = _t(emb_q[s:s + chunk], device).unsqueeze(1)
        d = (cand - eq).pow(2).sum(-1).sqrt()
        out.append(d.topk(min(k, m), dim=1, largest=False).values.mean(1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


# --------------------------------------------------------------------------- FiLM autoencoder
FRAMES = 5


def frame_vectors(logmel: torch.Tensor) -> torch.Tensor:
    """[W, M, T] -> [W, T-4, M*5] stacked consecutive frames (as in the DCASE baseline)."""
    w, mb, t = logmel.shape
    n = t - FRAMES + 1
    parts = [logmel[:, :, i:i + n] for i in range(FRAMES)]
    return torch.cat(parts, dim=1).transpose(1, 2)


class FiLMAE(nn.Module):
    def __init__(self, in_dim: int, ctx_dim: int, widths=(256, 128), bottleneck=32):
        super().__init__()
        self.enc = nn.ModuleList()
        self.dec = nn.ModuleList()
        dims = [in_dim, *widths]
        for a, b in zip(dims[:-1], dims[1:]):
            self.enc.append(nn.Linear(a, b))
        self.code = nn.Linear(widths[-1], bottleneck)
        ddims = [bottleneck, *reversed(widths)]
        for a, b in zip(ddims[:-1], ddims[1:]):
            self.dec.append(nn.Linear(a, b))
        self.out = nn.Linear(widths[0], in_dim)
        hidden = list(widths) + [bottleneck] + list(reversed(widths))
        self.film = nn.Sequential(nn.Linear(ctx_dim, 64), nn.ReLU(), nn.Linear(64, 2 * sum(hidden)))
        self.hidden = hidden
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        # x: [W, V, D], ctx: [W, C]; one FiLM (gamma, beta) per window and layer.
        gb = self.film(ctx)
        params, o = [], 0
        for h in self.hidden:
            params.append((1 + gb[:, o:o + h].unsqueeze(1), gb[:, sum(self.hidden) + o: sum(self.hidden) + o + h].unsqueeze(1)))
            o += h
        li = 0
        for layer in self.enc:
            g, b = params[li]; li += 1
            x = torch.relu(layer(x) * g + b)
        g, b = params[li]; li += 1
        x = torch.relu(self.code(x) * g + b)
        for layer in self.dec:
            g, b = params[li]; li += 1
            x = torch.relu(layer(x) * g + b)
        return self.out(x)


class FiLMScorer:
    def __init__(self, ctx_dim: int, use_context: bool, epochs: int, batch: int, lr: float,
                 device: str, seed: int):
        self.ctx_dim, self.use_context = ctx_dim, use_context
        self.epochs, self.batch, self.lr, self.device, self.seed = epochs, batch, lr, device, seed

    def _ctx(self, ctx: np.ndarray) -> torch.Tensor:
        c = _t(ctx, self.device)
        return c if self.use_context else torch.zeros_like(c)

    def fit(self, logmel: np.ndarray, ctx: np.ndarray):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        x = torch.as_tensor(logmel.astype(np.float32))
        self.mu = x.mean(dim=(0, 2), keepdim=True)
        self.sd = x.std(dim=(0, 2), keepdim=True) + 1e-3
        in_dim = logmel.shape[1] * FRAMES
        self.model = FiLMAE(in_dim, self.ctx_dim).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.history = []
        for ep in range(self.epochs):
            order = rng.permutation(len(logmel))
            losses = []
            self.model.train()
            for s in range(0, len(order), self.batch):
                idx = order[s:s + self.batch]
                xb = ((x[idx] - self.mu) / self.sd).to(self.device)
                v = frame_vectors(xb)
                rec = self.model(v, self._ctx(ctx[idx]))
                loss = (rec - v).pow(2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                losses.append(loss.item())
            self.history.append(float(np.mean(losses)))
        return self

    @torch.no_grad()
    def score(self, logmel: np.ndarray, ctx: np.ndarray, chunk: int = 512) -> np.ndarray:
        self.model.eval()
        out = []
        for s in range(0, len(logmel), chunk):
            xb = ((torch.as_tensor(logmel[s:s + chunk].astype(np.float32)) - self.mu) / self.sd).to(self.device)
            v = frame_vectors(xb)
            rec = self.model(v, self._ctx(ctx[s:s + chunk]))
            out.append((rec - v).pow(2).mean(dim=(1, 2)).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)


# --------------------------------------------------------------------------- consistency model
class ConsistencyScorer:
    """Predict the (standardised) context from the audio embedding."""

    def __init__(self, in_dim: int, ctx_dim: int, epochs: int, lr: float, device: str, seed: int):
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(in_dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                                 nn.Linear(256, ctx_dim)).to(device)
        self.epochs, self.lr, self.device, self.seed = epochs, lr, device, seed

    def fit(self, emb: np.ndarray, ctx: np.ndarray, batch: int = 512):
        rng = np.random.default_rng(self.seed)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        x, y = _t(emb, self.device), _t(ctx, self.device)
        self.history = []
        for _ in range(self.epochs):
            order = rng.permutation(len(x))
            losses = []
            for s in range(0, len(order), batch):
                idx = order[s:s + batch]
                loss = (self.net(x[idx]) - y[idx]).pow(2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                losses.append(loss.item())
            self.history.append(float(np.mean(losses)))
        self.res_sd = np.ones(ctx.shape[1], np.float32)
        return self

    @torch.no_grad()
    def residuals(self, emb: np.ndarray, ctx: np.ndarray) -> np.ndarray:
        return (self.net(_t(emb, self.device)) - _t(ctx, self.device)).cpu().numpy()

    def calibrate(self, emb_normal: np.ndarray, ctx_normal: np.ndarray):
        self.res_sd = np.maximum(self.residuals(emb_normal, ctx_normal).std(0), 1e-3)
        return self

    def score(self, emb: np.ndarray, ctx: np.ndarray) -> np.ndarray:
        r = self.residuals(emb, ctx) / self.res_sd
        return (r ** 2).mean(1)
