"""Sensor encoders, the eight objectives in Section 3 and checkpoint selection."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OBJECTIVES = {
    "joint_pred": "Joint forward prediction",
    "joint_cpc": "Joint CPC",
    "xlag_clip": "Ordered lagged contrast",
    "uni_pred": "Separate prediction",
    "joint_pred_sym": "Symmetric joint prediction",
    "clip": "Same-time contrast",
    "xlag_clip_hidden_order": "Hidden-sign lagged contrast",
    "rec": "Reconstruction",
}
COSINE = {"joint_cpc", "xlag_clip", "xlag_clip_hidden_order", "clip"}


def mlp(sizes, final_activation=False):
    layers = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2 or final_activation:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class Encoder(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.backbone = mlp([inputs, 128, 128], final_activation=True)
        self.projector = mlp([128, 128, width])

    def forward(self, x):
        h = self.backbone(x)
        return h, self.projector(h)


def info_nce(a, b):
    logits = F.normalize(a) @ F.normalize(b).T / 0.1
    labels = torch.arange(len(a))
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def prediction_loss(predict, a, b, symmetric=False):
    error = F.mse_loss(predict(a), b)
    if symmetric:
        error = (error + F.mse_loss(predict(b), a)) / 2
    z = torch.cat([a, b])
    z = z - z.mean(0)
    variance = F.relu(1 - torch.sqrt(z.var(0) + 1e-4)).mean()
    cov = z.T @ z / (len(z) - 1)
    off_diag = cov - torch.diag(cov.diag())
    return 25 * (error + variance + off_diag.square().sum() / z.shape[1])


class Model(nn.Module):
    """The placement control changes only the inputs and number of towers."""

    def __init__(self, objective, dims, width=4, views="XY"):
        super().__init__()
        self.objective, self.views = objective, views
        self.enc_x = Encoder(dims[0], width)
        if views != "X":
            self.enc_y = Encoder(dims[1] if views == "XY" else dims[0], width)
        if objective == "rec":
            self.dec_x = mlp([width, 128, 128, dims[0]])
            self.dec_y = mlp([width, 128, 128, dims[1]])
        if objective == "uni_pred":
            self.pred_x = mlp([width, 64, width])
            self.pred_y = mlp([width, 64, width])
        if objective in {"joint_pred", "joint_pred_sym", "joint_cpc"}:
            d = width * len(views)
            self.predict = mlp([d, 64, d])

    def encode(self, x, y):
        codes = [self.enc_x(x)]
        if self.views != "X":
            codes.append(self.enc_y(x if self.views == "XX" else y))
        return list(zip(*codes))  # backbone and projector outputs, each grouped by sensor

    def loss(self, xa, ya, xb, yb):
        name = self.objective
        if name in {"xlag_clip", "xlag_clip_hidden_order"}:
            return info_nce(self.enc_x(xa)[1], self.enc_y(yb)[1])
        _, a = self.encode(xa, ya)
        if name == "rec":
            return (F.mse_loss(self.dec_x(a[0]), xa) + F.mse_loss(self.dec_y(a[1]), ya)) / 2
        if name == "clip":
            return info_nce(a[0], a[1])
        _, b = self.encode(xb, yb)
        if name == "uni_pred":
            return (prediction_loss(self.pred_x, a[0], b[0]) +
                    prediction_loss(self.pred_y, a[1], b[1])) / 2
        a, b = torch.cat(a, -1), torch.cat(b, -1)
        if name == "joint_cpc":
            return info_nce(self.predict(a), b)
        if name in {"joint_pred", "joint_pred_sym"}:
            return prediction_loss(self.predict, a, b, symmetric=name == "joint_pred_sym")
        raise ValueError(name)

    @torch.no_grad()
    def features(self, x, y):
        h, z = self.encode(torch.as_tensor(x), torch.as_tensor(y))
        raw = torch.cat(z, -1).numpy()
        normalized = torch.cat([F.normalize(v, dim=-1) for v in z], -1).numpy()
        return dict(backbone=torch.cat(h, -1).numpy(), raw=raw, normalized=normalized,
                    projector=normalized if self.objective in COSINE else raw)


def fit(objective, sampler, seed, steps, *, dims=(16, 16), width=4, views="XY", validation=None):
    """Select the lowest validation loss on a fixed sample of 4,096 pairs."""
    torch.manual_seed(seed)
    model = Model(objective, dims, width, views)
    if objective == "random":
        return model.eval()

    def batch(draw, size, rng):
        xa, ya, xb, yb = draw(size, rng)
        if objective == "xlag_clip_hidden_order":
            # Each positive pair uses a fair, independent choice of lag sign.
            swap = rng.random((size, 1)) < 0.5
            xa, yb = np.where(swap, xb, xa), np.where(swap, ya, yb)
        return tuple(map(torch.as_tensor, (xa, ya, xb, yb)))

    rng = np.random.default_rng(seed + 1000)
    val = batch(validation or sampler, 4096, np.random.default_rng(seed + 2000))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    best, state = np.inf, None
    for step in range(1, steps + 1):
        loss = model.loss(*batch(sampler, 512, rng))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 250 == 0 or step == steps:
            with torch.no_grad():
                value = np.mean([model.loss(*chunk).item()
                                 for chunk in zip(*(v.split(1024) for v in val))])
            if value < best:
                best, state = value, deepcopy(model.state_dict())
    if state is None:
        raise FloatingPointError(f"No finite validation loss for {objective}, seed {seed}")
    model.load_state_dict(state)
    return model.eval()
