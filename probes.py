"""Frozen-code direction classification and single-frame factor regression."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models import mlp


def whitener(train: np.ndarray):
    flat = train.reshape(-1, train.shape[-1]).astype(np.float64)
    mu = flat.mean(0)
    cov = np.cov(flat, rowvar=False).reshape(flat.shape[1], flat.shape[1])
    lam, V = np.linalg.eigh(cov)
    order = np.argsort(lam)[::-1]
    lam, V = lam[order], V[:, order]
    keep = lam > 1e-6 * max(lam[0], 1e-12)
    W = V[:, keep][:, :128] / np.sqrt(lam[keep][:128])
    return lambda a: ((a - mu) @ W).astype(np.float32)


def quad_features(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    d = a.shape[-1]
    iu = torch.triu_indices(d, d, 0)
    upper = torch.triu_indices(d, d, 1)
    qa = (a[:, iu[0]] * a[:, iu[1]]) - (b[:, iu[0]] * b[:, iu[1]])
    bl = a[:, upper[0]] * b[:, upper[1]] - a[:, upper[1]] * b[:, upper[0]]
    return torch.cat([a - b, qa, bl], -1)


def _pairs(z: torch.Tensor):
    d = z.shape[-1]
    return z[:, :-1].reshape(-1, d), z[:, 1:].reshape(-1, d)


def _fit_quad(Ftr, Fva, l2s=(1e-4, 1e-3, 1e-2)):
    """Antisymmetry makes the forward-only loss equal to the balanced loss."""
    mu_sd = Ftr.std(0) + 1e-6
    Ftr_s, Fva_s = Ftr / mu_sd, Fva / mu_sd
    best = (np.inf, None)
    for l2 in l2s:
        w = torch.zeros(Ftr.shape[1], requires_grad=True)
        opt = torch.optim.LBFGS([w], lr=1.0, max_iter=200, history_size=20,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.softplus(-(Ftr_s @ w)).mean() + l2 * (w ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            vl = F.softplus(-(Fva_s @ w)).mean().item()
        if vl < best[0]:
            best = (vl, w.detach().clone())
    vl, w = best
    return vl, lambda features: (features / mu_sd) @ w


class PairMLP(nn.Module):
    def __init__(self, d, hidden=64):
        super().__init__()
        self.h = mlp([2 * d, hidden, hidden, 1])

    def forward(self, a, b):
        return (self.h(torch.cat([a, b], -1)) - self.h(torch.cat([b, a], -1))).squeeze(-1)


def _train(net, train, val, loss, seed, steps, decay):
    """Use the validation loss to select a neural probe checkpoint."""
    rng = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=decay)
    best, state = np.inf, None
    for step in range(1, steps + 1):
        idx = torch.randint(len(train[0]), (512,), generator=rng)
        optimizer.zero_grad(set_to_none=True)
        loss(net, *(t[idx] for t in train)).backward()
        optimizer.step()
        if step % 100 == 0 or step == steps:
            with torch.no_grad():
                value = loss(net, *val).item()
            if value < best:
                best, state = value, deepcopy(net.state_dict())
    if state is None:
        raise FloatingPointError("No finite probe validation loss")
    net.load_state_dict(state)
    return best, net.eval()


def direction(codes, seed, steps):
    """Compare two antisymmetric scores by validation pair log loss."""
    whiten = whitener(codes[0])
    train, val, test = [torch.from_numpy(whiten(z)) for z in codes]
    a, b = _pairs(train)
    c, d = _pairs(val)

    def quadratic(x, y):
        return quad_features(x[:, :32], y[:, :32])

    q_loss, predict = _fit_quad(quadratic(a, b), quadratic(c, d))
    torch.manual_seed(seed)
    m_loss, net = _train(PairMLP(a.shape[1]), (a, b), (c, d),
                         lambda model, x, y: F.softplus(-model(x, y)).mean(),
                         seed, steps, 1e-4)
    with torch.no_grad():
        x, y = _pairs(test)
        if q_loss <= m_loss:
            scores = predict(quadratic(x, y))
        else:
            scores = net(x, y)
        scores = scores.reshape(len(test), -1).numpy()
    # Reversal negates each window score. Count a tie as half correct.
    sums = scores.sum(axis=1)
    return dict(accuracy=float(np.mean(sums > 0) + 0.5 * np.mean(sums == 0)),
                gain=float(np.log(2) - np.logaddexp(0, -scores).mean()),
                head="quadratic" if q_loss <= m_loss else "mlp", pcs=train.shape[-1])


def factors(codes, states, seed, steps):
    """Estimate held-out R², averaging coordinates within each factor group."""
    x = [z.reshape(-1, z.shape[-1]) for z in codes]
    y = [s.reshape(-1, s.shape[-1]).astype(float) for s in states]
    idx = np.random.default_rng(seed).choice(len(y[2]), min(8192, len(y[2])), replace=False)
    x[2], y[2] = x[2][idx], y[2][idx]
    whiten = whitener(x[0])
    train, val, test = [torch.from_numpy(whiten(z)) for z in x]
    mu, sd = y[0].mean(0), y[0].std(0) + 1e-8
    a, b = [torch.tensor((v - mu) / sd, dtype=torch.float32) for v in y[:2]]
    torch.manual_seed(seed)
    net = mlp([train.shape[1], 64, 64, a.shape[1]])
    _, net = _train(net, (train, a), (val, b), lambda model, z, t: F.mse_loss(model(z), t),
                    seed, steps, 1e-5)
    with torch.no_grad():
        pred = net(test).numpy() * sd + mu
    r2 = 1 - np.mean((pred - y[2]) ** 2, axis=0) / y[2].var(axis=0)
    return dict(shared_r2=float(r2[:8].mean()), rotation_r2=float(r2[8:10].mean()))
