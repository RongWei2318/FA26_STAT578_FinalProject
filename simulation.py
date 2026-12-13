"""Stationary Gaussian sensors and the exact three-state benchmark."""
from collections import defaultdict
from itertools import product

import numpy as np

TAU = np.array([4, 1.5, 1, 0.8, 0.6, 0.5, 0.4, 0.3])


class Mixer:
    """Fixed random injective map R^din -> R^dout (dout >= din)."""

    def __init__(self, din: int, dout: int, seed: int):
        rng = np.random.default_rng(seed)
        self.W0 = np.linalg.qr(rng.normal(size=(dout, din)))[0]
        self.Ws = [np.linalg.qr(rng.normal(size=(dout, dout)))[0] for _ in range(4)]
        self.bs = [0.3 * rng.normal(size=dout) for _ in range(3)]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        h = x @ self.W0.T
        for W, b in zip(self.Ws[:3], self.bs):
            h = h @ W.T + b
            h = np.where(h > 0, h, 0.2 * h)
        return h @ self.Ws[3].T


class Gaussian:
    """Main model at T/4 or matched placement controls at T/8."""

    def __init__(self, seed, placement="main"):
        # Controls have two private coordinates per sensor. Unused ones decay independently.
        self.private = p = 1 if placement == "main" else 2
        self.lag = 0.25 if placement == "main" else 0.125
        self.pair = [8, 9 if placement == "both_X" else 8 + p]
        self.dim = 8 + 2 * p
        self.mx = Mixer(10 + p, 16, 10000 + seed)
        self.my = Mixer(10 + p, 16, 20000 + seed)
        rng = np.random.default_rng(5000 + seed)
        x, y = self.observe(rng.standard_normal((50000, self.dim)), rng)
        self.stats = [(v.mean(0), v.std(0) + 1e-6) for v in (x, y)]

    def observe(self, s, rng, noisy_only=False):
        def sensor(private):
            shared = s[..., :8] + 0.2 * np.sqrt(self.private) * rng.normal(size=s[..., :8].shape)
            return np.concatenate([shared, private + 0.2 * rng.normal(size=private.shape)], -1)

        x, y = sensor(s[..., 8:8+self.private]), sensor(s[..., 8+self.private:])
        if noisy_only:
            return np.concatenate([x, y], -1)
        shape = (*s.shape[:-1], 2)
        return (self.mx(np.concatenate([x, rng.normal(size=shape)], -1)),
                self.my(np.concatenate([y, rng.normal(size=shape)], -1)))

    def states(self, n, frames, lag, rng):
        # Stationary covariance I implies innovation covariance I - F F^T.
        decay = np.exp(-lag / np.r_[TAU, np.full(2 * self.private, 0.5)])
        decay[self.pair] = np.exp(-0.5 * lag)
        transition = np.diag(decay)
        c, s = np.cos(2 * np.pi * lag), np.sin(2 * np.pi * lag)
        transition[np.ix_(self.pair, self.pair)] = decay[8] * np.array([[c, -s], [s, c]])
        noise = np.sqrt(1 - decay**2 + 1e-12)
        state = np.empty((n, frames, self.dim))
        state[:, 0] = rng.standard_normal((n, self.dim))
        for t in range(1, frames):
            state[:, t] = state[:, t - 1] @ transition.T + noise * rng.standard_normal((n, self.dim))
        return state

    def readings(self, s, rng):
        x, y = self.observe(s, rng)
        return tuple(((v - mu) / sd).astype("float32") for v, (mu, sd) in zip((x, y), self.stats))

    def pairs(self, n, rng):
        s = self.states(n, 2, self.lag, rng)
        return (*self.readings(s[:, 0], rng), *self.readings(s[:, 1], rng))

    def windows(self, sizes, seed, lag=None):
        """Return independent train, validation and test windows for probing."""
        rng = np.random.default_rng(seed)
        out = []
        for n in sizes:
            s = self.states(n, 9, lag or self.lag, rng)
            out.append((*self.readings(s, rng), s.astype("float32")))
        return out


def noise_control(sizes):
    """Independent noise leaves the Bayes rule unchanged but can affect PCA and probing."""
    sim = Gaussian(0, "split")
    lift = Mixer(20, 32, 31337)
    rng, noise = np.random.default_rng(4242), np.random.default_rng(99)
    clean, augmented = [], []
    for n in sizes:
        s = sim.states(n, 9, sim.lag, rng)
        z = lift(sim.observe(s, rng, noisy_only=True)).astype("float32")
        clean.append(z)
        augmented.append(np.concatenate([z, 3 * noise.normal(size=(n, 9, 240))], -1).astype("float32"))
    return {"clean": clean, "noise": augmented}


def markov():
    """Enumerate sequences and compare each observation distribution to its reversal."""
    def evaluate(length, p, q):
        laws = {name: defaultdict(float) for name in ("X", "Y", "XY")}
        for path in product(range(3), repeat=length):
            prob = 1 / 3
            for a, b in zip(path, path[1:]):
                prob *= (1 - p - q, p, q)[(b - a) % 3]
            laws["X"][tuple(s == 0 for s in path)] += prob
            laws["Y"][tuple(s == 1 for s in path)] += prob
            laws["XY"][path] += prob
        rows = []
        for view, law in laws.items():
            f = np.array(list(law.values()))
            r = np.array([law[path[::-1]] for path in law])
            assert np.isclose(f.sum(), 1) and (view == "XY" or np.allclose(f, r))
            # Reversal is a permutation, so both terms of the JS divergence agree.
            rows.append(dict(frames=length, view=view, accuracy=0.5 + np.abs(f - r).sum() / 4,
                             information=float(f @ np.log(2 * f / (f + r)))))
        return rows

    assert np.isclose(evaluate(9, 0.45, 0.45)[-1]["accuracy"], 0.5)
    return [row for n in (1, 2, 3, 5, 9) for row in evaluate(n, 0.65, 0.25)]
