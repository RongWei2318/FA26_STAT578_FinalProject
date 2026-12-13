"""Participant-held-out direction probes and activity recognition on MotionSense."""
from hashlib import sha256
import os
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from models import fit
from probes import direction

URL = "https://raw.githubusercontent.com/mmalekzadeh/motion-sense/master/data/A_DeviceMotion_data.zip"
SHA256 = "bc632abddbb1e92db31daa7b740710bc8f756f90febe385e6f1dc32ff8d92285"
X, Y = [0, 1, 2, 6, 7, 8], [3, 4, 5]  # gravity and acceleration, angular velocity
MOVING = {"dws", "ups", "wlk", "jog"}


def load_trials():
    """Read the nine selected channels from the official archive, in trial order."""
    cache = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "stat578"
    path = Path(os.getenv("MOTIONSENSE_ZIP", cache / "A_DeviceMotion_data.zip")).expanduser()
    if not path.exists() and "MOTIONSENSE_ZIP" not in os.environ:
        print("Downloading MotionSense to", path)
        with urlopen(URL, timeout=120) as response:
            data = response.read()
        if sha256(data).hexdigest() != SHA256:
            raise ValueError("Unexpected MotionSense download. Check the official ZIP.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Unexpected MotionSense archive at {path}")
    trials = []
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            file = Path(name)
            if not name.startswith("A_DeviceMotion_data/") or not file.match("sub_*.csv"):
                continue
            subject = int(file.stem.split("_")[1])
            activity = file.parent.name.split("_")[0]
            with archive.open(name) as f:
                x = np.loadtxt(f, delimiter=",", skiprows=1, usecols=range(4, 13))
            # Keep channels contiguous for the same float32 reductions as the report.
            trials.append((subject, activity, x.astype("float32", order="F")))
    return trials


def split(trials, fold):
    """Split participants 12/4/8. Fit all scaling parameters on the training set."""
    test = np.random.default_rng(0).permutation(np.arange(1, 25))[fold::3]
    rest = np.setdiff1d(np.arange(1, 25), test)
    val = np.random.default_rng(100 + fold).choice(rest, 4, replace=False)
    train = np.setdiff1d(rest, val)
    frames = np.concatenate([x for subject, _, x in trials if subject in train])
    mu, sd = frames.mean(0), frames.std(0) + 1e-6
    mu[Y] = 0  # retain the physical zero of angular velocity
    return [[(a, (x - mu) / sd) for subject, a, x in trials if subject in ids]
            for ids in (train, val, test)]


def sampler(trials):
    """Draw pairs 13 samples apart, never crossing a trial boundary."""
    frames = np.concatenate([x for _, x in trials])
    lengths = [len(x) for _, x in trials]
    starts = np.cumsum([0] + lengths[:-1])
    valid = np.concatenate([s + np.arange(n - 13) for s, n in zip(starts, lengths)])

    def draw(n, rng):
        i = rng.choice(valid, size=n)
        a, b = frames[i], frames[i + 13]
        return a[:, X], a[:, Y], b[:, X], b[:, Y]
    return draw


def windows(trials, rng, cap):
    # Nine frames spaced 0.1 s apart at 50 Hz, with starts every 0.5 s.
    w = np.array([x[i:i+41:5] for a, x in trials if a in MOVING
                  for i in range(0, len(x) - 40, 25)])
    return w[rng.choice(len(w), cap, replace=False)] if len(w) > cap else w


def activity_data(trials, quick):
    # Cover all six activities even in a short test.
    pairs = [(x[i:i+128], a) for a, x in trials
             for i in range(0, len(x) - 128, 640 if quick else 64)]
    x, y = zip(*pairs)
    return np.array(x), np.array(y)


def activity_scores(encode, train, test):
    def pool(windows):
        parts = []
        for start in range(0, len(windows), 128):
            z = encode(windows[start:start+128])
            parts.append(np.concatenate([z.mean(1), z.std(1)], axis=1))
        return np.concatenate(parts)

    train_x, train_y = train
    test_x, test_y = test
    features = pool(train_x)
    scaler = StandardScaler().fit(features)
    clf = LogisticRegression(C=1, max_iter=3000).fit(scaler.transform(features), train_y)
    pred = clf.predict(scaler.transform(pool(test_x)))
    return dict(activity_accuracy=np.mean(pred == test_y), macro_f1=f1_score(test_y, pred, average="macro"))


def evaluate(trials, settings):
    for fold in range(1 if settings.quick else 3):
        train, val, test = split(trials, fold)
        rng = np.random.default_rng(4247)
        caps = settings.sizes if settings.quick else (8000, 3000, 8000)
        w = [windows(group, rng, cap) for group, cap in zip((train, val, test), caps)]
        for view, cols in (("X", X), ("Y", Y)):
            result = direction([v[..., cols] for v in w], fold, settings.probe_steps)
            yield dict(fold=fold, objective=view, seed=fold, **result)

        tr, va = sampler(train), sampler(val)
        activities = [activity_data(group, settings.quick) for group in (train, test)]
        for objective in ("raw", "random", "rec", "joint_pred", "clip"):
            repeats = 1 if settings.quick or objective in {"raw", "random"} else 2
            for seed in range(repeats):
                print(f"MotionSense split {fold+1}, {objective}, seed {seed}", flush=True)
                init = 17 * fold + 1 + 1000 * seed
                model = None if objective == "raw" else fit(
                    objective, tr, init, settings.steps, dims=(6, 3), validation=va)

                def encode(x):
                    if model is None:
                        return x
                    return model.features(x[..., X], x[..., Y])["projector"]

                result = direction([encode(v) for v in w], init, settings.probe_steps)
                yield dict(fold=fold, objective=objective, seed=seed, **result,
                           **activity_scores(encode, *activities))
