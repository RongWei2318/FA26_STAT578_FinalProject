# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "numpy==2.2.6", "scipy==1.16.1", "torch==2.8.0",
#   "scikit-learn==1.7.1", "matplotlib==3.10.5",
# ]
# ///
"""Run the STAT 578 experiments with uv run --python 3.11 run.py."""
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from models import COSINE, OBJECTIVES, fit
from motionsense import evaluate, load_trials
from plots import figures
from probes import direction, factors
from simulation import Gaussian, markov, noise_control

HERE = Path(__file__).resolve().parent
WIDTH_CONTROL = {"clip", "uni_pred", "joint_pred_sym", "joint_pred", "xlag_clip"}
BUDGET_CONTROL = {"joint_pred", "joint_cpc", "clip", "uni_pred"}


@dataclass(frozen=True)
class Settings:
    quick: bool = False
    steps: int = 3000
    probe_steps: int = 1200
    sizes: tuple = (2048, 1024, 4096)  # probe training, validation and test


def save(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def projections(model, windows):
    return [model.features(x, y)["projector"] for x, y, _ in windows]


def gaussian_experiments(cfg, out):
    objectives, controls = [], []
    for seed in range(1 if cfg.quick else 8):
        paired = seed < 3

        def probe(codes):
            return direction(codes, seed, cfg.probe_steps)

        def control(experiment, name, condition, codes):
            controls.append(dict(experiment=experiment, objective=name, condition=condition,
                                 seed=seed, **probe(codes)))

        if paired:
            print(f"Placement controls, seed {seed}", flush=True)
            for placement, views in (("split", ["X", "XX", "XY"]), ("both_X", ["X", "XX"])):
                sim = Gaussian(seed, placement)
                offset = 3 if placement == "split" else 1
                windows = sim.windows(cfg.sizes, 777000 + 1000 * seed + offset)
                for view in views:
                    model = fit("joint_pred", sim.pairs, seed, cfg.steps, views=view)
                    control("placement", "joint_pred", f"{placement}_{view}", projections(model, windows))

        sim = Gaussian(seed)
        windows = sim.windows(cfg.sizes, 777000 + 1000 * seed + 250)
        factor_windows = sim.windows(cfg.sizes, 777000 + 1000 * seed + 125, lag=0.125)
        states = [s for _, _, s in factor_windows]
        for name in OBJECTIVES:
            if not paired and name not in {"joint_pred", "joint_cpc"}:
                continue
            print(f"Gaussian model, {name}, seed {seed}", flush=True)
            model = fit(name, sim.pairs, seed, cfg.steps)
            frozen = [model.features(x, y) for x, y, _ in windows]

            def codes(key):
                return [f[key] for f in frozen]

            result = probe(codes("projector"))
            row = dict(objective=name, seed=seed, **result,
                       backbone=probe(codes("backbone"))["accuracy"],
                       **factors(projections(model, factor_windows), states, seed, cfg.probe_steps))

            if paired:
                # Same weights and windows. Refit the probes after changing normalization.
                default, alternate = ("normalized", "raw") if name in COSINE else ("raw", "normalized")
                row[default] = result["accuracy"]
                row[alternate] = probe(codes(alternate))["accuracy"]
                if name in BUDGET_CONTROL:
                    for level in ("backbone", "projector"):
                        train, val, test = codes(level)
                        control("probe_budget", name, level + "_64", [train[:64], val[:64], test])
                if name in WIDTH_CONTROL:
                    wide = fit(name, sim.pairs, seed, cfg.steps, width=16)
                    control("width", name, "16_per_sensor", projections(wide, windows))
                if name == "xlag_clip_hidden_order":
                    radii = [np.linalg.norm(z.reshape(*z.shape[:-1], 2, -1), axis=-1)
                             for z in codes("raw")]
                    control("norms", name, "norms_only", radii)
                    control("norms", name, "normalized_plus_norms",
                            [np.concatenate([z, r], -1) for z, r in zip(codes("normalized"), radii)])
            objectives.append(row)
        save(out / "objectives.csv", objectives)
        save(out / "controls.csv", controls)

    for condition, values in noise_control(cfg.sizes).items():
        controls.append(dict(experiment="noise", objective="fixed_map", condition=condition, seed=0,
                             **direction(values, 0, cfg.probe_steps)))
    save(out / "controls.csv", controls)
    return objectives


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--quick", action="store_true", help="Test all experiment types with short fits.")
    modes.add_argument("--figures-only", action="store_true", help="Redraw the report using saved points.")
    args = parser.parse_args()
    cfg = Settings(True, 10, 12, (128, 96, 192)) if args.quick else Settings()
    mode = "paper" if args.figures_only else "quick" if args.quick else "full"
    out = HERE / "results" / mode
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    print(f"Writing {mode} results to {out}", flush=True)
    benchmark = markov()
    save(out / "markov.csv", benchmark)
    if args.figures_only:
        with (HERE / "figure_data.csv").open() as file:
            rows = list(csv.DictReader(file))
    else:
        trials = load_trials()
        rows = gaussian_experiments(cfg, out)
    figures(rows, benchmark, out)
    if not args.figures_only:
        save(out / "motionsense.csv", list(evaluate(trials, cfg)))
    print(f"Finished. Results are in {out}")


if __name__ == "__main__":
    main()
