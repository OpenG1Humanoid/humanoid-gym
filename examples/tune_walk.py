"""Tune the walking pattern's numbers in simulation with a small evolution strategy.

python examples/tune_walk.py                              # ~30 generations, writes walk_params.json
python examples/tune_walk.py --speed 0.3 --gens 60 --out fast.json
python examples/walk_pattern.py --params walk_params.json # watch the result

Each candidate walks for --seconds (headless) from two slightly different starts. The score
rewards staying up, getting close to the target distance, and not drifting sideways.
The search runs in parallel on all CPU cores. The best parameters so far are saved after every
generation, so you can stop it at any time.
"""
import argparse
import multiprocessing as mp
import os

import numpy as np

from openG1.gait import GaitParams, make_env, rollout

# name: (low, high). Everything else in GaitParams stays at its default.
SEARCH = {
    "step_time": (0.35, 0.80),
    "double_support": (0.05, 0.40),
    "swing_height": (0.02, 0.08),
    "sway": (0.0, 0.07),
    "leg_height": (0.62, 0.74),
    "foot_x": (-0.07, 0.03),
    "foot_y": (0.07, 0.13),
    "k_x": (0.0, 0.5),
    "k_y": (0.0, 0.5),
    "torso_kp": (0.0, 150.0),
    "torso_kd": (0.0, 10.0),
}
NAMES = list(SEARCH)
LO = np.array([SEARCH[n][0] for n in NAMES])
HI = np.array([SEARCH[n][1] for n in NAMES])

_env = None
_cfg = None


def _init(cfg):
    global _env, _cfg
    _env, _cfg = make_env(), cfg


def to_params(z):
    p = GaitParams()
    for n, v in zip(NAMES, LO + np.clip(z, 0, 1) * (HI - LO)):
        setattr(p, n, float(v))
    return p


def score(z):
    p, total = to_params(z), 0.0
    walk_time = _cfg["seconds"] - 1.0 - 2.0 - 1.5          # time at speed, roughly (stand, march, half the ramp)
    target = _cfg["speed"] * max(walk_time, 0.0)
    for seed in range(_cfg["seeds"]):
        try:
            r = rollout(_env, p, _cfg["speed"], _cfg["seconds"], seed=seed, init_noise=0.05 if seed else 0.0)
        except Exception:                                    # unstable physics etc.
            return -100.0
        total += (r["alive_time"] + 8.0 * min(r["distance"], target)
                  - 2.0 * abs(r["lateral"]) - (5.0 if r["fell"] else 0.0))
    return total / _cfg["seeds"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=0.2)
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--gens", type=int, default=30)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--sigma", type=float, default=0.12, help="initial step size, as a fraction of each range")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--init", help="start from this JSON instead of the defaults")
    ap.add_argument("--out", default="walk_params.json")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    start = GaitParams.load(args.init) if args.init else GaitParams()
    mean = np.clip((np.array([getattr(start, n) for n in NAMES]) - LO) / (HI - LO), 0, 1)
    sigma, mu = args.sigma, max(2, args.pop // 4)
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); w /= w.sum()
    rng = np.random.default_rng(0)
    cfg = {"speed": args.speed, "seconds": args.seconds, "seeds": args.seeds}

    with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(cfg,)) as pool:
        best_z, best_s = mean.copy(), pool.apply(score, (mean,))
        print(f"start score {best_s:.2f}")
        for g in range(args.gens):
            eps = rng.standard_normal((args.pop, len(NAMES)))
            Z = np.clip(mean + sigma * eps, 0, 1)
            S = np.array(pool.map(score, list(Z)))
            order = np.argsort(-S)
            mean = np.clip(w @ Z[order[:mu]], 0, 1)
            # simple step-size rule: shrink when the best of the generation doesn't beat the parent
            sigma *= 1.05 if S[order[0]] > best_s else 0.92
            if S[order[0]] > best_s:
                best_s, best_z = float(S[order[0]]), Z[order[0]].copy()
                to_params(best_z).save(args.out)
            print(f"gen {g + 1:3d}  best {S[order[0]]:7.2f}  mean {S.mean():7.2f}  overall {best_s:7.2f}  sigma {sigma:.3f}")
    p = to_params(best_z)
    p.save(args.out)
    print(f"\nsaved {args.out}:")
    for n in NAMES:
        print(f"  {n:15s} {getattr(p, n):.4f}")


if __name__ == "__main__":
    main()
