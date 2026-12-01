"""Usage: python -m scripts.run_experiments configs/experiments/e01_models.yaml"""
import itertools
import sys
from pathlib import Path

import yaml

from src.training.train import RESULTS, train_gnn
from src.utils.logger import get_logger


def main(path):
    spec = yaml.safe_load(open(path))
    exp = Path(path).stem
    base = yaml.safe_load(open(spec["base"]))
    grid = spec.get("grid", {})
    keys = list(grid)
    combos = list(itertools.product(*[grid[k] for k in keys])) if keys else [()]
    seeds = spec.get("seeds", [42, 1, 2])
    log = get_logger("train")

    total, done = len(combos) * len(seeds), 0
    for combo in combos:
        over = dict(zip(keys, combo))
        tag = "_".join(f"{k}{v}" for k, v in over.items())
        group = f"{exp}__{tag}" if tag else exp
        for seed in seeds:
            done += 1
            name = f"{group}__s{seed}"
            if (RESULTS / f"{name}.json").exists():
                log.info("[%d/%d] skip %s (already done)", done, total, name)
                continue
            log.info("[%d/%d] start %s", done, total, name)
            train_gnn({**base, **over, "seed": seed, "name": name, "group": group})


if __name__ == "__main__":
    main(sys.argv[1])