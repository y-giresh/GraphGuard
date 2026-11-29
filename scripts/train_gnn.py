"""Usage: python -m scripts.train_gnn --config configs/graphsage.yaml [--features local93] [--seed 1]"""
import argparse
import yaml

from src.training.train import train_gnn


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--features", choices=["all165", "local93"])
    p.add_argument("--seed", type=int)
    p.add_argument("--name")
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.features:
        cfg["features"] = args.features
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.name:
        cfg["name"] = args.name

    r = train_gnn(cfg)
    print(f"\n{r['name']}")
    print("  test @0.5      :", r["test_at_0.5"])
    print("  test @val thr  :", r["test_at_val_thr"], f"(thr={r['threshold']})")


if __name__ == "__main__":
    main()