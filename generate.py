"""
Demo script: generate new names from a trained model.

Examples (run from the repository root, after running the notebooks):
    python generate.py --list                         # show the saved models
    python generate.py                                # 20 names from the BatchNorm MLP
    python generate.py --model mlp --n 10             # 10 names from the Part 2 MLP
    python generate.py --model bigram_nn --seed 42    # same names every time
    python generate.py --start kr                     # names that start with "kr"
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from makemore_utils import WEIGHTS_DIR, load_weights, sample_names  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Generate names with a trained makemore model.")
    parser.add_argument("--model", default="mlp_batchnorm", help="name of a model in weights/ (see --list)")
    parser.add_argument("--n", type=int, default=20, help="how many names to generate")
    parser.add_argument("--seed", type=int, default=None, help="random seed (leave out for new names every run)")
    parser.add_argument("--start", default="", help="letters every name should start with, e.g. 'kr'")
    parser.add_argument("--list", action="store_true", help="list the saved models and exit")
    args = parser.parse_args()

    if args.list:
        files = sorted(WEIGHTS_DIR.glob("*.json"))
        if not files:
            print("No saved models yet - run the notebooks first.")
        for f in files:
            print(f.stem)
        return

    if not (WEIGHTS_DIR / f"{args.model}.pt").exists():
        sys.exit(f"Model '{args.model}' not found in weights/. Run the notebooks first, or try --list.")

    tensors, config = load_weights(args.model)
    itos = {int(k): v for k, v in config["itos"].items()}   # JSON keys are strings
    start = args.start.lower()
    unknown = [ch for ch in start if ch not in itos.values() or ch == "."]
    if unknown:
        sys.exit(f"--start can only contain the letters a-z (got {unknown}).")

    seed = args.seed if args.seed is not None else random.randrange(2**31)
    names = sample_names(config["model_type"], tensors, config["block_size"], itos,
                         n=args.n, seed=seed, start=start)

    dev = config.get("dev_loss")
    dev_text = f"{dev:.4f}" if isinstance(dev, (int, float)) else "-"
    print(f"Model: {args.model} | type: {config['model_type']} | context: {config['block_size']} chars | "
          f"dev loss: {dev_text} | seed: {seed}\n")
    for name in names:
        print("  " + name)


if __name__ == "__main__":
    main()
