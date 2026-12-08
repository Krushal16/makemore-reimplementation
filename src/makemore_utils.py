"""
Shared helpers for our makemore re-implementation.

The model code itself lives in the notebooks (so it follows Karpathy's videos step by step).
This file only holds the "plumbing" that every notebook needs:

    - loading the names dataset and building the vocabulary
    - the same train / dev / test split for every notebook
    - building (context -> next character) datasets
    - MLflow setup (experiment tracking)
    - saving and loading trained weights and biases
    - saving figures and collecting results for the report
    - sampling names from a saved model (used by generate.py for the demo)
"""

import json
import random
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Folders (always relative to the repository root, wherever the notebook runs)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
WEIGHTS_DIR = ROOT / "weights"
RESULTS_DIR = ROOT / "results"
MLFLOW_DB = ROOT / "mlflow.db"
MLRUNS_DIR = ROOT / "mlruns"

DATA_URL = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"
SEED = 2147483647          # the seed Karpathy uses for torch.Generator
EXPERIMENT_NAME = "makemore-reimplementation"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_words():
    """Return the list of names. Downloads data/names.txt the first time."""
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / "names.txt"
    if not path.exists():
        print("Downloading names.txt ...")
        urllib.request.urlretrieve(DATA_URL, path)
    return path.read_text(encoding="utf-8").splitlines()


def build_vocab(words):
    """27 characters: '.' (start/end token) = 0, then a..z = 1..26."""
    chars = sorted(list(set("".join(words))))
    stoi = {s: i + 1 for i, s in enumerate(chars)}
    stoi["."] = 0
    itos = {i: s for s, i in stoi.items()}
    return stoi, itos


def split_words(words, seed=42):
    """Shuffle with random.seed(42) and split 80/10/10, exactly like the videos."""
    words = list(words)
    random.seed(seed)
    random.shuffle(words)
    n1 = int(0.8 * len(words))
    n2 = int(0.9 * len(words))
    return words[:n1], words[n1:n2], words[n2:]


def build_dataset(words, block_size, stoi):
    """Every name gives len(name)+1 examples: (last block_size characters) -> next character."""
    X, Y = [], []
    for w in words:
        context = [0] * block_size
        for ch in w + ".":
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            context = context[1:] + [ix]   # crop and append
    return torch.tensor(X), torch.tensor(Y)


# ---------------------------------------------------------------------------
# MLflow
# ---------------------------------------------------------------------------
def setup_mlflow(experiment_name=EXPERIMENT_NAME):
    """
    Use one local MLflow store for the whole repo:
      - run data (params, metrics) in mlflow.db  (SQLite)
      - artifacts (plots, weights) in mlruns/
    Open the dashboard from the repo root with:
      mlflow ui --backend-store-uri sqlite:///mlflow.db
    """
    import mlflow

    _relocate_mlflow_store()
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")
    if mlflow.get_experiment_by_name(experiment_name) is None:
        MLRUNS_DIR.mkdir(exist_ok=True)
        mlflow.create_experiment(experiment_name, artifact_location=MLRUNS_DIR.as_uri())
    mlflow.set_experiment(experiment_name)
    return mlflow


def _relocate_mlflow_store():
    """
    mlflow.db stores the full path of the mlruns/ folder of the computer that created it
    (e.g. C:/Users/narin/.../mlruns). After cloning the repo on another computer that path
    does not exist, and logging an artifact fails with "Access is denied". This rewrites the
    stored paths so they point at THIS computer's mlruns/ folder. It changes nothing when the
    paths are already correct.
    """
    import sqlite3

    if not MLFLOW_DB.exists():
        return
    new_root = MLRUNS_DIR.as_uri()
    con = sqlite3.connect(MLFLOW_DB)
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"experiments", "runs"} <= tables:
            return
        for exp_id, loc in con.execute("SELECT experiment_id, artifact_location FROM experiments").fetchall():
            if not loc or not loc.startswith("file:") or loc.startswith(new_root):
                continue
            i = loc.find("/mlruns")
            if i == -1:
                continue
            old_root = loc[: i + len("/mlruns")]
            con.execute("UPDATE experiments SET artifact_location = replace(artifact_location, ?, ?) "
                        "WHERE experiment_id = ?", (old_root, new_root, exp_id))
            con.execute("UPDATE runs SET artifact_uri = replace(artifact_uri, ?, ?) "
                        "WHERE experiment_id = ?", (old_root, new_root, exp_id))
        con.commit()
    finally:
        con.close()


# ---------------------------------------------------------------------------
# Weights and biases
# ---------------------------------------------------------------------------
def save_weights(name, tensors, config):
    """
    Save trained weights and biases in two files:
      weights/<name>.pt    - a dict {parameter name: tensor}, saved with torch.save
      weights/<name>.json  - model type, hyperparameters, vocabulary and final metrics

    Why this format: .pt keeps the exact float32 values and loads safely with
    torch.load(..., weights_only=True); the .json file is human-readable, so anyone
    can see what the weights belong to without running code.
    """
    WEIGHTS_DIR.mkdir(exist_ok=True)
    pt_path = WEIGHTS_DIR / f"{name}.pt"
    json_path = WEIGHTS_DIR / f"{name}.json"
    torch.save({k: v.detach().cpu().clone() for k, v in tensors.items()}, pt_path)
    shapes = {k: list(v.shape) for k, v in tensors.items()}
    n_params = int(sum(v.nelement() for v in tensors.values()))
    json_path.write_text(json.dumps({**config, "tensor_shapes": shapes, "num_values": n_params}, indent=2), encoding="utf-8")
    print(f"saved {pt_path.name} and {json_path.name} ({n_params:,} numbers)")
    return pt_path, json_path


def load_weights(name):
    tensors = torch.load(WEIGHTS_DIR / f"{name}.pt", weights_only=True)
    config = json.loads((WEIGHTS_DIR / f"{name}.json").read_text(encoding="utf-8"))
    return tensors, config


# ---------------------------------------------------------------------------
# Results for the report
# ---------------------------------------------------------------------------
def save_figure(fig, filename):
    """Save a matplotlib figure to results/ and return the path (so it can go to MLflow too)."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / filename
    fig.savefig(path, dpi=130, bbox_inches="tight")
    return path


def record_result(model_name, metrics):
    """
    Add one model's final numbers to results/metrics.json and rewrite results/summary.md.
    metrics example: {"params": 11897, "train_loss": 2.12, "dev_loss": 2.17, "samples": [...]}
    """
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / "metrics.json"
    all_results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    all_results[model_name] = metrics
    path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    _write_summary(all_results)


def _fmt(x):
    return f"{x:.4f}" if isinstance(x, (int, float)) and not isinstance(x, bool) else "-"


def _write_summary(all_results):
    lines = [
        "# Results summary",
        "",
        "Written automatically by the notebooks. Lower loss is better.",
        "",
        "| Model | Parameters | Train loss | Dev loss | Test loss |",
        "|---|---|---|---|---|",
    ]
    for name, m in all_results.items():
        params = f"{m['params']:,}" if isinstance(m.get("params"), int) else "-"
        lines.append(f"| {name} | {params} | {_fmt(m.get('train_loss'))} | {_fmt(m.get('dev_loss'))} | {_fmt(m.get('test_loss'))} |")
    lines.append("")
    for name, m in all_results.items():
        if m.get("samples"):
            lines.append(f"## Samples – {name}")
            lines.append("")
            lines.append(", ".join(m["samples"]))
            lines.append("")
    (RESULTS_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Sampling from a saved model (used by generate.py)
# ---------------------------------------------------------------------------
@torch.no_grad()
def next_char_logits(model_type, t, context):
    """Forward pass for one context (a list of block_size integers) -> logits of shape (1, 27)."""
    x = torch.tensor([context])
    if model_type == "bigram_counts":
        return t["P"][x[:, -1]].log()
    if model_type == "bigram_nn":
        xenc = F.one_hot(x[:, -1], num_classes=t["W"].shape[0]).float()
        return xenc @ t["W"]
    if model_type == "mlp":
        emb = t["C"][x]
        h = torch.tanh(emb.view(1, -1) @ t["W1"] + t["b1"])
        return h @ t["W2"] + t["b2"]
    if model_type == "mlp_batchnorm":
        emb = t["C"][x]
        hpreact = emb.view(1, -1) @ t["W1"]
        hpreact = t["bngain"] * (hpreact - t["bnmean_running"]) / t["bnstd_running"] + t["bnbias"]
        h = torch.tanh(hpreact)
        return h @ t["W2"] + t["b2"]
    raise ValueError(f"unknown model type: {model_type}")


@torch.no_grad()
def sample_names(model_type, tensors, block_size, itos, n=20, seed=SEED + 10, start=""):
    """Generate n names. `start` lets the demo ask for names that begin with given letters."""
    g = torch.Generator().manual_seed(seed)
    stoi = {s: i for i, s in itos.items()}
    names = []
    for _ in range(n):
        out = list(start)
        context = [0] * block_size
        for ch in start:                      # feed the starting letters into the context
            context = context[1:] + [stoi[ch]]
        while True:
            logits = next_char_logits(model_type, tensors, context)
            probs = F.softmax(logits, dim=1)
            ix = torch.multinomial(probs, num_samples=1, generator=g).item()
            context = context[1:] + [ix]
            if ix == 0:
                break
            out.append(itos[ix])
        names.append("".join(out))
    return names
