# makemore re-implementation – character-level language models from scratch

Group project for **Neural Networks and Deep Learning** at Lambton College.
We re-implement the first three videos of Andrej Karpathy's *makemore* series in PyTorch, track every experiment
with **MLflow**, save the trained **weights and biases**, and generate new name-like words.

| Name | Student ID | Main part |
|---|---|---|
| Krushal Sardhara | C0966419 | Repository setup, shared code, Part 1 (bigram) |
| Arti Makwana | C0959575 | Part 2 (MLP, learning-rate search, sweep) |
| Diksha Sharma | C0965344 | Part 3 (initialisation, BatchNorm, diagnostics) |
| Narinder Kaur | C0965335 | Bonus (longer context), final training runs, MLflow results |

**Best model:** BatchNorm MLP with 8 characters of context – dev loss **2.091**, test loss **2.089**
(the bigram baseline is 2.453).

## Report and presentation

| File | What it is |
|---|---|
| [`docs/makemore_Project_Report.pdf`](docs/makemore_Project_Report.pdf) | 3-page project report: implementation, results, insights, challenges, group contributions |
| [`docs/makemore_Final_Presentation.pptx`](docs/makemore_Final_Presentation.pptx) | 10-minute final presentation with the live demo |

## What is in the repository

| Notebook | Video | What it builds |
|---|---|---|
| `notebooks/01_bigram.ipynb` | [The spelled-out intro to language modeling: building makemore](https://www.youtube.com/watch?v=PaCmpygFfXo) | Bigram model by counting, then as a one-layer neural network trained with gradient descent |
| `notebooks/02_mlp.ipynb` | [Building makemore Part 2: MLP](https://www.youtube.com/watch?v=TCH_1BHY58I) | MLP with character embeddings (Bengio et al. 2003), minibatches, learning-rate search, train/dev/test split, hyperparameter sweep |
| `notebooks/03_activations_batchnorm.ipynb` | [Building makemore Part 3: Activations & Gradients, BatchNorm](https://www.youtube.com/watch?v=P6sfmUTpUmc) | Fixing the initial loss and tanh saturation, Kaiming init, Batch Normalization, PyTorch-style layers, diagnostic plots |
| `notebooks/04_bonus_longer_context.ipynb` | Bonus extension | The Part 3 model with context lengths 3, 5 and 8, compared in MLflow |

```
makemore-reimplementation/
├── notebooks/              # one notebook per video + the bonus experiment (run in order 01 -> 04)
├── src/makemore_utils.py   # shared helpers: data, split, MLflow setup, saving weights, results, sampling
├── generate.py             # demo script: generate names from any saved model
├── mlflow_ui.py            # opens the MLflow dashboard on any computer
├── docs/                   # project report (PDF) and final presentation (PPTX)
├── data/                   # names.txt (downloaded automatically on the first run)
├── weights/                # trained weights and biases (.pt) + model card (.json) for every model
├── results/                # loss curves and plots (.png), metrics.json, summary.md
├── mlflow.db               # MLflow tracking database (params and metrics of every run)
├── mlruns/                 # MLflow artifacts (plots, weights, samples per run)
└── requirements.txt
```

## Setup

Python 3.9+.

```bash
git clone https://github.com/Krushal16/makemore-reimplementation.git
cd makemore-reimplementation
python -m venv venv
# Windows: venv\Scripts\activate      Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
jupyter notebook
```

Open the notebooks in order (**01 → 02 → 03 → 04**) and run each one with *Kernel → Restart & Run All*.
Notebook 03 compares its results with notebook 02, so run 02 first.

- Default training is **50,000 steps** per model so everything runs on a laptop CPU in a reasonable time.
  Set `FULL_TRAINING = True` in a notebook to use the **200,000 steps** from the videos.
- **Google Colab:** upload the repository (or `git clone` it in a cell), then run the notebooks from the
  `notebooks/` folder. Install MLflow first with `!pip install mlflow`. Download `mlflow.db`, `mlruns/`, `weights/`
  and `results/` afterwards and commit them.

## Experiment tracking with MLflow

Every training run logs its hyperparameters, a loss curve (average loss of every 1,000 steps), the final
train/dev/test loss, plots, generated samples and the saved weights.

| MLflow run | Notebook |
|---|---|
| `part1-bigram-counting`, `part1-bigram-neural-net` | 01 |
| `part2-mlp-lr-search`, `part2-mlp`, `part2-sweep-emb*-hid*` | 02 |
| `part3-mlp-batchnorm`, `part3-mlp-kaiming-no-batchnorm`, `part3-deep-net-diagnostics-*` | 03 |
| `bonus-context-3`, `bonus-context-5`, `bonus-context-8` | 04 |

The repository contains the 14 runs of our final training (`mlflow.db` + `mlruns/`). Open the dashboard from
the repository root:

```bash
python mlflow_ui.py
```

`mlflow_ui.py` first points the saved artifact paths at your copy of the repository (the database was created on
another laptop), then starts the MLflow UI.

Then go to http://127.0.0.1:5000, open the experiment **makemore-reimplementation**, select runs and click
**Compare** to see their parameters and loss curves side by side.

## Weights and biases

Each trained model is saved in `weights/` as two files:

| File | Content |
|---|---|
| `<model>.pt` | dictionary `{parameter name: tensor}` saved with `torch.save` – e.g. `C`, `W1`, `b1`, `W2`, `b2`, and for BatchNorm also `bngain`, `bnbias`, `bnmean_running`, `bnstd_running` |
| `<model>.json` | "model card": model type, context length, hyperparameters, vocabulary, tensor shapes and final losses |

Why this format: `.pt` stores the exact float32 values in a small binary file and loads safely with
`torch.load(path, weights_only=True)`; the `.json` file can be read by anyone without running code, and it
contains everything needed to rebuild the model. The same files are also attached to the MLflow run that produced them.

```python
import torch, json
tensors = torch.load("weights/mlp_batchnorm.pt", weights_only=True)
config = json.load(open("weights/mlp_batchnorm.json"))
print({k: v.shape for k, v in tensors.items()}, config["dev_loss"])
```

## Demo: generate names

After running the notebooks:

```bash
python generate.py --list                          # saved models
python generate.py                                 # 20 names from the BatchNorm MLP
python generate.py --model bigram_nn --n 10        # compare with the bigram model
python generate.py --model mlp_batchnorm_ctx8      # bonus model with 8 characters of context
python generate.py --start kr --n 10               # names that start with "kr"
python generate.py --seed 42                       # the same names every time
```

## Results

Our final run (50,000 training steps per model; Karpathy's videos use 200,000). Lower is better; random guessing
over 27 characters gives 3.296. Full table and samples: `results/summary.md`.

| Model | Parameters | Train loss | Dev loss | Test loss | Video (dev) |
|---|---|---|---|---|---|
| Bigram (counting) | 729 | 2.4548 | 2.4533 | 2.4584 | ≈ 2.45 |
| Bigram (neural net) | 729 | 2.4653 | 2.4634 | 2.4694 | ≈ 2.45 |
| MLP (Part 2) | 11,897 | 2.2295 | 2.2527 | 2.2526 | ≈ 2.17 |
| MLP + Kaiming init, no BatchNorm | 11,897 | 2.0961 | 2.1351 | – | ≈ 2.10 |
| MLP + Kaiming init + BatchNorm (Part 3) | 12,097 | 2.1302 | 2.1505 | 2.1492 | ≈ 2.11 |
| Bonus: BatchNorm MLP, context 5 | 16,097 | 2.0661 | 2.0994 | – | – |
| **Bonus: BatchNorm MLP, context 8** | 22,097 | 2.0438 | **2.0911** | **2.0890** | – |

**What we found**

- **Context and embeddings matter most:** bigram → MLP lowers the dev loss from 2.453 to 2.253.
- **Initialisation alone gives a big gain:** fixing the initial loss and tanh saturation lowers it to 2.135, with the
  same number of parameters.
- **BatchNorm did not help this shallow network** (2.151 vs 2.135). Its benefit shows in deep networks: in our 6-layer
  diagnostics, every tanh layer keeps std ≈ 0.64 with only 2–3 % saturation.
- **Longer context helps:** 3 → 5 → 8 characters gives 2.151 → 2.099 → 2.091. Most of the gain comes from 3 → 5, and
  the train–dev gap grows from 0.020 to 0.047, so more context starts to overfit a little.
- Train, dev and test losses are always close, so none of the models memorise the training names.

Sample names from the best model: *carmah, amille, deniya, nellara, kaleigh, hamondi, dessan, aliven*.

## How we work on GitHub

1. `git pull` before starting work.
2. Create a branch for your part: `git checkout -b part2-mlp`.
3. Commit small steps with clear messages, push, and open a pull request.
4. Another member reviews and merges it into `main`.
5. Clear notebook outputs before committing code changes (outputs are committed once, in the final run), to avoid merge conflicts.

## References

- Andrej Karpathy – *Neural Networks: Zero to Hero*: https://github.com/karpathy/nn-zero-to-hero
- makemore and the `names.txt` dataset: https://github.com/karpathy/makemore
- Bengio et al. (2003), *A Neural Probabilistic Language Model*
- Ioffe & Szegedy (2015), *Batch Normalization*
- He et al. (2015), *Delving Deep into Rectifiers* (Kaiming initialisation)
