# ds4420-final-project

Movie recommendation on MovieLens 20M with three approaches:

- **Bayesian model** (`bayesian_model.py`): a Normal-Normal posterior over each user's per-genre rating.
- **MLP** (`MLP/mlp_model.py`): user/movie embeddings + genre multi-hot + averaged tag embeddings (PyTorch).
- **Poster CNN** (`poster_cnn.py` + `poster_model.py`): a CNN trained to predict genres from movie posters (TensorFlow/Keras). Its embeddings drive a poster-similarity recommender layered on a user/movie bias baseline.

All three models build their data through `loading_data.load_data`. They use the same defaults (20,000 sampled users, movies with at least 5 ratings, seed 0), so they all see the same subset of ratings.

Link to phase 1 doc: https://docs.google.com/document/d/1CHi89geMke7UOhKwCUJwnk_0siX0-2f3VnAKWm5TdDI/edit?usp=sharing

## Setup

### 1. Clone with Git LFS

The MovieLens CSVs in `data/` (about 900 MB in total) are stored with [Git LFS](https://git-lfs.com/). Install git LFS before cloning to make sure you get the full dataset:

```bash
brew install git-lfs        # or see git-lfs.com for other platforms
git lfs install
git clone https://github.com/izzietaylor123/ds4420-final-project.git
cd ds4420-final-project
git lfs pull                # only needed if you cloned before installing LFS
```

You should now have `rating.csv`, `movie.csv`, `tag.csv`, `link.csv`, `genome_scores.csv` and `genome_tags.csv` in `data/`.

### 2. Create a Python environment

Use **Python 3.11 or 3.12**. TensorFlow does not publish wheels for the newest Python releases.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. (Poster CNN only) Get a TMDb API key

You only need a key to download the posters. Create a free account at [themoviedb.org](https://www.themoviedb.org/settings/api), then put either the v3 API key or the v4 read access token in a `.env` file in the project root:

```
TMDB_API_KEY=your_key_here
```

`.env` is gitignored.

## Reproducing the results

Run every command from the project root with the virtual environment active.

### Bayesian model

```bash
python bayesian_model.py
```

This chooses the prior variance on a validation set, then prints validation and test error. It also prints the top 10 recommendations for user 2 and writes `bayesian_prior_variance.png` and `bayesian_prior_posterior.png` to the project root. The plots also open in a window; close each one to let the script continue.

### MLP

```bash
python MLP/mlp_model.py train --user-id 42 --top-k 10   # train, then recommend for user 42
python MLP/mlp_plots.py                                  # RMSE/MAE training curves
```

- `train` saves the checkpoint `MLP/mlp_model.pt` (gitignored) and the per-epoch metrics `MLP/mlp_history.json`.
- `mlp_plots.py` reads that history and writes `MLP/mlp_training_curves.png` and `MLP/mlp_training_curves_mae.png`.
- After training, you can get recommendations without retraining: `python MLP/mlp_model.py recommend --user-id 42`.
- To list every hyperparameter flag (`--epochs`, `--hidden`, `--target like`, `--rerank-alpha`, …), run `python MLP/mlp_model.py -h`.

### Poster CNN

Run these steps in order.

```bash
# 1. Download posters for the movies in the 20k-user sample -> data/posters/*.jpg
python download_posters.py

# 2. Train the genre CNN; save its embeddings to data/poster_features_cnn.npz
#    and the model to models/poster_cnn.keras
python poster_cnn.py

# 3. Evaluate the poster-similarity recommender against the baselines and a
#    shuffled-poster control -> results/eval_posters_cnn.json
python poster_model.py evaluate

# 4. Build the report table and figure -> results/table1_rmse.png, results/fig_history.png
python make_figures.py

# 5. Cold-start test: hold out 10% of movies entirely (none of their ratings are used
#    in training), as if they were new releases. Retrain the CNN without those movies
#    -> data/poster_features_cnn_coldstart.npz, models/poster_cnn_coldstart.keras
python poster_cnn.py --cold-start

# 6. Predict ratings for the held-out movies from each user's average rating plus
#    poster similarity, with a shuffled-poster control -> results/eval_posters_cnn_coldstart.json
python poster_model.py evaluate --cold-start

# Optional: recommendations for one user
python poster_model.py recommend --user-id 42
```

Notes:

- The posters, feature files and saved models are gitignored, so you have to regenerate them on a fresh clone.
- Any posters that `download_posters.py` can't fetch are listed in `data/posters/missing.csv`. If you run it again, it skips posters that are already on disk.
- `poster_model.py evaluate --features genre` runs a genre-only control in place of the poster embeddings. It also works with `--cold-start` (`results/eval_genre_coldstart.json`).
- In the cold-start test, new movies have no rating history, so the baseline is each user's average rating instead of the user + movie bias baseline.

## Reproducibility

- Every script defaults to `--seed 0`. The seed controls the user sample, the train/val/test splits and model initialization.
- The user sample is drawn from the full ratings file. If you change `--sample-users` or `--min-movie-ratings`, the dataset changes, and the results are no longer comparable with the defaults.
- GPU nondeterminism in TensorFlow and PyTorch can still make numbers differ slightly from run to run.

## Repository layout

```
data/                 MovieLens 20M CSVs (Git LFS); posters/ and *.npz are generated here
loading_data.py       shared data loading / feature building
bayesian_model.py     Bayesian genre-preference model
MLP/                  MLP model, training-curve plots, saved history
download_posters.py   fetch posters from TMDb
poster_cnn.py         genre-from-poster CNN -> poster embeddings
poster_model.py       poster-similarity recommender (evaluate / recommend)
make_figures.py       report table and figure for the CNN method
results/              evaluation JSONs and figures
```
