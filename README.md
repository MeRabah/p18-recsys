# Multi-Modal Recommendation System (text + images)

## Development

```bash
python -m virtualenv venv # setup virtual environment
source venv/bin/activate # activate the virtual environment
pip install -r requirements.txt # install the dependencies
```

## Folder Structure

```text
mmrecsys/
├── processed_data/ # ignored
├── raw_data/ # ignored
├── README.md
├── requirements.txt
├── src/
│   ├── models/
│   ├── data/
│   └── evaluation/
├── notebooks/
├── venv/ # ignored
├── .git/
└── .gitignore
```

## Data

The data used in this repo is the Amazon Review Data (2018); 1 categorie have been used:

- Luxury Beauty (within the dataset limit + has the most usable rows.)

**NOTE**: This repo uses the 5-core + the metadata datasets only.

Please put the raw downloaded data in a seperate folder outside the `src` folder.

### Datasets links:

[Amazon Review Data (2018)](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/)

## Time split and evaluation

Run from the repo root after `python -m src.data.build_processed_dataset`:

```bash
python -m src.data.time_split                       # processed_data/splits/ + split_info.json
python -m src.evaluation.evaluate --model popularity --stage test   # results/popularity_test.json
python -m pytest tests                              # checks on synthetic data
```

On Colab, use `notebooks/01_time_split_and_eval.ipynb`.

- **Split**: global time split, 80 / 10 / 10 of interactions (oldest → train, newest → test).
  `item_flags.parquet` marks items first seen in val or test (`cold_val`, `cold_test`).
- **Protocol**: for `--stage test`, fit on train + val and score on test; full ranking over
  all items with the user's history masked; users with no history are skipped and counted.
- **Metrics**: Recall@K and nDCG@K (K = 10, 20), reported for `overall`, `warm` (items seen
  in training) and `cold` (items never seen in training).
- **New models** only need `score(user_ids) -> (len(user_ids), n_items)` array; see
  `src/models/popularity.py`.
