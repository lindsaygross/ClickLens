# ClickLens

**Live site: https://lindsaygross.me/ClickLens/**

Compare 2 to 4 YouTube thumbnails before you publish. A vision model ranks them, shows where it looked, and finds the closest thumbnails in its dataset. The live site runs the model in your browser, so nothing is uploaded.

It also reports how far the ranking can be trusted, which is less than the original version of this project claimed. See [Results](#results).

## Team

- **Lindsay Gross**: data pipeline
- **Arnav Mahale**: modeling
- **Sharmil Nanjappa**: application

## What it does

| Piece | How |
|---|---|
| Ranking | EfficientNet-B0 (ImageNet weights, last two blocks and a new head fine-tuned) sorts a thumbnail into low, medium or high. Options are ranked by the probability of high. |
| Where it looked | Grad-CAM over the final feature map. |
| Similar thumbnails | Cosine similarity between the model's 1,280-d embedding and the 3,480 thumbnails in the dataset. |
| Data | 3,480 videos from 119 channels in gaming, travel and fitness, collected with the YouTube Data API in April 2026. |

### The label

YouTube does not publish click-through rate, so the model is not trained on it. Each video is labelled by `views / subscribers / log(age in days + 1)`, split into thirds across the dataset. "High" means the video drew more views than the channel's size and the video's age would suggest. Titles, topics and timing move that number too.

## Results

Three-class accuracy. Guessing gets 33.3%.

| Test | Accuracy | Picks the high performer from a high/low pair |
|---|---|---|
| Shipped model on the original test set (514 videos, split at random by video) | 55.4% | 80.5% |
| Retrained, 5 folds split by video | 55.6% | 81.6% |
| Retrained, 5 folds split by channel (no channel on both sides) | **35.7%** | **52.9%** |

Unseen-channel accuracy by niche (fitness | gaming | travel): 35.1% | 37.7% | 34.0%.

The original split put videos from the same channel in both train and test. A channel's thumbnails share a style, and 74.8% of videos carry their channel's most common label, so the model can score well by recognising channels. When whole channels are held out, accuracy falls to about chance. The model has not learned what makes a thumbnail work in general.

What that leaves it good for: seeing which known thumbnails a new one resembles and what the network fixes on. For choosing between options on a real channel, YouTube's Test and Compare measures actual viewers.

Reproduce with:

```bash
python scripts/experiment_channel_split.py --thumbs path/to/thumbnails
```

Notes on that experiment: it retrains the same recipe as `train_efficientnet.py` but caches the frozen layers, so the only augmentation is a horizontal flip. The per-video result matches the shipped model, which suggests the shortcut does not change the picture. 3,360 of the 3,480 thumbnails were still downloadable when it was run.

### Other limits

- **Centre crop.** Images are resized to 256 on the short side and cropped to the centre 224 pixels. On a 16:9 thumbnail the left and right quarters never reach the model. The site shades the part it cannot see.
- **Small and narrow.** 119 channels, three niches, one round of scraping.
- **Thumbnails change.** Creators swap them, so some current thumbnails differ from the ones the labels were built on.

## The live site

`docs/` is a static site served by GitHub Pages.

- `scripts/export_web.py` exports the trained model to ONNX with three outputs: class probabilities, a Grad-CAM map per class, and the embedding. Grad-CAM normally needs autograd, which the browser runtime does not have. For this network the gradient has a closed form, so it is written into the graph and checked against autograd at export time.
- The browser reproduces Pillow's resize filter so scores match the Python pipeline. On 60 thumbnails the probability of high differed by 0.001 on average.
- The reference embeddings are stored as int8 (4.5 MB), which keeps 98% of the exact top-5 neighbours.
- "Beat the model" draws high/low pairs from the videos held out of training and loads their thumbnails from YouTube.
- ONNX Runtime Web is vendored in `docs/vendor/`.

Run it locally:

```bash
python -m http.server --directory docs 8000
```

Rebuild the model and data files after retraining:

```bash
python scripts/export_web.py
```

Deployment: `.github/workflows/pages.yml` publishes `docs/` on every push to `main`. In the repository settings, Pages must have its source set to GitHub Actions.

## The original app

The first version was a FastAPI server with a React front end, deployed on Render's free tier (which sleeps when idle and may no longer be running). Both are still in the repository:

```bash
pip install -r requirements.txt
cd app/backend && uvicorn main:app --reload --port 8000
```

```bash
cd app/frontend && npm install && npm run dev
```

The server adds two things the static site does not have: a small rerank head over the nearest neighbours, and an optional `/analyze` endpoint that asks Claude for written advice when `ANTHROPIC_API_KEY` is set. Without a model file the server returns clearly flagged mock results.

## Training pipeline

```bash
cp .env.example .env                       # add a YouTube Data API key
python scripts/scrape_youtube.py           # metadata and thumbnails
python scripts/build_features.py           # labels and hand-built visual features
python scripts/train_baseline.py           # majority-class baseline
python scripts/train_xgboost.py            # gradient boosting on the visual features
python scripts/train_efficientnet.py       # the CNN
python scripts/evaluate.py
python scripts/extract_embeddings.py       # 1,280-d features per thumbnail
python scripts/build_index.py              # nearest-neighbour index for the server
python scripts/train_rerank_head.py
python scripts/experiment_channel_split.py # the unseen-channel test
python scripts/export_web.py               # files for the live site
```

## Repository layout

```
docs/            static site (GitHub Pages)
scripts/         data pipeline, training, evaluation, export
models/          trained weights and index
data/processed/  metadata, features, embeddings
app/backend/     FastAPI server (original app)
app/frontend/    React front end (original app)
notebooks/       exploration
```

## License

See [LICENSE](LICENSE). Thumbnails belong to their creators and are loaded from YouTube, not stored in this repository.
