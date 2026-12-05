# fNIRS Motion Artifact Removal

A research pipeline for removing motion artifacts from functional near-infrared spectroscopy (fNIRS) recordings. It lets researchers denoise SNIRF files and train or compare methods on shared benchmarks.

## Features

- **Denoising:** Process SNIRF files or folders with named classical or learned methods.
- **Methods:** Compare TDDR, LSTM, U-Net, transformer, and other registered versions.
- **Training:** Prepare subject splits and simulated training data for trainable models.
- **Evaluation:** Score methods on shared simulated and real-motion recordings.
- **Reports:** Save numerical results and plots for inspection and comparison.
- **Data:** Download pinned public OpenNeuro datasets or a sample recording.

## Architecture

```mermaid
flowchart LR
    A["Public recordings"] --> B["Preprocess and prepare"]
    B --> C["Train model"]
    C --> D["Named denoising method"]
    E["User SNIRF recordings"] --> D
    D --> F["Denoised arrays and plots"]
    G["Shared benchmark recordings"] --> H["Evaluate and compare"]
    D --> H
```

- **Preparation:** Training uses preprocessed recordings, simulated artifacts, and subject splits.
- **Inference:** Classical methods run directly; learned methods load a trained checkpoint.
- **Evaluation:** The same method runs independently on benchmark inputs, producing reports and plots.

## Prerequisites & Installation

Install Python 3.11 or newer and [uv](https://docs.astral.sh/uv/getting-started/installation/), then run from the repository root:

```bash
uv sync --locked
```

List the registered versions:

```bash
uv run main.py list
```

## Usage

Download a sample and denoise it with TDDR, which needs no trained checkpoint:

```bash
uv run main.py data download sample
uv run main.py denoise tddr_v1_cedalion data/examples/ds007420/sub-174/ses-03/nirs/sub-174_ses-03_task-Motion_nirs.snirf
```

The output directory `results/tddr_v1_cedalion/denoised/` contains the denoised signals (`.npz`) and a plot (`.png`). Replace the sample path with your own SNIRF file or folder.

To run a learned method on the same sample, download its checkpoint from [Hugging Face](https://huggingface.co/SilverJunk08/ml-motion-artifact-removal).

```bash
uv run main.py model download mcunet_v2
uv run main.py denoise mcunet_v2 data/examples/ds007420
```

Use `uv run main.py model download all` for every checkpoint. The [GitHub Release](https://github.com/BenjaminDanker/ml-motion-artifact-removal/releases/tag/v0.1.0) has the complete backup ZIP.

Download the full dataset, prepare and train an LSTM, then evaluate it on the single-dataset benchmark:

```bash
uv run main.py data download ds007420
uv run main.py prepare lstm_v1_last-sample
uv run main.py train lstm_v1_last-sample
uv run main.py evaluate lstm_v1_last-sample --benchmark benchmark_v1
uv run main.py compare lstm_v1_last-sample --benchmark benchmark_v1
```

Training and evaluation write to `results/lstm_v1_last-sample/`. The `compare` command writes `results/comparison_benchmark_v1.md`.

Run `prepare` before evaluating a downloaded checkpoint so evaluation can check for overlap with the benchmark subjects. Browse the full results and plots in the [v7 leaderboard](https://benjamindanker.github.io/ml-motion-artifact-removal/).

## Configuration

| Variable / Flag | Required | Default | Description |
| --- | --- | --- | --- |
| `--benchmark` | No | `benchmark_v3` | Select `benchmark_v1` through `benchmark_v7` for evaluate, compare, or all. |
| `--output-dir` | No | `results/VERSION/denoised` | Set the denoise output directory; the data download command also accepts this flag for its download parent. |
| `--workers` | No | `0` | Set batch simulation workers for supported step-seeded training versions. |
| `--lookahead SEC` | No | Offline evaluation | Enable live evaluation for supported sequence versions with the specified lookahead. |
| `--hop SEC` | No | `1` | Set the live evaluation block duration; requires `--lookahead`. |
| `--twins` | No | Off | List trainable sensor-checked twins with `list`. |
| `src/config.py` | No | Built-in settings | Configure paths, preprocessing, training, and inference defaults in code. |

The default benchmark uses multiple datasets. For `benchmark_v7`, also place the project-provided `rest_movie_working_memory` dataset under `data/raw/`.

## Project Structure

```text
.
├── main.py          # Command-line entry point
├── pyproject.toml   # Dependencies and project settings
├── data/            # Downloaded and processed data
├── results/         # Checkpoints, reports, and plots
├── scripts/         # Helper scripts
├── src/             # Methods, pipelines, datasets, and evaluation
└── tests/           # Automated tests
```
