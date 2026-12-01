# Motion artifact removal for fNIRS

This project trains an LSTM to remove simulated motion artifacts from
oxyhemoglobin (HbO) signals. Cedalion converts resting-state SNIRF recordings
to HbO in M·mm using unit pathlength factors. Preparation adds an SPM
canonical double-gamma hemodynamic response to resting HbO to form the clean
target, then adds simulated spikes and baseline shifts to form the noisy input.

## Setup

Use Python 3.11 or newer and uv.

```sh
uv sync
```

## Data and commands

Place OpenNeuro ds007420 recordings under
`data/raw/ds007420/sub-<N>/nirs/`, where `<N>` is the numeric subject ID. The
pattern `*task-Rest*_nirs.snirf` matches both the `Rest` and `Resting` runs.
Each run needs two wavelengths and 3D optode positions. The default
preprocessing expects a sampling rate above 4 Hz and enough samples for a
10-second SplineSG window. Channel pruning checks intensity, signal-to-noise
ratio, and the 15–45 mm source-detector separation range.

For unmarked runs, preparation uses the full recording. When a stimulus is
present, the first stimulus row defines the rest block. Preparation low-passes
HbO at 0.5 Hz by default, then interpolates each run onto a zero-based time grid
at the lowest input sampling rate, spanning the shortest run. The
`PreprocessingConfig.target_sampling_rate_hz` setting overrides the rate.

```sh
uv run main.py prepare   # recordings -> training pairs
uv run main.py train     # train and save the checkpoint and subject split
uv run main.py evaluate  # denoise and score the held-out test signals
uv run main.py denoise PATH [PATH ...] [--output-dir DIR]
uv run main.py all       # prepare, train, and evaluate in order
uv run pytest            # code tests
```

Pass `denoise` one or more SNIRF files or folders. It searches folders
recursively for `*.snirf`, preprocesses each whole recording, and runs the
trained model at the checkpoint's sampling rate. It skips recordings with
no surviving channels or too few samples for preprocessing or a full input
window. If your checkpoint lacks a sampling rate, retrain with
`uv run main.py train`.

Defaults live in `src/config.py`. Pass a config to the relevant pipeline's
`main()` to change defaults. Set `PreparationConfig.rerun_preprocessing` to
`False` to reuse the aligned HbO cache. Cache reuse applies the requested grid
to the stored samples. Rerun preprocessing to recover the full original time
span and sample rates. Set `device` in `TrainingConfig`, `EvaluationConfig`, or
`DenoisingConfig` to `"cpu"` or `"cuda"` to force a device for that stage.
The default `"auto"` uses CUDA when PyTorch includes kernels for the GPU's
architecture and CPU otherwise. `uv sync` installs PyTorch's CUDA 12.6 build,
which covers NVIDIA GPUs from the GTX 900 series up to the RTX 40 series; RTX 50
series GPUs need a newer CUDA build. On macOS, PyTorch supports only Apple
Silicon Macs on macOS 14 or newer. The pipelines save plots and display them
only when their `show_plots` setting is `True`.

## Outputs

- `data/processed/resting_state_hbo.npz` contains the aligned HbO runs.
  `data/processed/training_pairs.npz` contains the clean and noisy matrices,
  the boolean artifact event masks, and the subject, run, and channel numbers
  for each row. Run `uv run main.py prepare` to regenerate older pairs that
  lack the masks.
- `data/processed/data_split.npz` contains subject numbers and zero-based
  signal row indices for training, validation, and held-out test subjects.
  Training requires at least three subjects. Every channel and run from a
  subject stays in the same subset.
- `data/processed/lstm_denoised_test.npz` contains signals from held-out test
  subjects and their zero-based `row_indices` in the training pairs.
  `models/lstm_denoiser.pt` contains the model weights, window size, hidden size,
  training-set normalization, and training sampling rate.
- `results/denoised/<stem>_denoised.npz` stores `time` in seconds from the
  recording's first sample, `channel_labels`, `preprocessed_hbo`, `denoised_hbo`,
  and `sampling_rate_hz`. Both HbO arrays are in M·mm with shape (time, channel).
  The first `window_size - 1` samples are passed through unchanged.
  `<stem>_denoised.png` overlays both traces for the channel with the largest
  RMS change. Output filenames use the file stem, so processed recordings
  in the same invocation need distinct stems. Use `--output-dir` to write
  both files elsewhere.
- `results/preparation.json` records the runs, channels kept, common sampling
  rate, duration from first to last sample, and elapsed times.
- `results/training.json` records the training configuration, device, subset
  sizes, epoch losses, and per-epoch and total training times.
- `results/evaluation.json` records the checkpoint, device, subset sizes,
  inference times, and metrics for test samples with a full input window.
  Overall metrics include noisy and denoised RMSE in M·mm, relative RMSE
  reduction, and mean per-signal Pearson correlations over signals with
  defined correlations. The report also gives the fraction of samples, noisy
  and denoised RMSE, and relative RMSE reduction for windows with artifact
  events and windows without them. Events include spike samples at or above
  5% of the configured artifact amplitude and baseline-shift ramps. Windows
  away from events can still contain a constant offset from an earlier shift.
- `results/` also contains `example_simulated_run.png`, `loss_curve.png`,
  and `example_denoising.png`. Both example plots shade artifact events.

## Layout

```text
main.py                Entry point: prepare, train, evaluate, denoise, or all
src/
    config.py          Data paths and pipeline settings
    third_party_setup.py  Keeps the SNIRF reader's log out of the repo
    pipelines/         Preparation, training, evaluation, and denoising entry points
    preprocessing/     SNIRF conversion, time alignment, and HbO cache
    simulation/        Canonical HRF, artifacts, and training pairs
    training/          Subject splits, scaling, windows, loops, and device selection
    model/             LSTM denoiser
    evaluation/        Whole-signal inference and held-out metrics
    visualization/     Preparation, loss, and denoising plots
tests/                 Fast synthetic tests
```
