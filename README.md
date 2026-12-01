# Motion artifact removal for fNIRS

This project compares methods for removing motion artifacts from oxyhemoglobin
(HbO) signals. Cedalion converts resting-state SNIRF recordings to HbO in M·mm
using unit pathlength factors. Preparation adds an SPM canonical double-gamma
hemodynamic response to resting HbO to form the clean target, then adds
simulated spikes and baseline shifts to form the noisy input.

## Setup

Use Python 3.11 or newer and uv.

```sh
uv sync
```

## Families and versions

A **family** is a kind of correction method. A **version** is a frozen set of
preparation, training where applicable, evaluation, and real-recording denoising
settings for that family. Names follow `<family>_v<N>_<descriptor>` and match
`^[a-z0-9]+_v[0-9]+_[a-z0-9]+(-[a-z0-9]+)*$`. The family is lowercase,
`N` follows development order, and the kebab-case descriptor names the most
significant change from the previous version.

| Version | Correction |
| --- | --- |
| `lstm_v1_last-sample` | The original learned LSTM, predicting the last sample of each window |
| `tddr_v1_cedalion` | Cedalion's Temporal Derivative Distribution Repair |
| `splinesg_v1_cedalion` | Cedalion's spline interpolation and Savitzky–Golay filter |
| `none_v1_uncorrected` | Identity baseline |

These four versions use the same resting HbO preparation, simulation settings,
and subject split. Evaluation skips the first 19 samples for each method so
they are scored on the same held-out samples.

## Data and commands

Place OpenNeuro ds007420 recordings under
`data/raw/ds007420/sub-<N>/nirs/`, where `<N>` is the numeric subject ID.
The pattern `*task-Rest*_nirs.snirf` matches both `Rest` and `Resting` runs.
Each run needs two wavelengths and 3D optode positions. Default background
preprocessing expects a sampling rate above 4 Hz and enough samples for a
10-second SplineSG window. Channel pruning checks intensity, signal-to-noise
ratio, and the 15–45 mm source-detector separation range.

For unmarked runs, preparation uses the full recording. When a stimulus is
present, the first stimulus row defines the rest block. Preparation applies
SplineSG to optical density and low-passes at 0.5 Hz by default. It aligns the
converted HbO runs on a zero-based grid at the lowest input sampling rate,
spanning the shortest run. Set `PreprocessingConfig.target_sampling_rate_hz`
to override the rate. Preparation requires at least three subjects and keeps
all runs and channels from each subject in one subset.

```sh
uv run main.py prepare VERSION
uv run main.py train VERSION
uv run main.py evaluate VERSION
uv run main.py all VERSION
uv run main.py denoise VERSION PATH [PATH ...] [--output-dir DIR]
uv run main.py list
uv run pytest
```

Use a full version name or an unambiguous prefix such as `lstm_v1`.
`prepare` saves the pairs and subject split. `train` fits learned methods
and exits successfully for classical methods and the identity baseline.
`evaluate` denoises and scores the saved test split. `all` runs those stages
in order, skipping training when the version has nothing to train.
`list` shows each version's family, trainability, and available outputs.

Pass `denoise` one or more SNIRF files or folders. It searches folders
recursively for `*.snirf` and preprocesses each whole recording. The LSTM
uses SplineSG in preprocessing, runs at the checkpoint's sampling rate,
and passes through its first `window_size - 1` samples. TDDR, SplineSG,
and the identity baseline use only the low-pass filter in preprocessing,
then apply their own correction to HbO. These versions use the recording's
sampling rate by default. The stage skips recordings with no surviving
channels or too few samples for preprocessing or correction. If the LSTM
checkpoint lacks a sampling rate, retrain with `uv run main.py train lstm_v1`.

Settings dataclasses and default roots live in `src/config.py`. Preparation
reuses a matching HbO cache by default. Set
`PreparationConfig.rerun_preprocessing` to `True` to rebuild it,
for example after changing the raw files. Set `device` in the training
or inference settings to `"cpu"` or `"cuda"` to force the LSTM device for
that stage. The default `"auto"` uses CUDA when PyTorch includes kernels for
the GPU's architecture and CPU otherwise. The pipelines save plots and
display them when the stage's `show_plots` setting is `True`.

## Outputs

- `data/processed/hbo/<dataset-dir-name>-<preprocessing-id>.npz` contains
  aligned HbO runs. The ID is a stable hash of the background preprocessing
  settings, including the target rate. Versions with the same settings
  share this cache.
- `data/processed/<version>/training_pairs.npz` contains the clean and noisy
  matrices, boolean artifact event masks, and subject, run, and channel
  numbers for each row. `data_split.npz` records the training, validation,
  and test subject numbers and zero-based row indices. `denoised_test.npz`
  contains the denoised test signals and their `row_indices` in the pairs.
- `results/<version>/` contains `preparation.json`, `evaluation.json`,
  `example_simulated_run.png`, and `example_denoising.png`. Learned
  versions also save `model.pt`, `training.json`, and `loss_curve.png`.
  The LSTM checkpoint stores weights, window size, hidden size, training-set
  normalization, and sampling rate. Every JSON report includes the version,
  family, full settings, Git HEAD, and working-tree dirty status. Git fields
  are null when unavailable.
- `results/<version>/denoised/<stem>_denoised.npz` stores `time` in seconds
  from the recording's first sample, `channel_labels`, `preprocessed_hbo`,
  `denoised_hbo`, and `sampling_rate_hz`. Both HbO arrays are in M·mm with
  shape (time, channel). The matching PNG overlays the channel with the
  largest RMS change. Recordings in one invocation need distinct file stems.
  Use `--output-dir` to write both files elsewhere.

Evaluation reports noisy and denoised RMSE in M·mm, relative RMSE reduction,
and mean per-signal Pearson correlations over signals with defined
correlations. They also give sample fractions and RMSE metrics for windows
with and without artifact events. Events include spike samples at or above
5% of the configured artifact amplitude and baseline-shift ramps. Windows
away from events can still contain a constant offset from an earlier shift.

## Adding a version

Add a named entry to the family's `VERSIONS` tuple in
`src/methods/<family>/versions.py` and set its frozen settings. Keep published
version settings intact and increment the development-order number when
introducing a change. Reuse the same preparation and evaluation settings to
compare methods on the same inputs, subjects, and samples.

For a new family, implement the `Version` and `Denoiser` interfaces in
`src/methods/base.py`. The loaded denoiser takes rows of HbO in M·mm and a
sampling rate and returns an array of the same shape. Learned versions
provide training settings and a training method that saves the checkpoint
to the version's results directory. Import heavy dependencies inside the
family's training or loading entry points, then add its `VERSIONS` to
`src/methods/registry.py`. The registry validates names and rejects
duplicates when it loads.

```text
main.py                Command-line entry point
src/
    config.py          Paths and settings dataclasses
    methods/           Registry, family versions, and correction implementations
    pipelines/         Stages shared by all methods
    preprocessing/     SNIRF conversion, time alignment, and HbO cache
    simulation/        Canonical HRF, artifacts, and training pairs
    training/          Subject splits, scaling, windows, loops, and device selection
    evaluation/        Whole-signal inference and held-out metrics
    visualization/     Preparation, loss, and denoising plots
tests/                 Synthetic fixtures and pipeline tests
```
