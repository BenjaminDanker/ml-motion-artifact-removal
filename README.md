# Motion artifact removal for fNIRS

This project compares methods for removing motion artifacts from oxyhemoglobin
(HbO) signals. Cedalion converts resting-state SNIRF recordings to HbO in M·mm
using unit pathlength factors. Simulation adds canonical hemodynamic responses
to resting HbO to form clean targets, then adds spikes and baseline shifts to
form noisy inputs.

## Setup

Use Python 3.11 or newer and uv.

```sh
uv sync
```

## Families and versions

A **family** is a kind of correction method. A **version** is a frozen set of
preparation, training where applicable, inference, and real-recording denoising
settings for that family. Names follow `<family>_v<N>_<descriptor>` and match
`^[a-z0-9]+_v[0-9]+_[a-z0-9]+(-[a-z0-9]+)*$`. The family is lowercase,
`N` follows development order, and the kebab-case descriptor names the most
significant change from the previous version.

| Version | Correction |
| --- | --- |
| `lstm_v1_last-sample` | The original learned LSTM, predicting the last sample of each window |
| `lstm_v2_bidirectional-60s` | A two-layer bidirectional LSTM with 64 hidden units per direction |
| `unet_v1_residual-60s` | A residual 1D U-Net with channel widths 32, 64, 128, and 256 |
| `tddr_v1_cedalion` | Cedalion's Temporal Derivative Distribution Repair |
| `splinesg_v1_cedalion` | Cedalion's spline interpolation and Savitzky–Golay filter |
| `none_v1_uncorrected` | Identity baseline |

All versions use the same resting HbO preprocessing and subject split.
`lstm_v1_last-sample` trains on fixed pairs from the original simulation.

## Data and commands

Place OpenNeuro ds007420 recordings under
`data/raw/ds007420/sub-<N>/nirs/`, where `<N>` is the numeric subject ID.
The pattern `*task-Rest*_nirs.snirf` matches both `Rest` and `Resting` runs.
Evaluation also needs the `*task-Motion_nirs.snirf` recordings for subjects
171 and 182 and their matching `*_events.tsv` files in the same directories.
The event `onset` column gives seconds from the recording's first sample.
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
all runs and channels from each subject in one subset. It rejects splits that
put ds007420 benchmark subjects 171 or 182 in training or validation.

```sh
uv run main.py prepare VERSION
uv run main.py train VERSION
uv run main.py evaluate VERSION
uv run main.py compare [VERSION ...]
uv run main.py all VERSION
uv run main.py denoise VERSION PATH [PATH ...] [--output-dir DIR]
uv run main.py list
uv run pytest
```

Use a full version name or an unambiguous prefix such as `lstm_v1`.
`prepare` saves the training data and subject split. `train` fits learned methods
and exits successfully for classical methods and the identity baseline.
`evaluate` scores the version on the shared `benchmark_v1`. Learned versions
need a checkpoint trained at the benchmark sampling rate from the current
prepared split. `all` runs preparation, training for learned versions, and
evaluation. `compare` prints a Markdown table and writes `results/comparison.md`.
It uses every `results/*/evaluation.json` by default and requires matching
benchmark names and inputs.
`list` shows each version's family, trainability, and available outputs.

Pass `denoise` one or more SNIRF files or folders. It searches folders
recursively for `*.snirf` and preprocesses each whole recording.
`lstm_v1_last-sample` uses SplineSG in preprocessing and passes through its
first `window_size - 1` samples. The other methods use only the low-pass filter
in preprocessing before their HbO correction. Learned versions run at their
checkpoint's sampling rate. TDDR, SplineSG, and the identity baseline use the
recording's sampling rate by default. The stage skips recordings with no surviving
channels or too few samples for preprocessing or correction. If the original LSTM
checkpoint lacks a sampling rate, retrain with `uv run main.py train lstm_v1`.

Version settings and default roots live in `src/config.py`. Preparation
reuses a matching HbO cache by default. Set
`PreparationConfig.rerun_preprocessing` to `True` to rebuild it,
for example after changing the raw files. Set `device` in the training
or inference settings to `"cpu"` or `"cuda"` to force the device for a learned
method at that stage. The default `"auto"` uses CUDA when PyTorch includes kernels for
the GPU's architecture and CPU otherwise. The pipelines save plots and
display them when the stage's `show_plots` setting is `True`.

## Sequence training

The bidirectional LSTM and U-Net share the same training settings. Preparation
saves SplineSG-preprocessed resting HbO and the subject split. Each training step
draws 64 random crops of 512 samples (about 59 seconds at 8.719 Hz) from training
subjects. The seeded simulator adds randomized HRFs and motion artifacts, with
a 50% chance of low-passing the artifacts on each crop.

Each input and target is centred on its own crop mean and scaled by dividing
by `1e-4` M·mm. The network predicts the artifact, which is subtracted from
the input. The loss is mean squared error after removing each crop's mean error.
Both versions use AdamW for 8,000 steps with a learning rate of `1e-3` and weight
decay of `1e-4`. Every 200 steps and at the end of training they evaluate the same
eight batches of 64 crops, drawn once from validation subjects using a separate
seed. The checkpoint keeps the weights from the step with the lowest validation
loss. The report and plot show the validation loss and the mean training loss
since the previous check.

At inference, each model processes the entire signal in one pass. It divides by
the same scale after subtracting the row mean, then restores the scale and mean
to the result. The U-Net temporarily pads the right edge by repeating the final
sample to reach a multiple of eight. Both versions correct the signal from the
first sample.

## benchmark_v1

The benchmark uses all surviving channels from the held-out ds007420 subjects
171 and 182 on a uniform grid at the native rate of approximately 8.719 Hz.
Both parts skip the first 19 samples and include an uncorrected baseline,
pooled results, and per-subject results.

- **Simulated.** Resting recordings receive the default SplineSG background
  preprocessing. A fixed seed adds randomized canonical HRFs and low-passed
  spikes and shifts. Offset-free RMSE in M·mm removes each signal's mean error
  and pools squared errors over all samples, near artifact events, and away
  from events. Events include spike samples at or above 5% of peak amplitude
  and shift ramps, taken after the artifact low-pass, extended forward by 19
  samples for scoring. The lasting offset after a shift counts as away from
  events, since removing it is part of the correction. Lower RMSE is
  better. Shape match is the mean per-signal Pearson r with the clean signal,
  where 1 is best. HRF amplitude error is the RMSE between output and clean
  GLM coefficients after fitting constant, linear, and quadratic terms. Lower
  amplitude error is better, both in M·mm and as a fraction of the mean true
  amplitude on signals with an HRF.
- **Real motion.** Each version uses its real-recording preprocessing. The
  reference uses 0.5 Hz low-pass preprocessing with SplineSG disabled. Motion
  left in is the ratio of first-difference power in windows from one second
  before to six seconds after movement onsets to the power in quiet periods
  farther than three seconds from any window. A value of 1 means movement
  periods are as calm as quiet ones, so values closest to 1 are best. Values
  above 1 mean motion remains, and values below 1 mean the method over-damps
  movement periods. Clean stretches kept is the quiet-period first-difference
  Pearson r against the reference, where 1 is best. Both indicators are medians
  over channels.

## Outputs

- `data/processed/hbo/<dataset-dir-name>-<preprocessing-id>.npz` contains
  aligned HbO runs. The ID is a stable hash of the background preprocessing
  settings, including the target rate. Versions with the same settings
  share this cache.
- `data/processed/<version>/training_pairs.npz` contains the clean and noisy
  matrices, boolean artifact event masks, and subject, run, and channel
  numbers for each row. Sequence versions save `background.npz` with the
  preprocessed resting HbO rows, their time grid, and their subject numbers.
  `data_split.npz` records the training, validation, and test subject numbers
  and zero-based row indices for either format.
- `data/processed/benchmark_v1/` caches the simulated benchmark by settings
  and raw resting files. Under `data/processed/<version>/`,
  `denoised_benchmark.npz` contains the simulated inputs, targets, events, HRF
  design, and predictions. `denoised_benchmark_motion.npz` stores subject and
  run numbers and the real-motion plot inputs and predictions under `run_0_*`,
  `run_1_*`, and so on. In both archives, HbO rows are signals or channels and
  columns are time samples.
- `results/<version>/` contains `preparation.json`, `evaluation.json`,
  `example_denoising.png`, and `example_real_motion.png`. Fixed-pair
  preparation also saves `example_simulated_run.png`. Learned versions save
  `model.pt`, `training.json`, and `loss_curve.png`. Learned checkpoints store
  weights, model settings, sampling rate, and training subjects. The original
  LSTM also stores its window size and training-set normalization. Sequence
  checkpoints store the crop length and scale. Every JSON report includes the version,
  family, benchmark name, version settings, Git HEAD, and working-tree dirty
  status. Git fields are null when unavailable.
- `results/<version>/denoised/<stem>_denoised.npz` stores `time` in seconds
  from the recording's first sample, `channel_labels`, `preprocessed_hbo`,
  `denoised_hbo`, and `sampling_rate_hz`. Both HbO arrays are in M·mm with
  shape (time, channel). The matching PNG overlays the channel with the
  largest RMS change. Recordings in one invocation need distinct file stems.
  Use `--output-dir` to write both files elsewhere.

## Adding a version

Add a named entry to the family's `VERSIONS` tuple in
`src/methods/<family>/versions.py` and set its frozen settings. Keep published
version settings intact and increment the development-order number when
introducing a change. `src/benchmark/settings.py` defines the shared inputs,
subjects, and scoring settings.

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
    benchmark/         Shared inputs, simulation cache, and scoring
    methods/           Registry, family versions, and correction implementations
    pipelines/         Stages shared by all methods
    preprocessing/     SNIRF conversion, time alignment, and HbO cache
    simulation/        Canonical HRF, artifacts, and training pairs
    training/          Subject splits, scaling, fixed windows, sequence crops, and device selection
    evaluation/        Whole-signal inference and held-out metrics
    visualization/     Preparation, loss, and denoising plots
tests/                 Synthetic fixtures and pipeline tests
```
