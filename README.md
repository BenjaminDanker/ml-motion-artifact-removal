# Motion artifact removal for fNIRS

This project compares methods for removing motion artifacts from fNIRS signals.
Cedalion converts SNIRF recordings to oxygenated and deoxygenated hemoglobin
(HbO and HbR) in M·mm using unit pathlength factors. Simulation adds canonical
hemodynamic responses to resting signals to form clean targets, then adds spikes
and baseline shifts to form noisy inputs.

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
| `lstm_v3_two-datasets` | The same bidirectional LSTM trained for 24,000 steps on two datasets |
| `lstm_v4_real-artifacts` | The two-dataset LSTM trained with a mix of synthetic and recorded artifacts |
| `lstm_v5_tddr-first` | TDDR followed by a bidirectional LSTM that removes the remaining artifact |
| `lstm_v6_tddr-input` | A bidirectional LSTM that uses noisy and TDDR-corrected inputs |
| `lstm_v7_hbo-hbr` | The two-dataset LSTM that corrects HbO and HbR together per channel |
| `lstm_v8_long-cosine` | The two-dataset LSTM with 72,000 steps and a warm-up and cosine learning-rate schedule |
| `lstm_v9_hbo-hbr-long` | `lstm_v7_hbo-hbr` trained with the `lstm_v8_long-cosine` schedule |
| `lstm_v10_gated` | The `lstm_v8_long-cosine` checkpoint with low-pass filtering and motion gating |
| `unet_v1_residual-60s` | A residual 1D U-Net with channel widths 32, 64, 128, and 256 |
| `unet_v2_two-datasets` | The same residual U-Net trained for 24,000 steps on two datasets |
| `unet_v3_real-artifacts` | The two-dataset U-Net trained with a mix of synthetic and recorded artifacts |
| `unet_v4_windowed` | The `unet_v2_two-datasets` checkpoint with windowed inference |
| `unet_v5_tddr-first` | TDDR followed by a windowed U-Net that removes the remaining artifact |
| `unet_v6_tddr-input` | A windowed U-Net that uses noisy and TDDR-corrected inputs |
| `unet_v7_hbo-hbr` | A two-dataset windowed U-Net that corrects HbO and HbR together per channel |
| `unet_v8_transformer-bottleneck` | A windowed U-Net with two transformer layers over time at the bottleneck |
| `unet_v9_long-cosine` | A two-dataset windowed U-Net with 72,000 steps and a warm-up and cosine learning-rate schedule |
| `unet_v10_hbo-hbr-long` | `unet_v7_hbo-hbr` trained with the `unet_v9_long-cosine` schedule |
| `unet_v11_tddr-first-long` | `unet_v5_tddr-first` trained with the `unet_v9_long-cosine` schedule |
| `unet_v12_gated` | The `unet_v9_long-cosine` checkpoint with low-pass filtering and motion gating |
| `unet_v13_hbo-hbr-gated` | The `unet_v10_hbo-hbr-long` checkpoint with low-pass filtering and motion gating |
| `unet_v14_hbo-hbr-broad` | `unet_v10_hbo-hbr-long` trained with the broader two-wavelength motion simulation |
| `unet_v15_hbo-hbr-broad-gated` | The `unet_v14_hbo-hbr-broad` checkpoint with low-pass filtering and motion gating |
| `unet_v16_hbo-hbr-dense` | `unet_v14_hbo-hbr-broad` trained with a wider range of motion event rates |
| `unet_v17_hbo-hbr-dense-gated` | The `unet_v16_hbo-hbr-dense` checkpoint with the same low-pass filtering and motion gating as v15 |
| `unet_v18_hbo-hbr-dense-transformer` | The dense HbO + HbR U-Net with temporal attention at the bottleneck |
| `unet_v19_hbo-hbr-dense-transformer-gated` | The v18 checkpoint with low-pass filtering and motion gating |
| `mcunet_v1_channel-attention` | A windowed U-Net with two transformer layers across channels at each bottleneck time step |
| `mcunet_v2_channel-attention-dense` | The channel-attention U-Net with dense shared motion and the 72,000-step schedule |
| `mcunet_v3_channel-attention-dense-gated` | The mcunet v2 checkpoint with low-pass filtering and motion gating |
| `mcunet_v4_channel-attention-imu-clean` | The mcunet v2 recipe with three background datasets and IMU-filtered rest stretches |
| `mcunet_v5_channel-attention-imu-clean-gated` | The mcunet v4 checkpoint with low-pass filtering and motion gating |
| `mcunet_v6_channel-attention-sensor-checked` | The mcunet v4 recipe with background runs restricted to those with usable gyroscopes |
| `mcunet_v7_channel-attention-sensor-checked-gated` | The mcunet v6 checkpoint with low-pass filtering and motion gating |
| `transformer_v1_patch-encoder` | A bidirectional encoder trained from scratch on overlapping time patches |
| `transformer_v2_patch-encoder-gated` | The transformer v1 checkpoint with low-pass filtering and motion gating |
| `transformer_v3_gpt2-frozen` | The first six layers of text-pretrained GPT-2 small with causal attention and frozen attention and feed-forward weights |
| `transformer_v4_gpt2-frozen-gated` | The transformer v3 checkpoint with low-pass filtering and motion gating |
| `transformer_v5_roberta-frozen` | The first six layers of text-pretrained RoBERTa-base with bidirectional attention and frozen attention and feed-forward weights |
| `transformer_v6_roberta-frozen-gated` | The transformer v5 checkpoint with low-pass filtering and motion gating |
| `tddr_v1_cedalion` | Cedalion's Temporal Derivative Distribution Repair |
| `wavelet_v1_cedalion` | Cedalion's wavelet correction (Molavi and Dumont 2012, IQR 1.5) |
| `splinesg_v1_cedalion` | Cedalion's spline interpolation and Savitzky–Golay filter |
| `cbsi_v1_correlation` | Correlation-based signal improvement on HbO and HbR (Cui et al. 2010) |
| `pca_v1_tpca` | Cedalion's recursive targeted PCA on both optical-density wavelengths (Yücel et al. 2014) |
| `none_v1_uncorrected` | Identity baseline |

All versions use the same resting HbO preprocessing. The published
single-dataset versions keep the original ds007420 subject split.
`lstm_v1_last-sample` trains on fixed pairs from the original simulation.

### Sensor-checked twins

Append `-sc` to a background-crop version's full name to use its sensor-checked
twin. Twins use the same background as `mcunet_v6_channel-attention-sensor-checked`
with `ds007420`, `ds006377`, and `rest_movie_working_memory`,
`imu_clean_background=True`, and `imu_require_sensor=True`. All twins use
multi-dataset crop sampling. Datasets are sampled equally by default. If a
recipe specifies weights, its datasets keep their weights and each added
dataset receives their mean. Training and inference settings are inherited.

Windowed and gated variants use their source's `-sc` checkpoint. For example,
`unet_v17_hbo-hbr-dense-gated-sc` uses `unet_v16_hbo-hbr-dense-sc`.
Each twin has its own `results/<name>/` and `data/processed/<name>/`.
`uv run main.py list` includes these versions. Use
`uv run main.py list --twins` for the trainable twin names, one per line, in
descending order of training steps.

- `lstm_v1_last-sample` trains on fixed pre-simulated pairs.
- `mcunet_v2` and its gated `mcunet_v3` already have sensor-checked counterparts in `mcunet_v6` and `mcunet_v7`.
- `mcunet_v4` and `mcunet_v5` already use IMU-cleaned data from all three datasets, with sensor-required counterparts in `mcunet_v6` and `mcunet_v7`.
- `mcunet_v6` and `mcunet_v7` already use the sensor-checked background and checkpoint.
- `tddr`, `splinesg`, `wavelet`, `cbsi`, `pca`, and `none` require no training.

## Data and commands

Place the datasets under `data/raw/`. A dataset directory can be a symlink.
Keep the BIDS subject directories and any event sidecars together.

| Dataset directory | Inputs | Used for |
| --- | --- | --- |
| `ds007420/sub-<N>/nirs/` | `*task-Rest*_nirs.snirf` and `*task-Motion_nirs.snirf` with matching events TSVs | Original training background, the real artifact banks, and all benchmarks |
| `ds006377/sub-<N>/nirs/` (CC0) | Four NIRx resting tasks per subject, `*task-00[1-4]Resting[LR]H_run-*_nirs.snirf`, with matching events TSVs | Training background and v2–v7 simulation |
| `ds005929/sub-<N>/ses-1/nirs/` (CC0) | `*task-MA_run-01_nirs.snirf` with matching events TSVs | Yücel 2014 induced motion in v2–v7 |
| `rest_movie_working_memory/sub-<N>/nirs/` | Two `task-RS` and two movie runs (`task-M1CC1` and `task-M2HO1`) per subject, with gyroscopes and stimuli embedded in the SNIRF files | Resting background for the IMU-clean versions and held-out rest and movies for v6 |

ds007420 uses the first embedded stimulus as the rest block when present and
the full run otherwise. ds006377 uses the interval between its first two
chronological event onsets and reports how many runs it skips for missing markers.
The ds005929 reader removes empty landmarks in a temporary copy and corrects
the optode positions from centimetres to millimetres. The ds005929 and ds006377 readers
interpret the sample times as seconds where the export labels the time unit
`unknown`.

The rest and movie dataset contains NIRx recordings from 16 subjects, at
760/850 nm and 10.17 Hz. It uses the embedded `Rest` stimulus to select each
900-second resting block and keeps the whole recording for each movie. Movie
run numbers give the viewing order. The seeded subject split (seed 44) reserves
four subjects for testing and allocates the other 12 to training and validation
(11 and one, respectively). Preparation skips rest runs without a `Rest`
marker.

Each run needs two wavelengths and 3D optode positions. Default background
preprocessing expects a sampling rate above 4 Hz and enough samples for a
10-second SplineSG window. Channel pruning checks intensity, signal-to-noise
ratio, and the 15–45 mm source-detector separation range.

Preparation applies SplineSG to optical density and low-passes at 0.5 Hz by
default. The original preparation aligns all runs at the lowest input sampling
rate over the shortest run. Set `PreprocessingConfig.target_sampling_rate_hz`
to override that rate. The new sequence versions use
`background_sampling_rate_hz`, which defaults to the benchmark rate of about
8.719 Hz, and retain each run's duration. Preparation requires at least three
subjects per training dataset. ds007420 uses its original split and
ds006377 uses a separate 80/10/10 subject split with seed 43. All recordings and
channels from a subject stay together, and preparation rejects benchmark
subjects in training or validation.

```sh
uv run main.py prepare VERSION
uv run main.py train VERSION
uv run main.py evaluate VERSION [--benchmark NAME]
uv run main.py compare [VERSION ...] [--benchmark NAME]
uv run main.py all VERSION [--benchmark NAME]
uv run main.py denoise VERSION PATH [PATH ...] [--output-dir DIR]
uv run main.py list
uv run pytest
```

Use a full version name or an unambiguous prefix such as `lstm_v1`.
`prepare` saves the training data and subject split. `train` fits versions
that have their own training settings. It also accepts classical methods,
the identity baseline, and `unet_v4_windowed`.
`evaluate`, `compare`, and `all` default to `benchmark_v3`. Pass
`--benchmark benchmark_v4` for broader simulated motion and the semi-simulated
response recovery test. `benchmark_v5` adds response detection in real motion,
`benchmark_v6` adds a gyroscope-marked natural motion test, and `benchmark_v7`
checks the simulated backgrounds and ds007420 movement labels with gyroscopes.
`benchmark_v1` and `benchmark_v2` are also selectable.
Learned versions need a checkpoint trained at the benchmark sampling rate
from the current prepared split. `all` runs preparation and evaluation, with
training in between for versions that fit their own weights. `compare` prints a Markdown
table and writes `results/comparison_<benchmark>.md`.
It discovers reports for the selected benchmark when no versions are given
and requires matching benchmark inputs. It also reads existing
`evaluation.json` files for `benchmark_v1`.
`list` shows each version's family, trainability, and available outputs. It
also identifies windowed inference and shared checkpoints where applicable.

Pass `denoise` one or more SNIRF files or folders. It searches folders
recursively for `*.snirf` and sends both preprocessed chromophores for each
whole recording to the method's run-level interface.
`lstm_v1_last-sample` uses SplineSG in preprocessing and passes through its
first `window_size - 1` samples. The other methods use only the low-pass filter
in preprocessing before correction. Learned versions run at their checkpoint's
sampling rate. Classical methods and the identity baseline use the recording's
sampling rate by default. The stage skips recordings with no surviving
channels or too few samples for preprocessing or correction. If the original LSTM
checkpoint lacks a sampling rate, retrain with `uv run main.py train lstm_v1`.

Version settings and default roots live in `src/config.py`. Preparation
reuses a matching hemoglobin cache by default. Older HbO-only background caches
remain readable, and the next preparation fills in HbR and the run metadata.
Set
`PreparationConfig.rerun_preprocessing` to `True` to rebuild it,
for example after changing the raw files. Set `device` in the training
or inference settings to `"cpu"` or `"cuda"` to force the device for a learned
method at that stage. The default `"auto"` uses CUDA when PyTorch includes kernels for
the GPU's architecture and CPU otherwise. The pipelines save plots and
display them when the stage's `show_plots` setting is `True`.

## Sequence training

The bidirectional LSTM and U-Net share their training recipe. Each training step
draws 64 random crops of 512 samples (about 59 seconds at 8.719 Hz). The original
sequence versions sample the aligned ds007420 rows. The two-dataset versions pick
ds007420 or ds006377 with equal probability, then choose a subject, one of their
rows that can fit the crop, and a crop start, each uniformly. Set
`background_weights` in the same order as `background_datasets` to change
the dataset probabilities. The seeded simulator adds
randomized HRFs and motion artifacts, with a 50% chance of low-passing the
synthetic artifacts on each crop.

`lstm_v4_real-artifacts` and `unet_v3_real-artifacts` use the same two-dataset
background and training schedule as their predecessors. During preparation,
they build separate motion banks from their ds007420 training and validation
subjects. Subjects 171 and 182 and all of ds005929 are reserved for benchmark
testing. Each motion run uses the real-recording HbO preprocessing with channel
pruning and a 0.5 Hz low-pass, then is resampled at the crop rate.

For each movement, preparation cuts the samples from one second before onset
through six seconds after onset, plus up to three seconds of tail. It subtracts
the channel median from the two seconds before the window. It skips windows
that overlap the following window or lack a complete baseline or movement window.
A channel's first-difference power in the window must reach four times its quiet
power, measured over samples more than three seconds from any movement window.
Set `artifact_bank.power_factor` to adjust that threshold.

The simulator replaces half the expected synthetic events with bank events by
default, keeping the total rate at one event per 20 seconds on average. Set
`artifact_bank.fraction` to change the mix. For each bank event, it draws a
subject uniformly and then a segment uniformly from that subject. It applies a
random sign and a log-uniform scale from 0.5 to 2, and clips the segment to the
crop at a random position. Bank segments retain their preprocessing filter and
hold their final value through the end of the crop. The event mask covers the
movement window only. The fixed validation crops use their own bank and seed.

Each input and target is centred on its own crop mean and scaled by dividing
by `1e-4` M·mm. The network predicts the artifact, which is subtracted from
the input. The loss is mean squared error after removing each crop's mean error.
The original sequence versions use AdamW for 8,000 steps and the new versions
use 24,000 steps. The standard learning rate is a constant `1e-3` and the
weight decay is `1e-4`.
Every 200 steps and at the end of training they evaluate the same eight batches
of 64 crops, drawn once with the same sampling scheme over validation subjects
using a separate seed. The checkpoint keeps the weights from the step with the
lowest validation loss. The report and plot show the validation loss and the
mean training loss since the previous check.

Trainable `-sc` twins and `mcunet_v6` seed each training batch from the
training seed and step number. Run `uv run main.py train VERSION --workers N`
to prefetch batches in N CPU processes. The default of 0 simulates batches in
the training process. Every worker count produces the same batches in step
order, and validation still uses its own fixed seed. The training report records
the worker count and training steps per second.

At inference, the LSTMs and `unet_v1` through `unet_v3` process the entire
signal in one pass. They divide by the training scale after subtracting the
row mean, then restore the scale and mean to the result. The U-Net temporarily
pads the right edge by repeating the final sample to reach a multiple of
eight. Sequence models predict an artifact from the first sample.

### Windowed U-Net inference

`unet_v4_windowed` and subsequent U-Net versions, including `mcunet_v1`,
use windows of the checkpoint's training crop length, with a 50% overlap
and the last window aligned to the end. They centre and scale each window
like a training crop.
Before blending, they shift each artifact estimate to match the mean of the
blended estimate over the overlap. The first estimate keeps its offset. A
linear cross-fade blends the overlap, and the model subtracts the assembled
artifact estimate from the signal. Signals at most one crop long use a
single pass.

`unet_v4_windowed` loads `results/unet_v2_two-datasets/model.pt`. Run
`prepare unet_v4_windowed` to save its split with the same settings as
`unet_v2_two-datasets`. Evaluation checks that split against the shared
checkpoint. `train` and `all` skip fitting weights for `unet_v4_windowed`.

### TDDR + network versions

The four TDDR + network versions use the same two datasets and 24,000-step
training schedule as `lstm_v3_two-datasets` and `unet_v2_two-datasets`.
Batched TDDR runs on each noisy crop during training and on the whole signal
at inference, before any U-Net windowing. Signals of 12 samples or fewer pass
through the TDDR step because its filter needs more samples.

- **TDDR first.** The only input is the TDDR-corrected signal. The network
  estimates the remaining artifact, which is subtracted from that signal.
- **TDDR input.** The noisy and TDDR-corrected signals are two input channels.
  Each is centred on its own mean and divided by the same training scale.
  The network's artifact estimate is subtracted from the noisy signal.

Both modes train against the clean crop with the same offset-invariant loss.
Sequence checkpoints record the input mode. Checkpoints saved before this
setting was added load in the noisy-only mode.

### HbO + HbR and attention versions

`lstm_v7_hbo-hbr` and `unet_v7_hbo-hbr` use the two-dataset training
settings for 24,000 steps. Each crop uses cached HbO and HbR from one row.
The simulation adds an HbR response and draws each motion artifact at both
wavelengths in optical density, independently across rows. Each chromophore
is centred on its own crop mean and uses the same scale. The network predicts
an artifact for each chromophore, and the loss sums their offset-free MSEs.
Windowed inference aligns and blends each chromophore's artifact separately.

`mcunet_v1_channel-attention` trains for 24,000 steps on batches of four run
crops. Sampling picks a dataset, a subject, and a run, then draws 16 distinct
surviving channels over one common interval. The training report counts runs
skipped for having fewer than 16 channels in each dataset and subset. The
simulation uses the calibrated shared-motion settings below with HbR responses
and optical-density artifacts. A shared U-Net processes each channel's two
chromophores. At each downsampled time step, two pre-norm transformer layers
with four heads and dropout of 0.1 attend across channels. Inference keeps the
training set size: it splits a run's channels into random groups of exactly 16
(topping up the last group with channels already covered), repeats this over
four random groupings, and averages each channel's outputs, while windowing
over time. Runs with 16 or fewer channels run as one group.

`unet_v8_transformer-bottleneck` uses the single-HbO two-dataset training
settings for 24,000 steps. It applies two pre-norm transformer layers with
four heads and dropout of 0.1 to the 64 time tokens in each 512-sample crop.
The bottleneck adds sinusoidal time positions. Both transformer bottlenecks
use the U-Net bottleneck width and a feed-forward width four times as large.

`lstm_v8_long-cosine` and `unet_v9_long-cosine` extend their single-HbO
two-dataset training to 72,000 steps. The learning rate warms up linearly
to `1e-3` at step 1,000, then decays by cosine to `1e-5` at step 72,000.
Set `SequenceTrainingConfig.cosine_warmup_steps` to enable this schedule.

`unet_v14_hbo-hbr-broad` keeps the 72,000-step schedule, two-chromophore
architecture, and windowed inference of `unet_v10_hbo-hbr-long`. It sets
`SequenceVersion.run_simulation` for both training and validation to
`unet_v10`'s training simulation plus the wavelength pairs and OD ratio bounds
of `BROAD_MOTION`. Each independently sampled single-channel crop gets its own
simulation and wavelength draw.

`unet_v16_hbo-hbr-dense` uses the same training settings as v14 and sets
`RunSimulationConfig.artifact_rate_scale_range` to `(0.5, 5.0)`. Each
simulated run or independent training or validation crop draws one log-uniform
multiplier for the rates of spikes, shifts, and any shared or recorded motion
events. At five times the default rate, spikes occur every 6 seconds on
average and shifts every 12 seconds. The default `(1.0, 1.0)` skips the draw
and keeps the original event rates. `unet_v17_hbo-hbr-dense-gated` reuses the
v16 checkpoint with v15's 0.5 Hz low-pass filter and 1.0 motion gate.

### Transformer versions

`unet_v18`, `mcunet_v2`, and the patch transformers use the `unet_v16` recipe
with HbO and HbR, dense motion, both background datasets, 512-sample crops,
and windowed inference. They train for 72,000 steps with a 1,000-step warm-up
and cosine decay. `unet_v18` attends across time at the U-Net bottleneck.
`mcunet_v2` attends across channels and trains on batches of four groups of
16 channels with shared motion. Each trained version has a gated twin that
reuses its checkpoint with the v17 filter and motion gate.

`mcunet_v4_channel-attention-imu-clean` uses the mcunet v2 training settings
and adds `rest_movie_working_memory` to its background datasets.
`imu_clean_background=True` removes samples within three seconds of the
dilated IMU mask in any background recording with a usable gyroscope. Each
remaining stretch of at least one training crop (512 samples for mcunet v4)
gets its own run number for crop sampling. Preparation reports the seconds
removed per dataset, including discarded short stretches. The option defaults
to off. The gated `mcunet_v5_channel-attention-imu-clean-gated` reuses the v4
checkpoint. Both versions are registered.

`imu_require_sensor=True` drops rest runs without a usable gyroscope when
`imu_clean_background` is enabled. It defaults to off. Preparation reports the
number and duration of these runs for each dataset. If a subject loses all its
background rows, its split slot is dropped without reassigning any subjects.
Preparation raises an error if a dataset loses its entire training or validation
subset. `mcunet_v6_channel-attention-sensor-checked` uses the v4 recipe with both
options enabled. `mcunet_v7_channel-attention-sensor-checked-gated` uses the v6
checkpoint with the same filter and gate as mcunet v5. Both versions are
registered.

The patch models embed overlapping 16-sample patches every eight samples.
A transposed convolution reconstructs the HbO and HbR artifacts at the
original length. `transformer_v1` trains a six-layer bidirectional encoder
from scratch with sinusoidal positions and a peak learning rate of `5e-4`.

Following the GPT-2 transfer setup in *One Fits All* (Zhou et al.,
NeurIPS 2023), `transformer_v3` feeds patch embeddings into text-pretrained
GPT-2 small to test whether its learned attention and feed-forward weights
transfer to artifact removal. `transformer_v5` tests the same idea with
RoBERTa-base. Both use the first six layers, freeze attention and feed-forward
weights, and train the patch embedding, reconstruction head, layer norms, and
learned position embeddings at a peak learning rate of `1e-4`. GPT-2 keeps
causal attention and RoBERTa uses bidirectional attention without a pooler.

Only training initialization loads the Hugging Face weights. Evaluation and
inference restore the trained checkpoint. Set `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`
if a stale Hugging Face token interferes with accessing public models.

### Low-pass filtering and motion gating

The gated versions reuse trained checkpoints and set `output_low_pass_hz` to
`0.5` and `motion_gate` to `1.0`. After blending any windows and averaging any
channel groups, they apply a zero-phase Butterworth low-pass to each output
row. The gate compares changes in the resulting artifact estimate with a
robust scale of the input derivative and integrates the retained changes.
With a nonzero scale, the result starts at the input's first sample. HbO and
HbR use independent gates for each channel. Both settings are off by default
for sequence versions.

### Two-chromophore classical baselines

`cbsi_v1_correlation` computes `alpha = std(HbO) / std(HbR)` for each
channel. Corrected HbO is `(HbO - alpha * HbR) / 2` and corrected HbR is
`-corrected_HbO / alpha`. A channel passes through when either chromophore
is constant.

`pca_v1_tpca` uses the run's original wavelengths and the inverse of the
preprocessing conversion to reconstruct optical density. Cedalion detects
motion over 0.5 seconds and masks one second on either side. The recursive
PCA defaults use a standard-deviation multiplier of 20, an amplitude
threshold of 5 OD, a cumulative variance threshold of 0.97, and up to five
passes. Correction stops when there are no usable motion samples for PCA.
The corrected optical density is converted back to HbO and HbR.

These baselines, both `*_v7_hbo-hbr` versions, and `mcunet_v1` require
HbR. Evaluate them with `benchmark_v3` or later.

## Live (streaming) evaluation

```sh
uv run main.py evaluate VERSION --benchmark NAME --lookahead SEC [--hop SEC]
```

Live evaluation supports sequence versions with a model window length that
process channels independently. `--hop` is the output block duration in seconds
and defaults to 1. `--lookahead` is how many seconds of input to wait for after
each block ends. The denoiser's delay ranges from lookahead to lookahead plus
hop, with both durations rounded to samples. Each emitted block must fit in the
model window after allowing for lookahead.

The benchmark input preprocessing still runs offline, including the 0.5 Hz
zero-phase low-pass and optical density computed from the whole recording.
The measured delay covers only the denoiser. Live evaluation records both
durations in `evaluation_<benchmark>_lookahead<L>[_hop<H>].json`. The filename
includes the hop suffix for durations other than 1 second. Scores are saved
without denoised outputs or example plots. `compare` reads the offline reports.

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

## benchmark_v2

The second benchmark keeps the original metric definitions and sampling rate.
Its simulated part uses held-out ds007420 subjects 171 and 182 plus the
ds006377 test subjects, with all surviving channels at their individual run
lengths. A fixed seed drives the randomized simulation. Metrics operate on each
signal's time grid. RMSE pools scored samples and Pearson r averages over
signals. HRF amplitude error pools fitted coefficients across signals with
valid HRF regressors.

The real-motion part includes the original ds007420 motion runs and all seven
ds005929 subjects. The ds005929 movement windows start one second before each
onset and end at onset plus the event's duration. Quiet periods use the same
three-second margin as `benchmark_v1`.

Reports include pooled metrics and results by dataset and subject. The
comparison shows pooled results and separate tables for each dataset in each
benchmark part.

## benchmark_v3

The third benchmark uses the same subjects, rest blocks, motion windows,
sampling rate, and HbO metrics as v2. It simulates all surviving channels of
each rest run together and provides HbO and HbR for both benchmark parts.
Simulated inputs use a fixed seed and a cache keyed on the code, settings,
and source inputs. When a method returns HbR, the evaluation JSON includes
`metrics.simulated_hbr`, with the same pooled, per-dataset, and per-subject
scores as HbO. Compare tables display HbO metrics.

`simulate_run` in `src/simulation/run.py` enables HbR responses, two-wavelength
motion, and shared events through separate options. The defaults reproduce the
original HbO simulation. An HbR response uses the same onsets and canonical
shape as HbO, a per-channel HbR/HbO amplitude ratio uniform from −0.5 to −0.2,
and a per-channel delay uniform from 0 to 1 second by default.

Each artifact draws optical density (OD) amplitudes `a` and `a*r`, with `r`
log-uniform from 0.8 to 1.25. Let `C` be Cedalion's inverse Prahl extinction
matrix for the recording's wavelengths in M·mm. With unit pathlength factors,
the 1 mm reference length used in preprocessing cancels when the result is
converted to M·mm. Equal OD changes therefore give HbO amplitude
`a * (C[0,0] + C[0,1])`. Dividing the original log-uniform HbO amplitude
bounds (5e-5 and 1e-3 M·mm) by `abs(C[0,0] + C[0,1])` gives the OD bounds.
This recovers the original HbO amplitude distribution at ratio 1 before
channel gains and filtering. V3 applies the v2 0.5 Hz filter to both
chromophores. At sampling rates of 1 Hz or below, the sampled band is already
within the low-pass band.

A shared event draws one spike decay or shift ramp and reaches every channel
by default. Its peak amplitude is drawn log-uniformly from 1.5e-4 to 3e-3
M·mm before wavelength-ratio variation. Each channel draws a log-uniform
gain magnitude from 0.05 to 1, a positive sign with 65% probability, a delay
of 0–1 s, and a log-uniform duration scale of 0.5–2 for its spike decay or
shift ramp, since channels at different places on the head move differently.
The gain magnitudes are normalized so that the largest is 1. Whether the event
is low-passed is drawn once per event, so all its channels match. These
settings were calibrated on the instructed movements of the ds007420 training
subjects. A fraction `f` of events (30% by default) select a single
channel uniformly and use the original amplitude bounds. For `n` channels
and a target per-channel event rate `λ`, the run draws each event type at
rate `n*λ / ((1−f)*n + f)` with the defaults. The denominator is the expected
number of channels hit by each event. This preserves v2's mean rates
of one spike per 30 seconds and one shift per 60 seconds on each channel.

## benchmark_v4

The simulated part uses the same resting runs and scores as v3 with the
`BROAD_MOTION` preset. Set `RunSimulationConfig.artifact_wavelength_pairs` to
draw one pair uniformly per simulated run for the artifact conversion. An
empty tuple uses the recording's wavelengths. `artifact_wavelength_ratio_range`
sets the log-uniform OD ratio bounds. The broad preset draws from 760/850 and
690/830 nm and widens the bounds to 0.3–1.5. This spans ratios where the two
chromophores move in opposite directions under the Prahl conversion. Backgrounds
and HRFs are unchanged.

V4 keeps the two real-motion measures and adds a semi-simulated test inspired
by [Cooper et al. (2012)](https://doi.org/10.3389/fnins.2012.00147). Each real
motion run gets three seeded designs with the first onset drawn in the first
15 seconds and later onsets 30–50 seconds apart, independently of the movement
annotations. The designs convolve 20-second blocks with the SPM canonical HRF
and scale the isolated block response to unit peak. All channels share each
design, with HbO amplitudes drawn from the upper half of the simulation range.
HbR has −0.3 times the HbO amplitude and a 0.5-second delay.

Each response is added to the preprocessed method input. The GLM fits the
output with the corresponding design regressor, a constant, and linear drift
after skipping the leading samples. Amplitude error is the coefficient RMSE
divided by the mean true amplitude magnitude, in percent. The uncorrected score
uses the shared real-motion reference with the same injection. Scores pool all
channel and design fits within each dataset and across both datasets. The tables
show HbO and HbR amplitude error where the method returns those chromophores.
Activity already present in the recordings contributes to the recovered
coefficients for every method.

## benchmark_v5

V5 keeps the v4 tests and adds an ROC test on the same nine real-motion runs.
Each run gets three additional designs from a separate seed stream, with the
same block timing and HbR delay as v4. Every channel receives a response. The
HbO amplitude is drawn uniformly from one quarter to one half of the upper
simulation amplitude bound, and the HbR amplitude is −0.3 times the HbO amplitude.

The positives are the runs with these responses added to the preprocessed
input. The negatives reuse the method's output on the plain runs, fitted with
the same three designs. The uncorrected scores use the shared reference with
and without the additions. For both sets, the v4 GLM estimates a response
t-statistic using ordinary least squares after the same leading samples are
skipped. HbR uses the negative of the fitted t-statistic to score decreases
and is reported for methods that return HbR.

The ROC AUC measures how often positives rank above negatives, counting ties
as half. AUC is 0.5 at chance and 1 with perfect separation. The second score
is the fraction of positives above the 95th percentile of the negatives, the
threshold for 5% false alarms. Higher is better for both scores. The comparison
reports them for each dataset and after pooling all channel and design fits.

## benchmark_v6

V6 reuses v5's inputs and scores and adds a `natural_motion` part. It uses
the two resting blocks and two full movies from each of the four held-out
subjects in `rest_movie_working_memory` (16 runs).

Each gyroscope axis is interpolated from its own timestamps to the fNIRS
clock. The three axes are median-centered, and movement is marked where the
magnitude of any gyroscope exceeds 5 degrees per second, or four times that
sensor's median magnitude in the run if higher (some sensors are noisy). The
mask includes
one second on either side of those samples. Quiet samples are more than
three seconds from the resulting mask. The motion power and quiet-stretch
correlation scores use the same channel metrics as the induced-motion test.
Runs with an empty movement mask contribute to the quiet-stretch measure.

The natural-motion runs also receive the v4 amplitude-recovery and v5
detection tests using separate seeded designs for each. The report and
comparison show pooled scores and separate results for rest and movie.
Output HbR scores appear for methods that return HbR.

## benchmark_v7

V7 keeps the v6 parts, seeds, and metrics. For simulated HbO and HbR, it checks
held-out ds007420 and ds006377 rest recordings with the training background's
gyroscope rule. It removes samples within three seconds of the dilated IMU
mask and keeps each remaining stretch of at least `min_clean_stretch_sec`
(60 seconds by default). Each stretch is simulated independently. Runs without
a usable gyroscope are dropped. The simulated inputs have a separate cache.

In ds007420 motion runs, a sample counts as movement if either the instructed
event windows or the gyroscope mask mark it. Quiet samples must be farther than
`quiet_margin_sec` from both. The real-motion metrics use these masks. The
amplitude-recovery and detection tests retain the seeded response timing and fit
on samples labeled movement or quiet. A run without a usable gyroscope uses its
event markers. The ds005929 and natural-motion tests use the same inputs and
scoring as v6.

The evaluation report gives the seconds and whole runs removed from the simulated
backgrounds for each dataset, including how many lacked a usable gyroscope.
It also gives the movement seconds added by the gyroscope for each ds007420
motion run and in total. Compare uses the v6 columns with sensor-checked labels
for the affected parts.

V7 input IDs use relative paths within each raw dataset and hashes of the file
contents. Copies of the same inputs and benchmark code can be compared across
machines even when their repository locations and file timestamps differ.

## Outputs

- `data/processed/hbo/<dataset-dir-name>-<preprocessing-id>.npz` contains
  aligned HbO and HbR runs with channel labels and wavelengths. The ID is a
  stable hash of the background preprocessing
  settings, including the target rate. Versions with the same settings
  share this cache. The two-dataset versions share separate
  `<dataset>-ragged-<preprocessing-id>.npz` caches with each run's own time grid.
- `data/processed/artifact_banks/ds007420-<bank-id>.npz` contains concatenated
  motion segments, sample offsets, movement window lengths, and the subject, run,
  event index, and channel for each segment. Both real-artifact versions share
  caches for matching subjects, source files, preprocessing, and selection
  settings. Their `preparation.json` includes total and per-subject counts of
  source events, retained events, and retained segments. Checkpoints record the
  subjects contributing segments to each bank.
- `data/processed/<version>/training_pairs.npz` contains the clean and noisy
  matrices, boolean artifact event masks, and subject, run, and channel
  numbers for each row. Sequence versions save `background.npz` with the
  preprocessed resting HbO and HbR rows and their dataset, subject, run,
  channel labels, and wavelengths. The two-dataset versions store concatenated
  rows with sample offsets and the common rate. Use `RaggedBackground.crop_run`
  to slice all channels of a run over the same sample interval.
  `data_split.npz` records the training, validation, and test
  subjects and row indices, grouped by dataset for the new versions.
- `data/processed/<benchmark>/` caches the simulated benchmark by settings
  and raw resting files. Under `data/processed/<version>/`,
  `denoised_benchmark.npz` contains the simulated inputs, targets, events, HRF
  design, and predictions. `denoised_benchmark_motion.npz` stores subject and
  run numbers and the real-motion plot inputs and predictions under `run_0_*`,
  `run_1_*`, and so on. In both archives, HbO rows are signals or channels and
  columns are time samples. The second benchmark writes
  `denoised_benchmark_v2.npz` with simulated rows grouped by run and
  `denoised_motion_benchmark_v2.npz` with motion predictions. V3 uses the
  corresponding `benchmark_v3` filenames and includes the HbR inputs and
  simulated targets, plus corrected HbR when the method provides it.
  V4 adds the injected designs and their predictions to
  `denoised_motion_benchmark_v4.npz` under `run_<N>_injection_<D>_*`.
  The stored regressors and amplitudes reconstruct the injected signals on
  the saved preprocessed inputs.
  V5 also saves positive and negative detection t-statistics, signed so higher
  values indicate a response, under `run_<N>_detection_<D>_*` in
  `denoised_motion_benchmark_v5.npz`. The run and design indices are zero-based.
  V6 saves the natural-motion runs in `denoised_natural_motion_benchmark_v6.npz`.
  The archive includes task labels, `run_<N>_imu_movement` and
  `run_<N>_imu_quiet` masks, and the response designs, predictions, and
  detection t-statistics.
- `results/<version>/` contains `preparation.json`, `evaluation_<benchmark>.json`,
  `example_denoising_<benchmark>.png`, and `example_real_motion_<benchmark>.png`.
  Fixed-pair preparation also saves `example_simulated_run.png`. Versions that
  train their own weights save `model.pt`, `training.json`, and `loss_curve.png`.
  Learned checkpoints store
  weights, model settings, sampling rate, and training subjects. The original
  LSTM also stores its window size and training-set normalization. Sequence
  checkpoints store the crop length and scale. Every JSON report includes the version,
  family, benchmark name, version settings, Git HEAD, and working-tree dirty
  status. Git fields are null when unavailable.
- `results/<version>/denoised/<stem>_denoised.npz` stores `time` in seconds
  from the recording's first sample, `channel_labels`, `preprocessed_hbo`,
  `denoised_hbo`, and `sampling_rate_hz`. Both HbO arrays are in M·mm with
  shape (time, channel). Methods that return HbR also save `preprocessed_hbr`
  and `denoised_hbr` in the same units and layout. The matching PNG overlays
  the channel with the largest RMS change. Recordings in one invocation need distinct file stems.
  Use `--output-dir` to write both files elsewhere.

## Adding a version

Add a named entry to the family's `VERSIONS` tuple in
`src/methods/<family>/versions.py` and set its frozen settings. Keep published
version settings intact and increment the development-order number when
introducing a change. `src/benchmark/settings.py` defines the shared inputs,
subjects, and scoring settings.

An inference-only variant can set `checkpoint_source` to the version whose
weights it uses. Give it matching preparation settings so its evaluation
split agrees with the checkpoint.

For a new family, implement the `Version` and `Denoiser` interfaces in
`src/methods/base.py`. The loaded denoiser takes rows of HbO in M·mm and a
sampling rate and returns an array of the same shape. V3 and the `denoise`
stage call `denoise_run(hbo, hbr, channel_labels, sampling_rate_hz)` with both
M·mm arrays in (channels, samples) order. It returns a pair containing corrected
HbO and either corrected HbR or `None`. Methods that need the two recording
wavelengths receive them through the `wavelengths` keyword. The default path
calls `denoise` on the HbO rows. V1 and v2 call `denoise` directly for methods
that support HbO-only evaluation. Learned versions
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
    datasets/          BIDS discovery, rest and event rules, and SNIRF quirks
    methods/           Registry, family versions, and correction implementations
    pipelines/         Stages shared by all methods
    preprocessing/     SNIRF conversion, time alignment, and HbO cache
    simulation/        Canonical HRF, artifacts, and training pairs
    training/          Subject splits, scaling, fixed windows, sequence crops, and device selection
    evaluation/        Whole-signal inference and held-out metrics
    visualization/     Preparation, loss, and denoising plots
tests/                 Synthetic fixtures and pipeline tests
```
