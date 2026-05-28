# EEGOOD

EEGOOD is an EEG out-of-distribution detection toolkit for asynchronous motor imagery brain-computer interfaces. It follows the framework in the paper **"Temporal Out-of-Distribution Detection for Asynchronous Motor Imagery Brain-Computer Interfaces"**: continuous EEG is processed with overlapping sliding windows, a first-stage rest/task gate suppresses non-control windows, and a second-stage motor-imagery classifier performs ID classification together with OOD rejection.

## Core Idea

Online MI-BCI control is treated as a hierarchical decision problem:

1. **No Action**: the current EEG window is resting state.
2. **ID Control**: the window is task-related and belongs to a predefined motor-imagery class.
3. **Reject**: the window is task-related but belongs to an OOD motor-imagery state outside the predefined control set.

This is different from a closed-set MI classifier, which would force every task-state window into one of the known classes.

## Pipeline

The implemented pipeline is:

1. Load subject-level EEG runs from a supported dataset.
2. Filter EEG signals and build sample-level labels for rest, ID MI, OOD MI, and ignored transition/artifact segments.
3. Segment continuous EEG into 2-second sliding windows with a 0.125-second update interval by default.
4. Train **Stage I**, an EEGNet rest/task gate.
5. Train **Stage II**, an ID motor-imagery classifier.
6. Fit post-hoc OOD scoring methods on ID training windows.
7. Evaluate window-level and event-level OOD detection on the test stream.

The main implementation is split across:

- `config.py`: default experiment hyperparameters and paths.
- `pipeline.py`: sliding-window construction, stage data collection, and batched prediction.
- `models.py`: window standardization, model construction, and training loop.
- `metrics.py`: AUROC, FPR95, alarm event generation, and event matching.
- Dataset loaders: `bnci2014001.py`, `zhou2016.py`, `weibo2014.py`, `schirrmeister2017.py`.
- Backbones: `classifiers/eegnet.py`, `classifiers/shallowconvnet.py`, `classifiers/deepcnn.py`, `classifiers/conformer.py`, `classifiers/deformer.py`.

OOD methods are implemented in the repository-level `method/` package, including MSP, ODIN, EBO, MaxLogit, OpenMax, G-OpenMax, GradNorm, DICE, ReAct, VIM, GRAM, temperature scaling, temporal variants, and augmentation/time-history wrappers.

## Relation to the Paper

The paper proposes a two-stage asynchronous MI-BCI framework:

- **Stage I: Rest/Task Gating**  
  An EEGNet binary classifier decides whether a sliding EEG window should enter the control pipeline. Rest windows produce `No Action`.

- **Stage II: ID Classification and OOD Rejection**  
  A second EEGNet model classifies ID motor-imagery classes and exposes logits/features for OOD scoring. If the OOD score exceeds a threshold, the system outputs `Reject`; otherwise it emits the predicted ID class.

- **Temporal OOD Scoring**  
  The paper's TempDens score combines output energy, feature density, and temporal consistency. This codebase contains temporal OOD implementations in `method/temporal.py`, including `TempDens` and `TempGRAM`, and the run scripts compare them with classical post-hoc OOD baselines.

## Supported Datasets

The current loaders cover several motor-imagery EEG datasets:

| Dataset | Loader | ID Classes | OOD Classes |
| --- | --- | --- | --- |
| BNCI2014001 / BCI Competition IV 2a | `bnci2014001.py` | left hand, right hand | feet, tongue |
| Zhou2016 | `zhou2016.py` | left hand, right hand | feet |
| Weibo2014 | `weibo2014.py` | left hand, right hand, hands, feet | compound hand-foot imagery |
| Schirrmeister2017 | `schirrmeister2017.py` | left hand, right hand | feet |

Default parameters in `ExperimentConfig` assume 250 Hz EEG, 2-second windows, 0.125-second step size, batch size 64, 50 epochs for each stage, Adam learning rate `1e-3`, and weight decay `1e-4`.

## Installation

Create an environment with Python and the scientific EEG/deep-learning stack:

```bash
pip install numpy pandas scipy scikit-learn matplotlib tqdm mne moabb torch
```

Install the PyTorch build that matches your CUDA version if GPU training is required.

## Configuration

Edit `config.py` before running experiments:

```python
dataset_root = "/path/to/dataset"
output_root = "/path/to/output"
```

Important options:

- `fs`: sampling rate, default `250`.
- `window_seconds`: sliding-window length, default `2.0`.
- `step_seconds`: update interval, default `0.125`.
- `stable_offset_seconds`: stable MI start offset after cue onset.
- `active_duration_seconds`: task interval length used for labels.
- `k_consecutive`: consecutive OOD hits required to form an alarm event.
- `stage1_epochs`, `stage2_epochs`: training epochs for the two stages.

## Running Experiments

Run scripts are placed in the repository root. Example commands:

```bash
python run_bnci2014001.py --gpu_id 0 --log bnci
python run_zhou2016.py --gpu_id 0 --log zhou
python run_weibo2014.py --gpu_id 0 --log weibo
python run_schirrmeister2017.py --gpu_id 0 --log schirr
```

To generate per-window timeline plots for BNCI2014001:

```bash
python run_bnci2014001.py --gpu_id 0 --log bnci --plot_timeline
```

For rest/task gate benchmarking:

```bash
python run_rest_task_benchmark.py --device cuda:0 --subjects 1 2 3
```

## Outputs

Experiment outputs are written under:

```text
<output_root>/results/
```

Typical files include:

- `<log>_<dataset>_subject_results.csv`: subject-level AUROC/FPR95 tables.
- `<log>_<dataset>_summary.csv`: method-level averaged metrics.
- `<log>_<dataset>_temporal_auroc_matrix.csv`: temporal-method AUROC matrix.
- `<log>_<dataset>_tempgram_ablation_auroc.csv`: TempGRAM ablation results when enabled.
- `<dataset>_details.json`: per-subject method details.
- `checkpoints/`: cached Stage-I and Stage-II model weights.
- `window_timeline/`: optional timeline visualizations.

Main metrics:

- `task_acc`: Stage-I rest/task window accuracy.
- `id_cls_acc`: Stage-II ID classification accuracy on ID windows.
- `id_vs_ood_auroc`: OOD separability between ID and OOD task-state windows.
- `fpr95`: false positive rate when OOD TPR is 95%.
- `event_precision`, `event_recall`, `event_f1`: alarm-event detection quality.
- `mean_latency_sec`: average event detection latency.

## Notes

- `eegood/__init__.py` currently exports the BNCI2014001 loader by default. Dataset-specific run scripts import their own loaders where needed.
- Transition or artifact-contaminated segments are assigned `STATE_IGNORE = -1` and removed from window construction.
- Current scripts are within-subject experiments: each subject is trained and evaluated separately.
- Some temporal methods are available in `method/temporal.py` even if a given run script only enables a subset by default.
