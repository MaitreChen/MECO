<div align="center">
  <img src="figures/meco_logo.png" alt="MECO" width="150" />
</div>

# MECO: A Multimodal Dataset and Benchmark for Emotion and Cognitive Status Understanding in Older Adults

**MECO V2.0** · `v2` · [arXiv v2](https://arxiv.org/abs/2604.03050v2) · [简体中文](README.zh-CN.md) · [🤗 Hugging Face](https://huggingface.co/datasets/MiaoMicat/MECO) · [Project page](https://maitrechen.github.io/meco-page/) · [Original MECO V1.0](https://github.com/MaitreChen/MECO/tree/main)

[Tasks](#-tasks) · [Installation](#-installation) · [Data access](#-data-access) · [Dataset structure](#-dataset-structure) · [Experiments](#-experiments) · [Evaluation](#-evaluation) · [Citation](#-citation)

## 📣 Introduction

**MECO** is a multimodal dataset and benchmark for studying emotion and cognitive status in older adults. The V2.0 benchmarks use video, electroencephalography (EEG), and electrocardiography (ECG) from 42 participants. The dataset spans 126 sessions and 733 recorded trials, yielding 30,592 non-overlapping four-second windows.

## ✨ What's new in V2.0

- **Labels and data quality.** We corrected errors in the self-report labels. For multimodal fusion, we excluded 2,019 all-black video windows and 69 additional windows with all-zero facial action units (AUs). The common set retains 28,504 windows from 725 trials.
- **Task definitions.** We use participants’ self-reports to define three sentiment classes and five emotion classes. We also evaluate valence and arousal as binary tasks. The stimulus category describes the eliciting condition.
- **Experiments.** We expanded the unimodal baselines and added cross-participant domain adaptation, multimodal fusion, joint learning, and directional transfer between emotion and cognitive status tasks.

See the [V2.0 release notes](RELEASE_NOTES.md#en) for details on window selection and evaluation protocols.

## 🎯 Tasks

| Task | Prediction target | Metrics |
| --- | --- | --- |
| Sentiment (`sentiment`) | Negative (anger, sadness, tension), neutral (neutrality, boredom), positive (happiness) | UAR |
| Emotion (`emotion`) | Anger, sadness, tension, neutral (including boredom), happiness | UAR |
| Valence (`valence`) | Low (1–5) or high (6–9) | ACC |
| Arousal (`arousal`) | Low (1–5) or high (6–9) | ACC |
| Cognitive status classification | MMSE ≤ 26 (15 participants, positive class) or MMSE > 26 (27 participants) | UAR |
| MMSE score regression | Original Mini-Mental State Examination (MMSE) score | MAE |

## 🔧 Installation

Use a fresh **Python 3.9** environment. The reference environment uses Python 3.9.20, PyTorch 1.13.0, and scikit-learn 1.5.2. The examples run on CPU. The tests use synthetic data and require no dataset access.

```bash
git clone --branch v2 https://github.com/MaitreChen/MECO.git MECO-v2
cd MECO-v2
python -m pip install -r requirements.txt
python -m pip install -e .
python -m unittest discover -s tests
python -m meco --help
```

## 🔐 Data access

[Download MECO-V2.0.zip from Hugging Face](https://huggingface.co/datasets/MiaoMicat/MECO/resolve/main/MECO-V2.0.zip?download=true) (7.90 GB). The encrypted archive is publicly downloadable without prior approval. To request the **MECO V2.0** extraction password, use your institutional email and follow the [application instructions](https://maitrechen.github.io/meco-page/#data-access). We will email you the password upon approval.

The table lists the modules each command reads. The V1.0 downloads use different features and splits. The repository contains no participant data or model weights. See [models and tools](docs/models.md) for third-party resources.

| Command | Required V2.0 packages |
| --- | --- |
| `probe` | `core.zip` and the selected features (`video_sequences.zip` for OpenFace, `physio_handcrafted.zip` for handcrafted EEG or ECG, or the corresponding encoder package) |
| `adapt` / `score` | `uda_inputs.zip` for training and `uda_evaluation.zip` for scoring |
| `fusion` | `core.zip`, `fusion.zip` |
| `cognition` | `core.zip`, `cognition.zip`, plus `demographics.zip` when using `--demo` |
| `joint` / `transfer` | `core.zip`, `joint.zip`, `cognition.zip` |

## 📂 Dataset structure

Extract the outer archive into `data/` so that `core.zip` is at `data/packages/core.zip`. The CLI reads the inner ZIP files directly. Pass the directory containing `packages/` to `--data`. The tree shows a selection of the 22 modules in the full dataset.

```text
data/
└── packages/
    ├── core.zip
    ├── video_sequences.zip
    ├── physio_handcrafted.zip
    ├── physio_sequences.zip
    ├── ...
    ├── uda_inputs.zip
    ├── uda_evaluation.zip
    ├── fusion.zip
    ├── cognition.zip
    ├── demographics.zip
    └── joint.zip
```

### 🗂️ Inside `core.zip`

Each row in `samples.csv` represents a four-second window. Use `sample_id` to match it to the quality flags in `masks.csv`, self-reported emotion labels in `emotion.csv`, and train, validation, or test assignments in `roles.csv`. Cognitive status labels and MMSE scores are in `cognition.zip` and use `subject_id`.

```text
core.zip
├── metadata/
│   ├── participants.csv
│   ├── trials.csv
│   ├── samples.csv
│   └── masks.csv
├── labels/
│   └── emotion.csv
└── splits/
    └── roles.csv
```

### 💓 Inside `physio_handcrafted.zip`

The quick check uses the EEG features in `p3/shared.npz`. Under P1, each participant has a separate file. Under P3, all five folds share the same EEG features, while ECG features are stored per fold. The split assignments still vary by fold for both modalities.

```text
physio_handcrafted.zip
└── features/
    ├── eeg/handcrafted/
    │   ├── p1/
    │   │   ├── S1.npz
    │   │   ├── ...
    │   │   └── S42.npz
    │   └── p3/
    │       └── shared.npz
    └── ecg/handcrafted/
        ├── p1/
        │   ├── S1.npz
        │   ├── ...
        │   └── S42.npz
        └── p3/
            ├── fold1.npz
            ├── ...
            └── fold5.npz
```

Each NPZ file in this module contains `sample_id` and a feature matrix `x` with 96 columns for EEG or 2 for ECG. When writing a custom loader, match rows by ID and apply the quality flags for the selected modality. The benchmark commands handle sample selection and alignment.

To work with extracted files instead, unpack the required modules together into a separate directory without a `packages/` subdirectory and pass that directory to `--data`.

## 🚀 Quick check

With `core.zip` and `physio_handcrafted.zip`, run a single fold to check data loading, training, and evaluation.

```bash
python -m meco probe --data data --unit fold1 --feature eeg/handcrafted --task sentiment --smoke --out runs/check
```

Look for `Completed fold1` and `runs/check/run.json`. For a short test of a neural model below, replace `--unit all` with `--unit fold1 --smoke`. Omit `--smoke` for benchmark results. The `score` command uses the settings from `adapt`.

## 🧪 Experiments

**P3** (default) uses five participant-independent folds. Use `--unit all` for all folds or `--unit fold1` for a single fold. For **P1** (within-participant temporal splits), replace `--unit all` with `--protocol p1 --unit S1` in a `probe` or `fusion` command to evaluate participant S1. Choose a new `--out` directory for each run.

### 📡 1. Unimodal emotion prediction and domain adaptation

Train a linear classifier on fixed video, EEG, or ECG features. To switch tasks, set `--task` to `sentiment`, `emotion`, `valence`, or `arousal`. Run `python -m meco probe --help` to list all available features.

```bash
python -m meco probe --data data --unit all --feature video/openface_stats_301 --task sentiment --out runs/video
python -m meco probe --data data --unit all --feature eeg/handcrafted --task sentiment --out runs/eeg
python -m meco probe --data data --unit all --feature ecg/handcrafted --task sentiment --out runs/ecg
```

For unsupervised domain adaptation, train with unlabeled target data and score the predictions separately. Available methods are `Source-only`, `DANN`, `JAN`, and `UDDA`.

```bash
python -m meco adapt --data data --unit all --stream EEG --family DL --method JAN --task sentiment --seed 0 --out runs/jan
python -m meco score --data data --run runs/jan --out runs/jan_score
```

### 🔗 2. Multimodal fusion

Compare early linear fusion, MISA, and MulT on video and EEG. Set `--streams` to `VE`, `VC`, `EC`, or `VEC`, where V denotes video, E denotes EEG, and C denotes ECG. MulT and MFN require three consecutive windows within the same trial and split.

```bash
python -m meco fusion --data data --unit all --streams VE --task sentiment --method early_linear --out runs/ve
python -m meco fusion --data data --unit all --streams VE --task sentiment --method misa --seed 0 --out runs/misa
python -m meco fusion --data data --unit all --streams VE --task sentiment --method mult --seed 0 --out runs/mult
```

### 🧠 3. Cognitive status benchmark

Each run evaluates both cognitive status classification and MMSE score regression. Compare recordings alone, demographics alone, and recordings with years of education. The default `fixed` regime uses predefined regularization strengths. The `--regime compact` option selects them on the validation participants.

```bash
python -m meco cognition --data data --unit all --streams VEC --out runs/vec
python -m meco cognition --data data --unit all --streams none --demo age sex education --out runs/demo
python -m meco cognition --data data --unit all --streams VEC --demo education --out runs/vec_education
```

### 🔄 4. Joint learning and directional transfer

The first command trains a shared model on all six tasks. The second tests whether emotion recognition improves cognitive status classification. Repeat each experiment with seeds 0, 1, and 2, using a separate output directory for each seed.

```bash
python -m meco joint --data data --unit all --method full --seed 0 --out runs/joint_0
python -m meco transfer --data data --unit all --method ER_to_CR_real --seed 0 --out runs/transfer_0
```

## 📊 Evaluation

Each run writes a summary to `run.json` and metrics to `metrics.json` in each fold or participant directory. UAR (unweighted average recall) and ACC (accuracy) are reported as fractions. MAE (mean absolute error) is measured in MMSE points.

- **Emotion prediction.** Each participant has equal weight. For `probe`, `score`, and `fusion`, read `summary["subjects.uar"]["mean"]` for sentiment and emotion, or `summary["subjects.acc"]["mean"]` for valence and arousal.
- **Cognitive status benchmark.** Average the five fold scores. Use `summary["metrics.uar"]["mean"]` for cognitive status classification and `summary["metrics.mae"]["mean"]` for MMSE score regression.
- **Joint learning and transfer.** For each seed, `pooled_cognition` reports UAR or MAE for the requested tasks after pooling held-out predictions across folds. Average each metric across seeds.

## 📝 Citation

**MECO V2.0** · *MECO: A Multimodal Dataset and Benchmark for Emotion and Cognitive Status Understanding in Older Adults*

If you use the dataset or benchmarks from this branch, please specify **MECO V2.0** and cite the following preprint.

```bibtex
@article{chen2026meco,
  title = {{MECO}: A Multimodal Dataset and Benchmark for Emotion and Cognitive Status Understanding in Older Adults},
  author = {Chen, Hongbin and Zong, Yuan and Li, Jie and Wang, Wei and Liu, Xiaofeng and Song, Siyang and Gu, Xiao and Liu, Chengyu and Li, Jianqing and Xiang, Wentao},
  journal = {arXiv preprint arXiv:2604.03050},
  year = {2026},
  doi = {10.48550/arXiv.2604.03050},
  url = {https://arxiv.org/abs/2604.03050v2}
}
```

## 📜 License

The [software license](LICENSE) permits non-commercial academic research only. Data, features, and third-party weights require separate permissions.

## 🙏 Acknowledgements

We thank [CARE Lab](https://emolab-ai.github.io/) for the guidance, support, and resources that helped us develop the MECO dataset and benchmarks.
