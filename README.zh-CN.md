<div align="center">
  <img src="figures/meco_logo.png" alt="MECO" width="150" />
</div>

# MECO：面向老年人情绪与认知状态理解的多模态数据集与基准

**MECO V2.0** · `v2` · [arXiv v2](https://arxiv.org/abs/2604.03050v2) · [English](README.md) · [🤗 Hugging Face](https://huggingface.co/datasets/MiaoMicat/MECO) · [项目网站](https://maitrechen.github.io/meco-page/) · [返回 MECO V1.0](https://github.com/MaitreChen/MECO/tree/main)

[任务定义](#-任务定义) · [环境安装](#-环境安装) · [数据申请](#-数据申请) · [数据集结构](#-数据集结构) · [实验指令](#-实验指令) · [结果评估](#-结果评估) · [引用](#-引用)

## 📣 简介

**MECO** 是面向老年人情绪与认知状态研究的多模态数据集与基准。V2.0 基准实验使用 42 名老年人的视频、脑电（EEG）和心电（ECG）信号。126 次会话共记录 733 个试次，划分为 30,592 个互不重叠的四秒窗口。

## ✨ V2.0 主要变化

- **标签与数据质量。** 我们修正了部分自评标签错误。多模态融合实验剔除了 2,019 个视频全黑的窗口和另外 69 个面部动作单元（AU）全为零的窗口，最终保留 725 个试次中的 28,504 个共同有效窗口。
- **任务定义。** 我们根据受试者自评重新定义了情感三分类和情绪五分类，并将效价和唤醒度分别作为二分类任务。刺激类别仅表示诱发条件。
- **实验。** 我们扩展了单模态基线，新增跨受试者域适应、多模态融合，以及情绪与认知任务之间的联合学习和方向迁移实验。

窗口筛选规则和评估协议详见 [V2.0 版本说明](RELEASE_NOTES.md#zh-cn)。

## 🎯 任务定义

| 任务 | 预测目标 | 评价指标 |
| --- | --- | --- |
| 情感三分类（`sentiment`） | 负向（愤怒、悲伤、紧张）、中性（中性、无聊）、正向（快乐） | UAR |
| 情绪五分类（`emotion`） | 愤怒、悲伤、紧张、中性（含无聊）、快乐 | UAR |
| 效价（`valence`） | 低（1–5）或高（6–9） | ACC |
| 唤醒度（`arousal`） | 低（1–5）或高（6–9） | ACC |
| 认知状态分类 | MMSE ≤ 26（15 人，阳性类）或 MMSE > 26（27 人） | UAR |
| MMSE 分数回归 | 简易精神状态检查量表（MMSE）原始分数 | MAE |

## 🔧 环境安装

请在独立的 **Python 3.9** 环境中安装。参考环境为 Python 3.9.20、PyTorch 1.13.0 和 scikit-learn 1.5.2。示例默认使用 CPU。单元测试使用合成数据，无需申请数据即可运行。

```bash
git clone --branch v2 https://github.com/MaitreChen/MECO.git MECO-v2
cd MECO-v2
python -m pip install -r requirements.txt
python -m pip install -e .
python -m unittest discover -s tests
python -m meco --help
```

## 🔐 数据申请

无需事先申请即可[从 Hugging Face 下载 MECO-V2.0.zip](https://huggingface.co/datasets/MiaoMicat/MECO/resolve/main/MECO-V2.0.zip?download=true)（7.90 GB）。压缩包已加密。请使用机构邮箱，按[项目网站的申请说明](https://maitrechen.github.io/meco-page/#data-access)申请 **MECO V2.0** 解压密码。审核通过后，团队会通过邮件发送密码。

下表列出各命令读取的模块。V1.0 下载包的特征和划分与本版本不同。仓库不含受试者数据和模型权重。第三方资源见[模型与工具](docs/models.zh-CN.md)。

| 命令 | 所需 V2.0 数据包 |
| --- | --- |
| `probe` | `core.zip` 和所选特征包。OpenFace 使用 `video_sequences.zip`，脑电或心电手工特征使用 `physio_handcrafted.zip`，其他特征使用对应编码器的数据包 |
| `adapt` / `score` | 训练使用 `uda_inputs.zip`，评分使用 `uda_evaluation.zip` |
| `fusion` | `core.zip`、`fusion.zip` |
| `cognition` | `core.zip`、`cognition.zip`，使用 `--demo` 时还需 `demographics.zip` |
| `joint` / `transfer` | `core.zip`、`joint.zip`、`cognition.zip` |

## 📂 数据集结构

将外层压缩包解压到 `data/`，确保 `core.zip` 位于 `data/packages/core.zip`。程序直接读取内部 ZIP 文件，无需逐个解压。`--data` 指向包含 `packages/` 的目录。完整数据集包含 22 个模块，下图列出其中一部分。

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

### 🗂️ `core.zip` 内部结构

`samples.csv` 中的每一行对应一个四秒窗口。按 `sample_id` 可以关联 `masks.csv` 中的质量标记、`emotion.csv` 中的情绪自评标签，以及 `roles.csv` 中的训练集、验证集和测试集划分。认知状态标签和 MMSE 分数存放在 `cognition.zip` 中，按 `subject_id` 关联。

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

### 💓 `physio_handcrafted.zip` 内部结构

快速验证使用 `p3/shared.npz` 中的脑电特征。P1 按受试者分别存储。P3 的五折共用同一份脑电特征，心电特征则按折存储。两种模态的训练集、验证集和测试集均按各折的划分读取。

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

该模块的每个 NPZ 文件均包含 `sample_id` 和特征矩阵 `x`，脑电特征为 96 维，心电特征为 2 维。自行编写加载器时，请按编号对齐数据，并按所用模态的质量标记筛选窗口。基准实验命令已处理样本筛选与对齐。

如需读取解压后的文件，可将所需模块一起解压到一个不含 `packages/` 子目录的独立目录，再将 `--data` 指向该目录。

## 🚀 快速验证

准备好 `core.zip` 和 `physio_handcrafted.zip` 后，用一折数据检查读取、训练和评估流程。

```bash
python -m meco probe --data data --unit fold1 --feature eeg/handcrafted --task sentiment --smoke --out runs/check
```

成功后终端会显示 `Completed fold1`，并生成 `runs/check/run.json`。试跑下方神经网络模型时，可将 `--unit all` 替换为 `--unit fold1 --smoke`。正式评估时请去掉 `--smoke`。`score` 会读取 `adapt` 的运行设置。

## 🧪 实验指令

默认的 **P3** 采用受试者独立五折划分。`--unit all` 运行全部五折，`--unit fold1` 仅运行第一折。**P1** 按受试者分别做时间划分。在 `probe` 或 `fusion` 命令中将 `--unit all` 替换为 `--protocol p1 --unit S1`，即可评估受试者 S1。每次运行请用 `--out` 指定新的输出目录。

### 📡 1. 单模态情绪预测与域适应

分别在固定的视频、脑电或心电特征上训练线性分类器。通过 `--task` 选择 `sentiment`、`emotion`、`valence` 或 `arousal`。运行 `python -m meco probe --help` 可查看全部可选特征。

```bash
python -m meco probe --data data --unit all --feature video/openface_stats_301 --task sentiment --out runs/video
python -m meco probe --data data --unit all --feature eeg/handcrafted --task sentiment --out runs/eeg
python -m meco probe --data data --unit all --feature ecg/handcrafted --task sentiment --out runs/ecg
```

无监督域适应训练使用无标签的目标域数据，训练完成后单独评分。可选方法为 `Source-only`、`DANN`、`JAN` 和 `UDDA`。

```bash
python -m meco adapt --data data --unit all --stream EEG --family DL --method JAN --task sentiment --seed 0 --out runs/jan
python -m meco score --data data --run runs/jan --out runs/jan_score
```

### 🔗 2. 多模态融合

以下示例在视频和脑电上比较早期线性融合、MISA 和 MulT。`--streams` 可选 `VE`、`VC`、`EC` 或 `VEC`，其中 V、E、C 分别代表视频、脑电和心电。MulT 和 MFN 要求三个连续窗口来自同一试次且属于同一数据划分。

```bash
python -m meco fusion --data data --unit all --streams VE --task sentiment --method early_linear --out runs/ve
python -m meco fusion --data data --unit all --streams VE --task sentiment --method misa --seed 0 --out runs/misa
python -m meco fusion --data data --unit all --streams VE --task sentiment --method mult --seed 0 --out runs/mult
```

### 🧠 3. 认知实验

每次运行同时评估认知状态分类和 MMSE 分数回归。以下示例依次使用多模态信号、人口统计信息，以及多模态信号与受教育年限的组合。默认的 `fixed` 使用预设正则化强度，可通过 `--regime compact` 在验证集上选择正则化强度。

```bash
python -m meco cognition --data data --unit all --streams VEC --out runs/vec
python -m meco cognition --data data --unit all --streams none --demo age sex education --out runs/demo
python -m meco cognition --data data --unit all --streams VEC --demo education --out runs/vec_education
```

### 🔄 4. 联合学习与方向迁移

第一条命令用共享模型联合训练六个任务，第二条检验情绪识别能否提升认知状态分类性能。每项实验分别使用随机种子 0、1、2 运行，每个种子使用独立的输出目录。

```bash
python -m meco joint --data data --unit all --method full --seed 0 --out runs/joint_0
python -m meco transfer --data data --unit all --method ER_to_CR_real --seed 0 --out runs/transfer_0
```

## 📊 结果评估

每次运行在 `run.json` 中保存汇总结果，并在各折或各受试者目录下的 `metrics.json` 中保存指标。UAR（未加权平均召回率）和 ACC（准确率）以小数比例表示，MAE（平均绝对误差）以 MMSE 分值为单位。

- **情绪预测。** 各受试者等权。在 `probe`、`score` 和 `fusion` 的结果中，情感三分类和情绪五分类查看 `summary["subjects.uar"]["mean"]`，效价和唤醒度二分类查看 `summary["subjects.acc"]["mean"]`。
- **认知实验。** 对五折指标取平均。认知状态分类查看 `summary["metrics.uar"]["mean"]`，MMSE 分数回归查看 `summary["metrics.mae"]["mean"]`。
- **联合学习与方向迁移。** 每个随机种子内汇集各折测试受试者的认知预测，`pooled_cognition` 按所选任务给出 UAR 或 MAE。再对各个种子的同一指标取平均。

## 📝 引用

**MECO V2.0** · *MECO: A Multimodal Dataset and Benchmark for Emotion and Cognitive Status Understanding in Older Adults*

如果您使用了本分支的数据集或基准实验，请注明 **MECO V2.0**，并引用以下预印本。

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

## 📜 软件许可

[软件许可](LICENSE)仅允许非商业学术研究。数据、特征和第三方权重需另行获得授权。

## 🙏 致谢

感谢 [CARE Lab](https://emolab-ai.github.io/) 在 MECO 数据集建设和基准实验设计过程中提供的指导、支持与资源。
