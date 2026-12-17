# MECO V2.0

[English guide](README.md) · [中文说明](README.zh-CN.md) · [Reference results / 参考结果](docs/reproduction.md)

## Changes from V1.0

- **Labels.** The corrected self-reports yield 15,167 negative, 8,978 neutral, and 6,447 positive windows. Both sentiment and emotion classification group boredom with neutrality. Use `self_report` for the reported emotion and `stimulus` for the eliciting condition.
- **Window selection.** Use modality-specific masks for unimodal experiments and `common_keep` for fusion. Retaining valid windows in partially usable trials gives 28,504 shared windows out of 30,592. Align features by `sample_id`.
- **Tasks.** The [task definitions](README.md#tasks) cover four emotion tasks, cognitive status classification, and MMSE score regression. The default P3 protocol holds out participants across five folds. P1 uses chronological splits within each participant.
- **Experiments.** The [examples](README.md#experiments) cover unimodal baselines, domain adaptation, fusion, cognitive status prediction, joint learning, and directional transfer.

Extract the V2.0 archive into a separate directory and keep the ZIP files inside `packages/` intact. To reproduce V1.0 experiments, use the [main branch](https://github.com/MaitreChen/MECO/tree/main) and its matching features.

## 相比 V1.0 的变化

- **标签。** 修正自评标签后，负向、中性和正向分别有 15,167、8,978 和 6,447 个窗口。情感三分类与情绪五分类均将无聊并入中性。`self_report` 记录受试者自评，`stimulus` 记录诱发条件。
- **窗口筛选。** 单模态实验使用各模态的有效性掩码，融合实验使用 `common_keep`。部分可用的试次保留其中的有效窗口，最终从 30,592 个窗口中得到 28,504 个共同有效窗口。请按 `sample_id` 对齐特征。
- **任务。** [任务定义](README.zh-CN.md#任务定义)包括四项情绪任务、认知状态分类和 MMSE 分数回归。默认的 P3 采用受试者独立五折划分，P1 在每名受试者内按时间划分。
- **实验。** [实验指令](README.zh-CN.md#实验指令)涵盖单模态基线、域适应、多模态融合、认知实验、联合学习和方向迁移。

请将 V2.0 外层压缩包解压至独立目录，保留 `packages/` 内的 ZIP 文件，无需逐个解压。复现 V1.0 实验时，请使用 [main 分支](https://github.com/MaitreChen/MECO/tree/main)及其配套特征。
