# Reference results · 参考结果

[English guide](../README.md) · [中文说明](../README.zh-CN.md)

The tables compare reference runs with results reproduced using MECO V2.0. The CLI reports UAR and ACC as fractions. Multiply them by 100 for percentages. MAE is in MMSE points.

下表对比参考结果和使用 MECO V2.0 复现的结果。命令行输出的 UAR 和 ACC 为小数比例，乘以 100 后可与表中百分数比较。MAE 的单位为 MMSE 分值。

| Benchmark / 基准 | Experiment / 实验 | Reference / 参考值 | Reproduced / 复现值 |
| --- | --- | ---: | ---: |
| Unimodal / 单模态 | P3 ECG handcrafted · sentiment UAR (%) | 33.33 | 33.33 |
| Unimodal / 单模态 | P3 ECG handcrafted · emotion UAR (%) | 20.49 | 20.49 |
| Unimodal / 单模态 | P3 ECG handcrafted · valence ACC (%) | 71.28 | 71.28 |
| Unimodal / 单模态 | P3 ECG handcrafted · arousal ACC (%) | 48.00 | 48.00 |
| Fusion / 融合 | P3 VE early linear · sentiment UAR (%) | 39.1874 | 39.1874 |
| Fusion / 融合 | P3 VC early linear · sentiment UAR (%) | 40.0937 | 40.0937 |
| Fusion / 融合 | P3 EC early linear · sentiment UAR (%) | 33.1197 | 33.1197 |
| Fusion / 融合 | P3 VEC early linear · sentiment UAR (%) | 39.7699 | 39.7699 |
| Cognitive status / 认知实验 | VEC fixed · cognitive status classification UAR (%) | 73.67 | 73.67 |
| Cognitive status / 认知实验 | VEC fixed · MMSE MAE | 2.8929 | 2.8929 |
| Joint learning / 联合学习 | full · sentiment / emotion UAR (%) | 34.272 / 19.875 | 34.231 / 19.847 |
| Joint learning / 联合学习 | full · valence / arousal ACC (%) | 53.448 / 50.193 | 53.484 / 50.128 |
| Joint learning / 联合学习 | full · cognitive status classification UAR (%) | 54.321 | 54.321 |
| Joint learning / 联合学习 | full · MMSE MAE | 3.03971 | 3.04030 |
| Transfer / 迁移 | ER_to_CR_real · cognitive status classification UAR (%) | 48.89 | 48.89 |

The unimodal and fusion results use all five P3 folds. For feature extraction and initialization settings, see the documentation accompanying the feature packages. The cognitive status benchmark averages the five fold scores. Joint learning and transfer use seeds 0, 1, and 2. For each seed, pool cognitive status predictions across the five test folds before computing metrics, then average the three seed results. The cause of the small differences in the shared model results remains undetermined.

单模态和融合实验使用 P3 全部五折。特征提取与初始化设置见配套特征包中的说明。认知实验取五折指标的平均值。联合学习与方向迁移使用种子 0、1、2。每个种子内先汇集五折测试受试者的认知预测并计算指标，再对三个种子的结果取平均。共享模型结果存在少量差异，原因尚未确定。

## Domain adaptation and fusion · 域适应与多模态融合

Each row reports P3 sentiment classification with seed 0 across all five folds. UAR is the mean ± sample standard deviation across 42 equally weighted participants. Δ is the reproduced mean minus the reference mean in percentage points. Runs used CPU training with validation and early stopping. Fusion compared two learning rates per fold. MulT requires three consecutive windows, which reduces the number of eligible predictions.

各行均为 P3 情感三分类、种子 0、全部五折的结果。UAR 为 42 名受试者等权计算的均值 ± 样本标准差。Δ 表示复现均值减去参考均值，单位为百分点。训练使用 CPU，按验证结果早停。融合实验在每折比较两个学习率。MulT 需要连续三个窗口，因此可评估的窗口较少。

| Method / 方法 | Input / 输入 | Windows / 测试窗口 | Epochs / 轮数 | Reference UAR (%) | Reproduced UAR ± SD (%) | Δ (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DANN | EEG · DL | 30,592 | 157–192 | 33.4883 | 33.9905 ± 6.0292 | +0.5022 |
| JAN | EEG · DL | 30,592 | 160–206 | 33.8691 | 34.8679 ± 5.4595 | +0.9987 |
| UDDA | EEG · DL | 30,592 | 60 | 33.2179 | 33.5825 ± 6.2237 | +0.3645 |
| MISA | VE | 28,504 | 9–18 | 39.4685 | 39.4260 ± 8.1360 | -0.0425 |
| MulT | VE | 26,474 | 9–18 | 41.0285 | 40.1965 ± 8.7945 | -0.8320 |

The reference and reproduced runs used the same participants and window counts. Recomputing scores from saved predictions confirmed the reproduced values. The cause of the differences is unresolved. See the [experiment commands](../README.md#experiments) to run these settings.

参考实验与复现实验的受试者和窗口数一致。用保存的预测重新计算，结果与复现值一致。两组结果的差异原因仍未确定。运行方式见[实验指令](../README.zh-CN.md#实验指令)。
