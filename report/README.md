# CSC413 报告工作目录

这里汇总网球逐分预测报告的源文件和实验记录。当前英文清稿参考 NeurIPS 2026 版式，正文 8 页，参考文献 1 页。

## 当前英文清稿

- [摘要和正文纯文本](final/tennis-point-prediction.txt)
- [Overleaf 上传包](final/tennis-point-prediction-overleaf.zip) · [LaTeX 主文件](final/latex/main.tex)
- [已编译 PDF](output/pdf/tennis-point-prediction.pdf)

## 稿件和预览

- [现有 LaTeX 主稿](proposal-source/neurips_2026.tex)及四个依赖，复制自有验证记录的 [proposal 交付目录](../tennis_research/Formatting_Instructions_For_NeurIPS_2026__3_/README.txt)。旧稿里的数据规模和实验计划需要以最新项目记录核对。
- [现有 proposal 的编译预览](output/pdf/proposal-preview.pdf)。
- 修订时编辑 [正文 LaTeX](editable/body.tex)，使用 [编译入口](editable/main.tex)。[仅正文 PDF](output/pdf/proposal-body.pdf) 保留现有稿件的前 6 页，供对照阅读。

## 实验材料

| 内容 | 文件 |
| --- | --- |
| 实验设置、结果和适用范围 | [正式项目交接记录](../../CSC413-Project/TEAM_EXPERIMENT_HANDOFF.md) · [敏感性实验说明](evidence/SENSITIVITY_RESULTS.md) |
| 数据来源、预处理与时间拆分 | [正式仓库说明](../../CSC413-Project/README.md) · [外部数据重建摘要](evidence/external-slams/external_summary.json) |
| 原验证集、模型和超参数 | [训练设置](../../CSC413-Project/MODAL_EXPERIMENT.md) · [各 seed 原结果](evidence/validation-grid.json) · [真实验证配对比较](evidence/robust-20261204b/val/robustness.csv) |
| 逐分顺序、训练数据量及球员先验 | [独立性检验](evidence/point-independence-3030.json) · [学习曲线图](evidence/learning-curve.png) · [学习曲线数值](evidence/learning-curve-metrics.json) · [先验比较](evidence/player-prior-ablation.json) |
| 合成对照 | [三个 seed 的逐项结果](evidence/sim-20261204b/summary.csv) · [种子均值](evidence/sim-20261204b/summary_seed_mean.csv) · [模拟效果图](evidence/sim-20261204b/simulation_effects.pdf) · [生成器校准参数](evidence/sim-20261204b/calibration.json) |
| 后续大满贯 | [外部配对比较](evidence/robust-20261204c/external/robustness.csv) · [完整分组结果](evidence/robust-20261204c/external/robustness.json) |
| README 的两个真实预测样例 | [样例及逐 seed 概率](evidence/readme-test-examples.json) |

原档案验证、后续大满贯和合成数据在记录中各有对应的分组。原档案测试样例已经核对，全量测试结果尚未记录。
