# MVTec AD PatchCore 工业异常检测实验

本项目用于完成“基于 MVTec AD 数据集与 PatchCore 算法的工业产品异常检测研究”。代码不调用 Anomalib 的异常检测接口，而是基于 PyTorch 自实现 PatchCore 核心流程：数据预处理、预训练 WideResNet-50 深度特征提取、Memory Bank 构建、kNN 异常评分、热力图生成、指标计算与结果可视化。

## 目录结构

```text
data/MVTecAD/
  bottle/
  capsule/
  hazelnut/
scripts/
  custom_patchcore.py       # 自实现 PatchCore 核心代码
  profile_mvtec.py          # 数据集样本统计
  run_full_experiment.py    # 一键运行完整实验
  summarize_results.py      # 汇总指标并绘图
results/
```

## 环境安装

```bash
conda create -n anomalib python=3.10 -y
conda activate anomalib
pip install -r requirements.txt
```

如果服务器访问 Hugging Face 慢，可在运行前设置：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

## 数据集要求

数据目录需要保持 MVTec AD 原始结构：

```text
data/MVTecAD/bottle/train/good
data/MVTecAD/bottle/test
data/MVTecAD/bottle/ground_truth
```

`capsule`、`hazelnut` 同理。

## 运行完整实验

```bash
python scripts/run_full_experiment.py \
  --data-root data/MVTecAD \
  --categories bottle capsule hazelnut \
  --output-dir results/custom_patchcore \
  --sampling-ratios 0.1 \
  --num-neighbors 9 \
  --neighbor-aggregation min \
  --image-score-pooling topk_mean \
  --threshold-quantile 0.97
```

更高精度但更慢的运行方式：

```bash
python scripts/run_full_experiment.py \
  --data-root data/MVTecAD \
  --categories bottle capsule hazelnut \
  --output-dir results/custom_patchcore_strong \
  --sampling-ratios 0.3 \
  --num-neighbors 9 \
  --neighbor-aggregation min \
  --image-score-pooling topk_mean \
  --image-score-topk-ratio 0.01 \
  --threshold-quantile 0.97
```

运行采样比例消融实验：

```bash
python scripts/run_full_experiment.py \
  --data-root data/MVTecAD \
  --categories bottle capsule hazelnut \
  --output-dir results/ablation_sampling \
  --sampling-ratios 0.1 0.3 0.5 \
  --num-neighbors 9
```

## 单独运行某一类

```bash
python scripts/custom_patchcore.py \
  --phase train_test \
  --data-root data/MVTecAD \
  --category bottle \
  --output-dir results/custom_patchcore \
  --sampling-ratio 0.1 \
  --num-neighbors 9 \
  --neighbor-aggregation min \
  --image-score-pooling topk_mean \
  --threshold-quantile 0.97
```

## 输出文件

每个类别会生成：

```text
custom_patchcore_memory_bank.pt       # 正常样本特征库
custom_patchcore_config.json          # 实验参数
custom_patchcore_metrics.json         # AUROC/F1 指标
custom_patchcore_predictions.csv      # 每张测试图异常分数
custom_predictions/                   # 原图、Gt Mask、异常热力图、Pred Mask
```

汇总输出：

```text
summary_metrics.csv
summary_metrics.png
data_profile.csv
```

## 报告表述建议

PatchCore 的训练阶段不是反向传播更新分类器，而是利用预训练 WideResNet-50 提取正常图像的 patch 深度特征，并构建正常样本 Memory Bank。测试阶段通过计算测试图像 patch 特征与 Memory Bank 的 k 近邻距离生成异常分数和异常热力图，因此属于基于深度神经网络特征的无监督工业异常检测方法。
