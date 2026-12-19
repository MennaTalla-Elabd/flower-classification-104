# Flower Classification (104 classes) - Deep Learning Final Project

Alexandria National University - Faculty of Computer and Data Science - Data Science and AI

Image classification of 104 flower types (Petals to the Metal). We compare a custom CNN trained from scratch, three ImageNet-pretrained CNNs (VGG16-BN, ResNet50, GoogLeNet; frozen backbone, then fine-tuning), zero-shot Qwen2-VL-2B-Instruct, and a soft-voting ensemble of the four CNNs.

## Results (untouched test set, 3,712 images)

| Model | Accuracy | Macro F1 | Inference (ms/image) | Invalid outputs |
|---|---|---|---|---|
| Custom CNN (from scratch) | 74.19% | 0.675 | 1.7 | - |
| VGG16-BN (fine-tuned) | 84.21% | 0.816 | 5.6 | - |
| ResNet50 (fine-tuned) | 89.12% | 0.869 | 3.5 | - |
| GoogLeNet (fine-tuned) | 81.68% | 0.780 | 1.2 | - |
| **CNN ensemble (4 models)** | **90.19%** | **0.888** | 12.1 | - |
| Qwen2-VL-2B (zero-shot, class-constrained prompt) | 36.53% | 0.320 | 331.8 | 10.8% |

CNN times are GPU forward passes (batch 64, data loading excluded) on a Kaggle T4; the ensemble time is the sum of its members. Qwen time includes preprocessing and generation. Each configuration was trained once (seed 42), so small differences (such as the ensemble gain) may be within noise.

![Confusion matrix of the ensemble](results/figures/cm_ensemble.png)
![Transfer learning curves](results/figures/curves_transfer.png)

Full methodology, tuning tables, error analysis and limitations are in [`report/Deep_Learning_Final_Report.pdf`](report/Deep_Learning_Final_Report.pdf).

## Repository structure

```
notebooks/flower_classification.ipynb   # data preparation, training, experiments, evaluation, inference
report/Deep_Learning_Final_Report.pdf   # technical report
results/
  experiments.csv                       # all training runs (lr, weight decay, val F1, time)
  test_results.csv                      # final test metrics
  qwen_prompts.json                     # Qwen model id, prompts, validation scores
  logs/                                 # per-epoch train/val loss, accuracy, F1, seconds for every run
  figures/                              # confusion matrices, curves, samples, correct/wrong examples
requirements.txt
```

## Method in short

- **Data:** PNG images (192x192) in `train/<class_id>/` and `test/<class_id>/`, plus `Classes.txt`. The training folder (12,753 images) is split 80/20, stratified, seed 42 (10,202 train / 2,551 validation). The provided test folder is used only for the final evaluation. Images are resized to 224x224 and normalized with ImageNet statistics; augmentation (random resized crop, flip, rotation, colour jitter) is applied only to training data.
- **Custom CNN:** 5 blocks of two Conv-BN-ReLU layers + max pooling, global average pooling, dropout, 104 outputs.
- **VGG16-BN / ResNet50 / GoogLeNet:** new 104-class head. Stage 1 trains only the head; stage 2 also unfreezes the last block (`features[34:]`, `layer4`, `inception5a/5b`) with a 10x smaller learning rate.
- **Training:** AdamW, cosine schedule, batch 64, mixed precision. A checkpoint is saved every epoch and the best one is chosen by validation macro F1. Tuning compares two learning rates (1e-3, 3e-4) and one weight-decay change per CNN.
- **Qwen2-VL:** `Qwen/Qwen2-VL-2B-Instruct`, zero-shot. A basic prompt and a class-constrained prompt are compared on 500 validation images; the constrained one is used on the test set. Invalid answers count as wrong.
- **Ensemble:** average of the softmax probabilities of the four CNNs.

## How to run (Kaggle)

1. Create a Kaggle notebook and import `notebooks/flower_classification.ipynb`.
2. Add the flowers dataset as input (folders `Data/train`, `Data/test` and `Data/Classes.txt`). If its path differs from the one in the data cell, change `ROOT`.
3. Settings: accelerator **GPU T4**, internet **On** (needed to download the pretrained weights and Qwen).
4. Set `FAST = True` for a quick smoke test, then `FAST = False` and use **Save Version -> Save & Run All**. Outputs are written to `/kaggle/working/full/`, plus `report_files.zip` and `project_outputs.zip`.

Reproducibility: fixed seed 42, saved split indices and CSVs, and a fixed class-to-index mapping shared by all models. GPU nondeterminism can still cause small differences between runs.

## Checkpoints

Trained CNN checkpoints are too large for GitHub. Download link: https://drive.google.com/drive/folders/11nWXydEcfaozpZVIAp4SqH4y8RHtSPOU
. No adapter weights were trained for Qwen2-VL (model id above).

## Team

Ziad Bahaa El-Regeily, Tarek Amr Mahmoud Gabr, Mohamed Ahmed El-Mesarea, Mariam Gerges Hakim, MennaTallah Yasser Abdelmoneim, Mahmoud Samy Mahmoud
