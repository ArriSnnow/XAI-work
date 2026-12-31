# Quantitative and Human-Centered Evaluation of Explainable AI Methods

Results, settings and statistical analysis for the paper
**"Quantitative and Human-Centered Evaluation of Explainable AI Methods: A Comparative
Study of Visual Attribution Methods"** by Arridson Biraphath Verneus, Imran Ali,
Syed Humayoon Shah, Naeem Ul Islam and Tze Chi Hsu.

The study compares **Grad-CAM, Layer Integrated Gradients (LayerIG), LIME and vanilla
saliency** in two complementary parts:

1. **Quantitative benchmark:** an ImageNet-initialized ResNet-50 fine-tuned on PASCAL VOC
   2007, evaluated on the first 400 validation images.
2. **Human study:** the analysis includes 51 participants, who rated explanations for three
   images. These were generated with a separate ImageNet-pretrained ResNet-50.

## Main results (mean ± SD, 400 images)

| Method | IoU (top 20%) ↑ | Insertion AUC ↑ | Deletion AUC ↓ |
|---|---|---|---|
| Grad-CAM | **0.3498 ± 0.1549** | **0.8624 ± 0.1583** | 0.3716 ± 0.2220 |
| LayerIG | 0.3262 ± 0.1473 | 0.8326 ± 0.1788 | 0.4305 ± 0.2360 |
| LIME | 0.2705 ± 0.1224 | 0.8378 ± 0.1618 | **0.3393 ± 0.2282** |
| Saliency | 0.2426 ± 0.0907 | 0.6405 ± 0.2061 | 0.3896 ± 0.2365 |

## Reproduce the tables and tests

This uses the per-image scores in `results/`. No GPU, model or dataset is needed, and it
takes a few seconds.

```bash
pip install numpy pandas scipy
python analysis/quantitative_statistics.py
```

Output is written to `results/statistics/`.

| File | Paper |
|---|---|
| `table1_core_results.csv` | Table 1 |
| `table2_iou_by_budget.csv` | Table 2 |
| `tableA4_friedman.csv` | Table A.4 |
| `wilcoxon_holm.csv` | Pairwise tests in the quantitative results |
| `loo_rank_agreement.csv` | Aggregate-versus-instance rankings |

## Figure 3

`analysis/figure3_human_study_examples.ipynb` redraws the example images from the human study
and can be run in Google Colab. The LIME panels are averaged over five random seeds, so they
may differ slightly from the versions shown to participants.

## Repository structure

| Path | Content |
|---|---|
| `analysis/quantitative_statistics.py` | Script for the quantitative tables and tests |
| `analysis/figure3_human_study_examples.ipynb` | Notebook that redraws Figure 3 |
| `configs/` | Training settings, attribution settings and software versions |
| `results/exact_area_iou_per_image.csv` | IoU per image, method and pixel budget |
| `results/faithfulness_auc_per_image.csv` | Insertion and deletion AUC per image and method |
| `results/layer_sensitivity_summary.csv`, `results/layer_budget_sensitivity_summary.csv` | Layer sensitivity (Table A.3) |
| `results/percentile_threshold_diagnostic_summary.csv` | 80th-percentile diagnostic |
| `results/xai_400_class_conditioned_manifest.csv` | Target class and boxes for each of the 400 images |
| `results/figures/` | Figure 3(a) and 3(b) |
| `results/final_val_summary.json` | Classifier validation performance |
| `data/` | Aggregated human-study results, image indices and consent information |
| `legacy/` | Earlier code that does **not** produce the reported results |

Deletion AUC is the conventional version: lower is better.

## Scope

Exploratory Score-CAM and RISE runs are not part of the reported comparison and are not
included.

## Data and code availability

This repository provides the per-image quantitative scores, the script that reproduces the
quantitative tables and tests, the notebook for Figure 3, the experiment settings, and aggregated human-study results.
The fine-tuning and attribution-generation notebook is not currently included. The
fine-tuned checkpoint is available from the corresponding author on reasonable request.
Raw individual survey responses are not released, to protect participant privacy.
PASCAL VOC 2007 is available from its official source.

## License

MIT, see `LICENSE`.
