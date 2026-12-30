"""Reproduce the four-method quantitative tables and tests from per-image scores.

Uses precomputed scores only: no GPU, model or dataset is needed.
Run from the repository root:  python analysis/quantitative_statistics.py
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, kendalltau, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "statistics"
METHODS = ["Grad-CAM", "LayerIG", "LIME", "Saliency"]
N_BOOT, SEED = 10_000, 42


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1.0)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    auc = pd.read_csv(RES / "faithfulness_auc_per_image.csv")
    iou = pd.read_csv(RES / "exact_area_iou_per_image.csv")
    iou20 = iou[np.isclose(iou["budget"], 0.20)]

    def wide(df, col):
        return df.pivot(index="voc_index", columns="method", values=col)[METHODS]

    # metric -> (scores, sign that makes higher = better)
    data = {
        "IoU": (wide(iou20, "iou"), 1),
        "Insertion AUC": (wide(auc, "insertion_auc"), 1),
        "Deletion AUC": (wide(auc, "deletion_auc"), -1),
    }

    table1, omnibus, pairs, agreement = [], [], [], []
    for metric, (x, sign) in data.items():
        for m in METHODS:
            table1.append([metric, m, x[m].mean(), x[m].std(ddof=1), len(x)])

        chi2, p = friedmanchisquare(*[x[m] for m in METHODS])
        omnibus.append([metric, len(x), chi2, len(METHODS) - 1, p,
                        chi2 / (len(x) * (len(METHODS) - 1))])

        rows = [[metric, a, b, (x[a] - x[b]).mean(), *wilcoxon(x[a], x[b])]
                for a, b in combinations(METHODS, 2)]
        for row, adj in zip(rows, holm([r[-1] for r in rows])):
            pairs.append(row + [adj])

        # Leave-one-image-out agreement between image and aggregate rankings
        v = sign * x.to_numpy()
        n = len(v)
        total = v.sum(axis=0)
        tau = np.array([kendalltau(v[i], (total - v[i]) / (n - 1)).statistic
                        for i in range(n)])
        tau = tau[~np.isnan(tau)]
        rng = np.random.default_rng(SEED)
        boot = tau[rng.integers(0, len(tau), (N_BOOT, len(tau)))].mean(axis=1)
        agreement.append([metric, len(tau), tau.mean(), *np.percentile(boot, [2.5, 97.5])])

    table2 = (iou.groupby(["budget", "method"])["iou"].mean().unstack()[METHODS]
              .reset_index())

    outputs = {
        "table1_core_results.csv": pd.DataFrame(
            table1, columns=["metric", "method", "mean", "sd", "n_images"]),
        "table2_iou_by_budget.csv": table2,
        "tableA4_friedman.csv": pd.DataFrame(
            omnibus, columns=["metric", "n_images", "chi2", "df", "p_value", "kendalls_W"]),
        "wilcoxon_holm.csv": pd.DataFrame(
            pairs, columns=["metric", "method_a", "method_b", "mean_diff_a_minus_b",
                            "wilcoxon_W", "p_value", "p_holm"]),
        "loo_rank_agreement.csv": pd.DataFrame(
            agreement, columns=["metric", "valid_images", "mean_kendall_tau_b",
                                "ci95_low", "ci95_high"]),
    }
    for name, df in outputs.items():
        df.to_csv(OUT / name, index=False)
        print(f"\n{name}\n{df.to_string(index=False)}")


if __name__ == "__main__":
    main()
