"""Aggregate completed per-dataset outputs into a table and comparison figure."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main(root):
    names = ['s09_VIS_50ms', 's09_MB_50ms_n126', 's09_MB_50ms']
    labels = ['Visual (126)', 'Midbrain (126)', 'Midbrain (180)']
    records = [json.loads((root / name / 'metrics.json').read_text()) for name in names]
    rows = []
    for name, d in zip(names, records):
        rows.append(dict(dataset=name, rank=d['rank'], lag=d['lag'],
                         cosmoothing_bps=d['primary']['bps'], shuffled_bps=d['shuffled_primary']['bps'],
                         forecast_bps=d['temporal']['bps'], pca_matched_cosmoothing_bps=d['pca_matched_primary']['bps'],
                         pca_matched_forecast_bps=d['pca_matched_temporal']['bps'],
                         choice_test_balanced_accuracy=d['choice']['heldout_balanced_accuracy'],
                         choice_train_cv_accuracy=d['choice']['train_cv']['acc'],
                         choice_train_permutation_p=d['choice']['train_cv']['p'],
                         spectral_radius=d['dynamics']['spectral_radius'],
                         slowest_decay_s=d['dynamics']['modes'][0]['decay_s']))
    with (root / 'summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    x = np.arange(3); width = .35
    for ax, key, baseline, title in [(axes[0], 'cosmoothing_bps', 'pca_matched_cosmoothing_bps', 'Held-out neurons (primary)'),
                                     (axes[1], 'forecast_bps', 'pca_matched_forecast_bps', 'One-step forecast (secondary)')]:
        ax.bar(x-width/2, [r[key] for r in rows], width, label='RR-VAR')
        ax.bar(x+width/2, [r[baseline] for r in rows], width, label='Rank-matched PCA')
        ax.set_ylabel('Bits/spike'); ax.set_title(title); ax.legend(fontsize=8)
    axes[2].bar(x, [r['choice_test_balanced_accuracy'] for r in rows], width=.55)
    axes[2].axhline(.5, ls='--', color='gray'); axes[2].set_ylim(0, 1)
    axes[2].set_ylabel('Balanced accuracy'); axes[2].set_title('Held-out pre-movement choice')
    for ax in axes:
        ax.set_xticks(x, labels, rotation=20, ha='right')
    fig.tight_layout(); fig.savefig(root / 'summary.png', dpi=180); plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out-dir', default='results_rrvar')
    main(Path(ap.parse_args().out_dir))
