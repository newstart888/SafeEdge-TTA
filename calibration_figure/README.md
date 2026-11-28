# Calibration-bank exposure figure

The two panels show the empirical survival function of the fraction of a fixed CORe50 session-9 population eligible for the routed temporal vote. For a threshold on the horizontal axis, the height is the percentage of independently drawn calibration banks whose cutoff exposed strictly more than that fraction of source units. The vertical line marks the 5% population budget. The horizontal ranges differ between panels to show the measured variation. Each panel contains 10,000 calibration banks. The two selectors use the same draws in every within-panel pair.

Frame calibration uses 4,000 with-replacement draws per replicate from all 14,994 session-9 frames. Segment calibration uses 200 with-replacement draws from 746 complete, aligned, nonoverlapping one-second segments. Each segment statistic is the minimum native top-two gap among its 20 frames. Every exposure count is a census of the corresponding finite population after calibration. The curves are empirical steps through every distinct census count. Each crosses the budget at the marked exact frequency.

| Calibration unit | Tolerance rank, banks above budget | Empirical quantile, banks above budget |
|---|---:|---:|
| Frame | 487/10,000 (4.87%, 95% MC interval 4.46–5.31%) | 5,149/10,000 (51.49%, 50.51–52.47%) |
| One-second segment | 233/10,000 (2.33%, 2.04–2.64%) | 5,663/10,000 (56.63%, 55.65–57.60%) |

The intervals are two-sided exact binomial intervals across independently drawn banks within each unit. The analysis conditions on the saved source population. It measures how often a calibration draw yields source exposure above budget. This experiment uses no target recordings or labels. Source exposure need not produce an actual prediction change.

## Regeneration

From the PAA revision root, run the following with Python, NumPy, SciPy and Matplotlib.

```sh
python calibration_figure/make_figure.py --out calibration_figure
```

The script reads evidence/raw/recalibration_trials.csv. It validates the denominators and seed, both records for every replicate, nesting of the two eligible counts in all 20,000 within-unit pairs, and the marker ordinates against the exact empirical survival curves. The audit includes the input SHA-256, complete counts, Monte Carlo intervals and five quantiles of each empirical exposure distribution. Vector PDF and EPS exports embed the plot text in the output. To recreate the archived calibration draws before drawing, use evidence/recalibrate.py.
