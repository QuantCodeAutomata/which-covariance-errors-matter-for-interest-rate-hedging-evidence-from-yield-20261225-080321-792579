# Results

**Which Covariance Errors Matter for Interest Rate Hedging? Evidence from Yield Curve Reconstruction**
Yifan He and Svetlozar T. Rachev, arXiv:2612.40368v1 [q-fin.RM], 2026.

All experiments ran at the paper's full configuration. Cells read `computed / paper verdict`: **R** reproduced
(within the paper's interval, within 10% with the same sign, or equal at the paper's rounding), **P** partially
reproduced, **N** not reproduced (opposite sign, more than 50% apart, or a count or ranking that does not hold).

Main outcome: results that do not depend on a fitted network (PCA, W-PCA, Full, shrinkage, Table 9, the
counterexample) agree with the paper where compared. Several network-dependent gaps and counts do not.

## Historical monthly hedge risk comparison across covariance estimators in nine market-portfolio cells

Monthly rank-3 hedges of bullet, barbell and ladder targets in the US, Germany and Japan, January 1995 to
March 2023 (evaluation days: US 7,309, Germany 7,483, Japan 7,161).

### Reconstruction RMSE, yield bp (Section 6.1)
| Model | US | Germany | Japan |
|---|---|---|---|
| PCA | 0.507 / .507 R | 0.318 / .318 R | 0.265 / .265 R |
| AE | 0.835 / .848 R | 0.465 / .471 R | 1.041 / .878 P |
| R-AE | 0.825 / .828 R | 0.512 / .518 R | 0.613 / .662 R |

PCA has the lowest RMSE in every market, as in the paper.

### Paired contrasts (Table 2)
| Contrast | Risk | Median gap, bp | Lower (of 9) | Significantly lower | Significantly higher |
|---|---|---|---|---|---|
| R-AE - AE | volatility | 0.093 / .103 R | 1 / 1 R | 0 / 0 R | 0 / 0 R |
| R-AE - AE | ES | 0.322 / .342 R | 2 / 1 N | 0 / 0 R | 0 / 0 R |
| AE - PCA | volatility | -0.031 / -.026 P | 7 / 7 R | 2 / 3 N | 0 / 0 R |
| AE - PCA | ES | -0.062 / -.046 P | 7 / 7 R | 1 / 1 R | 0 / 0 R |
| R-AE - W-PCA | volatility | 0.018 / .017 R | 1 / 3 N | 1 / 1 R | 0 / 0 R |
| R-AE - W-PCA | ES | 0.036 / .059 P | 3 / 3 R | 1 / 1 R | 0 / 0 R |
| AE - Full | volatility | 0.029 / .037 P | 1 / 1 R | 0 / 0 R | 3 / 2 N |
| AE - Full | ES | 0.148 / .113 P | 2 / 1 N | 0 / 0 R | 2 / 2 R |
| R-AE - Full | volatility | 0.119 / .134 P | 0 / 0 R | 0 / 0 R | 1 / 4 N |
| R-AE - Full | ES | 0.420 / .444 R | 2 / 1 N | 0 / 0 R | 1 / 1 R |
| AE - AE joint | volatility | -0.169 / -.119 P | 9 / 9 R | 4 / 4 R | 0 / 0 R |
| AE - AE joint | ES | -0.406 / -.335 P | 9 / 9 R | 1 / 1 R | 0 / 0 R |
| R-AE - R-AE joint | volatility | -0.257 / -.173 P | 9 / 9 R | 3 / 6 N | 0 / 0 R |
| R-AE - R-AE joint | ES | -0.555 / -.540 R | 9 / 9 R | 2 / 2 R | 0 / 0 R |

- Refitted AE is below PCA in 7 cells for both risk measures; 2 volatility reductions survive Holm (paper: 3).
- Neither refitted network is significantly below Full.
- Output refitting lowers volatility and ES in all nine cells; 4 (AE) and 3 (R-AE) volatility reductions are
  significant (paper: 4 and 6).
- German barbell, AE volatility gap: -0.110 bp against PCA and +0.101 bp against Full (paper: -0.109, +0.102).
- Full has the lowest volatility in 8 cells and the lowest ES in 7, as in the paper (`exp1_lowest_risk_counts.csv`).

### Risk levels, portfolio-value bp (Table 3)
| Market | Portfolio | Vol AE | Vol R-AE | Vol Full | ES AE | ES R-AE | ES Full |
|---|---|---|---|---|---|---|---|
| US | Bullet | 4.763 / 4.774 R | 5.060 / 5.062 R | 4.682 / 4.682 R | 14.233 / 14.190 R | 15.134 / 15.304 R | 13.944 / 13.944 R |
| US | Barbell | 1.248 / 1.233 R | 1.450 / 1.410 R | 1.199 / 1.199 R | 3.751 / 3.716 R | 4.073 / 4.057 R | 3.603 / 3.603 R |
| US | Ladder | 1.904 / 1.909 R | 1.997 / 2.012 R | 1.878 / 1.878 R | 5.742 / 5.750 R | 6.075 / 6.099 R | 5.655 / 5.655 R |
| DE | Bullet | 3.367 / 3.375 R | 3.379 / 3.383 R | 3.338 / 3.338 R | 12.095 / 12.111 R | 12.096 / 12.127 R | 12.103 / 12.103 R |
| DE | Barbell | 0.814 / .816 R | 0.812 / .814 R | 0.713 / .713 R | 2.800 / 2.807 R | 2.782 / 2.788 R | 2.422 / 2.422 R |
| DE | Ladder | 1.450 / 1.453 R | 1.457 / 1.459 R | 1.454 / 1.454 R | 5.160 / 5.169 R | 5.155 / 5.178 R | 5.229 / 5.229 R |
| JP | Bullet | 5.178 / 5.217 R | 5.762 / 5.730 R | 5.148 / 5.148 R | 15.975 / 16.050 R | 17.198 / 16.850 R | 15.544 / 15.544 R |
| JP | Barbell | 0.517 / .519 R | 0.554 / .543 R | 0.509 / .509 R | 1.562 / 1.572 R | 1.668 / 1.645 R | 1.539 / 1.539 R |
| JP | Ladder | 2.275 / 2.311 R | 2.870 / 2.670 R | 2.251 / 2.251 R | 6.955 / 7.013 R | 7.996 / 7.683 R | 6.793 / 6.793 R |

### Orthogonality and recovery of Full (Table 4)
| Diagnostic | AE joint median | R-AE joint median | AE refit max | R-AE refit max |
|---|---|---|---|---|
| \|\|grad_B L\|\|_F | 0.00184 / 1.84e-3 R | 0.00264 / 2.65e-3 R | 3.16e-15 / 6.85e-15 N | 1.09e-14 / 1.78e-14 P |
| \|\|grad_b L\|\|_2 | 0.00128 / 1.28e-3 R | 0.00186 / 1.77e-3 R | 6.14e-15 / 2.03e-14 N | 1.34e-14 / 2.31e-14 P |
| \|\|K\|\|_F | 0.639 / 0.637 R | 1 / 1.03 R | 4.82e-12 / 5.88e-12 P | 6.56e-12 / 4.40e-12 P |
| \|\|C_res - C\|\|_F | 0.955 / 0.956 R | 1.52 / 1.49 R | 9.41e-12 / 1.17e-11 P | 1.29e-11 / 7.54e-12 N |
| \|\|C_res - C\|\|_F / \|\|C\|\|_F | 0.00646 / 6.44e-3 R | 0.00973 / 9.91e-3 R | 1.06e-14 / 1.64e-14 P | 2.69e-14 / 2.00e-14 P |
| \|\|h_Cres - h_C\|\|_2 | 0.0342 / 3.62e-2 R | 0.0337 / 3.44e-2 R | 4.93e-12 / 3.35e-12 P | 8.24e-12 / 2.97e-12 N |

The refit maxima are floating-point round-off. They are zero to numerical precision as in the paper, but their
magnitudes differ, which the verdicts record. Adding the residual covariance recovers Full's volatility and ES
to within 4.8e-13 bp for every representation (`exp1_full_recovery.csv`; paper maxima for the refitted networks:
7.15e-14 and 1.51e-13). All 2,106 joint fits stop on function reduction. Median covariance change from refitting:
0.668% (AE) and 1.02% (R-AE) (paper 0.67%, 1.04%); median position change: 0.065 and 0.107 (paper 0.068, 0.108).

## Common-position versus own-position projected reconstruction RMSE for exposure-weighted representations

R-AE minus AE projected RMSE at fixed hedge positions and at each model's own positions (Table 5, bp).
| Market | Portfolio | Unhedged | At Full | At AE | At R-AE | Own |
|---|---|---|---|---|---|---|
| US | Bullet | -0.868 / -1.097 P | -0.135 / -.205 P | -0.132 / -.207 P | 0.015 / .044 N | 0.218 / .182 P |
| US | Barbell | -0.731 / -1.224 P | -0.046 / -.033 P | -0.057 / -.040 P | -0.017 / .059 N | 0.123 / .143 P |
| US | Ladder | -0.953 / -1.376 P | -0.032 / -.060 P | -0.030 / -.061 N | 0.015 / .018 P | 0.085 / .071 P |
| DE | Bullet | -0.078 / -.119 P | 0.020 / .048 N | 0.002 / .025 N | 0.043 / .072 P | 0.016 / .042 N |
| DE | Barbell | -0.302 / -.422 P | 0.001 / -.003 N | -0.007 / -.007 R | 0.003 / .004 P | -0.007 / -.007 R |
| DE | Ladder | -0.247 / -.385 P | 0.006 / .015 N | 0.001 / .008 N | 0.016 / .025 P | 0.007 / .016 N |
| JP | Bullet | -2.746 / -1.643 N | 0.444 / .247 N | 0.350 / .205 N | 0.897 / .544 N | 0.955 / .732 P |
| JP | Barbell | -1.089 / -.133 N | 0.016 / .009 N | 0.017 / .011 N | 0.059 / .036 N | 0.067 / .047 P |
| JP | Ladder | -2.348 / -.921 N | 0.309 / .225 P | 0.284 / .211 P | 0.749 / .413 N | 0.849 / .537 N |
| All | cells lower (of 9) | 9 / 9 R | 3 / 4 N | 4 / 4 R | 1 / 0 N | 1 / 1 R |

- Weighting improves all nine unhedged targets. At Full positions 3 cells improve (paper 4), at AE positions 4,
  at R-AE positions 1 (paper 0), at own positions 1.
- US bullet, AE to R-AE: unhedged 5.212 to 4.344 bp (paper 5.455 to 4.358), Full positions 4.850 to 4.716
  (paper 4.875 to 4.670).
- Refitted R-AE exceeds AE in 8 cells for volatility and 7 for ES (paper: 8 and 8). No difference is significant.
- The own-position inequality of Proposition 2 holds in all 3,159 decisions for each of the four representations.
- Test MSE at own positions exceeds MSE at Full positions in all nine cells for each representation.

## Decision discrepancy diagnostics (F, G, position distance) and their correlation with subsequent P&L

Medians over 3,159 decisions per model, and medians of within-cell Spearman correlations (Table 6).
| Model | F | G | D_h | D_h/G | rho(F,D_h) | rho(G,D_h) | rho(D_h,M_d) | rho(D_h,dM) |
|---|---|---|---|---|---|---|---|---|
| PCA | 0.422 / .422 R | 1.919 / 1.919 R | 0.064 / .064 R | 0.032 / .032 R | 0.187 / .187 R | 0.398 / .398 R | 0.692 / .692 R | 0.282 / .282 R |
| W-PCA | 0.430 / .430 R | 1.483 / 1.483 R | 0.068 / .068 R | 0.053 / .053 R | 0.089 / .089 R | 0.239 / .239 R | 0.749 / .749 R | 0.346 / .346 R |
| AE joint | 1.231 / 1.227 R | 3.431 / 3.571 R | 0.105 / .108 R | 0.031 / .031 R | 0.042 / .031 P | 0.138 / .112 P | 0.663 / .635 R | 0.431 / .396 R |
| R-AE joint | 1.882 / 1.893 R | 3.866 / 3.930 R | 0.199 / .195 R | 0.046 / .046 R | -0.063 / -.013 N | -0.083 / -.049 N | 0.655 / .604 R | 0.474 / .479 R |
| AE | 0.478 / .485 R | 1.728 / 1.727 R | 0.060 / .057 R | 0.032 / .033 R | 0.177 / .225 P | 0.300 / .335 P | 0.570 / .558 R | 0.190 / .188 R |
| R-AE | 0.649 / .637 R | 1.422 / 1.439 R | 0.106 / .107 R | 0.075 / .077 R | 0.193 / .198 R | 0.387 / .369 R | 0.749 / .744 R | 0.308 / .327 R |

The curvature metric's correlation with distance is 0.58 to 0.71 over PCA, W-PCA, AE and R-AE (paper 0.59 to
0.71; `exp3_curvature_correlations.csv`). Interior shares are 95.0% to 98.6% by model (paper: over 95%).

### Conditional split (Section 6.3)
| Quantity | Computed | Paper | Verdict |
|---|---|---|---|
| Decisions with lower G | 2333 | 2351 | reproduced |
| ... position farther from Full | 1628 | 1660 | reproduced |
| ... of which interior | 1528 | 1556 | reproduced |
| ... higher next-month MSE (farther) | 1132 | 1183 | reproduced |
| Share, farther, % | 69.5 | 71.3 | reproduced |
| Decisions closer | 705 | 691 | reproduced |
| ... higher next-month MSE (closer) | 219 | 225 | reproduced |
| Share, closer, % | 31.1 | 32.6 | reproduced |
| Pooled difference, pp | 38.5 | 38.7 | reproduced |
| 95% interval, lower | 31.2 | 30.8 | reproduced |
| 95% interval, upper | 45.9 | 46.2 | reproduced |
| Joint outputs: share farther, % | 71.5 | 72.9 | reproduced |
| Joint outputs: share closer, % | 24.8 | 22.2 | partially reproduced |

## Rolling model selection by past constrained hedge loss versus reconstruction and direct benchmarks

Selection on twelve completed months, 339 decisions per cell (Table 7). Panel A compares with curve-RMSE
selection among four representations; panel B with always using Full among six estimators.
| Panel | Rule | Median vol gap, bp | Vol lower | Median ES gap, bp | ES lower | Turnover | Reference turnover |
|---|---|---|---|---|---|---|---|
| A | Target RMSE | 0.022 / .030 P | 2 / 2 R | 0.069 / .125 P | 2 / 2 R | 0.43 / .43 R | 0.34 / .34 R |
| A | F | -0.034 / .007 N | 6 / 4 N | -0.093 / .023 N | 7 / 4 N | 0.71 / .87 P | 0.34 / .34 R |
| A | G | 0.002 / .006 N | 3 / 4 N | -0.032 / -.019 N | 5 / 6 N | 1.14 / 1.19 R | 0.34 / .34 R |
| A | Regret | -0.032 / -.011 N | 8 / 7 N | -0.052 / -.042 P | 8 / 6 N | 0.72 / .62 P | 0.34 / .34 R |
| A | Repriced variance | -0.031 / -.013 N | 8 / 7 N | -0.052 / -.042 P | 8 / 6 N | 0.74 / .62 P | 0.34 / .34 R |
| B | F | 0.020 / .117 N | 0 / 0 R | 0.078 / .240 N | 2 / 0 N | 0.35 / .38 R | 0.18 / .18 R |
| B | G | 0.043 / .111 N | 0 / 0 R | 0.150 / .267 P | 1 / 1 R | 0.85 / .88 R | 0.18 / .18 R |
| B | Regret | 0.002 / .014 N | 4 / 3 N | 0.006 / .014 N | 4 / 3 N | 0.57 / .53 R | 0.18 / .18 R |
| B | Repriced variance | 0.002 / .013 N | 4 / 3 N | 0.006 / .014 N | 4 / 3 N | 0.57 / .55 R | 0.18 / .18 R |

| Quantity | Computed | Paper | Verdict |
|---|---|---|---|
| Regret vs Shrink: median vol gap, bp | -0.038 | -0.033 | partially reproduced |
| Regret vs Shrink: cells lower | 9 | 9 | reproduced |
| Regret picks Full (of 3,051) | 1160 | 1179 | reproduced |
| Regret picks Shrink | 675 | 664 | reproduced |
| Regret and repriced variance agree (six candidates) | 2994 | 2996 | reproduced |
| Holm-significant gap vs Shrink, JP barbell, bp | -0.211 | -0.21 | reproduced |
| its adjusted p | 0.0378 | 0.0378 | reproduced |
| Cells improving on Full at 5 bp cost | 1 | 2 | not reproduced |
| Improvements on Full, 6 validation months | 4 | 3 | not reproduced |
| Improvements on Full, 12 months | 3 | 2 | not reproduced |
| Improvements on Full, 24 months | 1 | 0 | not reproduced |

The paper's conclusion that regret selection usually lowers volatility relative to curve-RMSE selection holds.
The counts of cells improving on Full after costs or with other validation windows do not. 1 reduction
against Shrink is Holm-significant, as in the paper.

## Controlled simulation experiments: Gaussian, nonlinear, heavy-tailed and rotating yield-curve laws with population diagnostics

200 common-draw paths per scenario, linearized P&L. Figure 1 is `exp5_figure1.png`.
| Quantity (differences in bp) | Computed | Paper | Verdict |
|---|---|---|---|
| gamma=1 bullet, AE - PCA ES (paper interval [-29.294, -27.077]) | -28.195 | -28.185 | reproduced |
| gamma=1 bullet, AE - Full ES (paper interval [0.072, 0.112]) | 0.082 | 0.092 | reproduced |
| Rotating: joint AE curve RMSE, bp | 2.264 | 2.266 | reproduced |
| Rotating: PCA curve RMSE, bp | 2.221 | 2.221 | reproduced |
| Rotating ladder, AE - PCA ES | -5.681 | -5.066 | partially reproduced |
| Rotating ladder, AE - Full ES | 9.016 | 9.631 | reproduced |
| Regret, nonlinear bullet, PCA | 294.510 | 294.51 | reproduced |
| Regret, joint AE | 3.114 | 3.048 | reproduced |
| Regret, refitted AE | 2.893 | 2.894 | reproduced |
| Regret, Full | 2.782 | 2.782 | reproduced |
| Nonlinear PCA barbell, rho(G, regret) | -0.198 | -0.198 | reproduced |
| Nonlinear PCA barbell, rho(D_h, regret) | 0.999 | 0.999 | reproduced |
| Limit 0.5: certificate tightness, Gaussian | 0.637 | 0.633 | reproduced |
| Limit 0.5: certificate tightness, nonlinear | 0.679 | 0.691 | reproduced |
| Limit 0.5: common-face metric correlation, Gaussian | 0.999 | 0.999 | reproduced |
| Limit 0.5: common-face metric correlation, nonlinear | 0.997 | 0.997 | reproduced |
| Fig. 1, bullet gamma=1, vol vs PCA | -6.634 | -6.5 | reproduced |
| Fig. 1, bullet gamma=1, ES vs PCA | -28.195 | -28 | reproduced |
| Fig. 1, bullet gamma=1, vol vs Full | 0.009 | 0 | reproduced |
| Fig. 1, bullet gamma=1, ES vs Full | 0.082 | 0 | reproduced |
| Fig. 1, ladder gamma=1.5, vol vs PCA | -14.641 | -14.5 | reproduced |
| Fig. 1, ladder gamma=1.5, ES vs PCA | -56.831 | -56 | reproduced |

### Correlation with population regret, medians over 21 model-portfolio groups (Table 8)
| Law | Reference | F | G | D_h | Metric | Certificate |
|---|---|---|---|---|---|---|
| Gaussian | Oracle | 0.063 / .057 R | 0.430 / .460 R | 0.830 / .795 R | 0.997 / .997 R | 1.000 / 1.000 R |
| Nonlinear | Oracle | 0.250 / .257 R | 0.551 / .524 R | 0.765 / .769 R | 0.995 / .995 R | 1.000 / 1.000 R |
| Gaussian | Full | 0.025 / .025 R | 0.092 / .095 R | 0.188 / .227 P | 0.179 / .222 P | 0.178 / .220 P |
| Nonlinear | Full | 0.130 / .147 P | 0.044 / .012 N | 0.295 / .336 P | 0.117 / .092 P | 0.251 / .148 N |

Nonlinearity changes performance against PCA much more than against Full, and the oracle certificate correlates
1.000 with regret, as in the paper. Full-reference correlations remain weak.

## Instrument dimension-reduction simulation: when does compressing instrument directions pay?

4,000 paired samples; reduced minus Full variance in units of residual variance (Table 9).
| m | n | Known basis | Base | Larger ridge | Tighter limits |
|---|---|---|---|---|---|
| 4 | 64 | -0.00761 / -.0076 R | -0.00565 / -.0056 R | 0.00345 / .0034 R | 0.00258 / .0026 R |
| 4 | 252 | 0.00601 / .0060 R | 0.00608 / .0061 R | 0.00648 / .0065 R | 0.00323 / .0032 R |
| 4 | 756 | 0.00870 / .0087 R | 0.00870 / .0087 R | 0.00716 / .0072 R | 0.00296 / .0030 R |
| 8 | 64 | -0.08679 / -.0868 R | -0.06641 / -.0664 R | -0.01264 / -.0126 R | -0.00465 / -.0047 R |
| 8 | 252 | -0.01079 / -.0108 R | -0.00976 / -.0098 R | 0.00275 / .0028 R | -0.00248 / -.0025 R |
| 8 | 756 | 0.00331 / .0033 R | 0.00341 / .0034 R | 0.00587 / .0059 R | 0.00080 / .0008 R |

| Setting | Computed | Paper | Verdict |
|---|---|---|---|
| 16 instruments, n=756 | -0.00737 | -0.00737 | reproduced |
| 32 instruments, n=756 | -0.02942 | -0.02942 | reproduced |
| 8 instruments, n=756, independent | 0.00341 | 0.00341 | reproduced |
| AR(1) 0.6 | -0.00391 | -0.00391 | reproduced |
| 30-degree halfway rotation | -0.00155 | -0.00155 | reproduced |

A ridge of 0.1 reverses the advantage at all five sample sizes with eight instruments. With 16 and 32 instruments
base compression improves mean variance at every sample size (`exp6_grid.csv`). The thresholds of equation (5) are
2.07% (m=8, n=252), 0.67% (m=8, n=756) and 0.13% (m=3, k=2, n=756).

## Numerical verification of Theorem 1, Propositions 1-2 and the Section 4.3 counterexample on synthetic covariance pairs

All counterexample quantities (h_A = -5/3, h_B = -10/11, variances 13/9 and 122/121, g = 5/11, position change
-25/33, regret and certificate 125/198, residual variances 50/121 and 25/18) match to machine precision:
**R** (`exp7_counterexample.csv`). Theorem 1, Propositions 1 and 2 show no violations on 1,250 pairs, and the
kernel dimension of Corollary 2 is 52: **R** (`exp7_theory_checks.csv`, `exp7_kernel.csv`).

## Deviations from the paper

1. **Data delivery.** The Discount Bond Database curves of Section 5.1 are read from the authors' replication
   package (Zenodo record 25585940, checksum-verified) rather than downloaded from the database.
2. **Details taken from the replication package.** Initialization seed 20261123 and per-layer initialization;
   division of W by its mean diagonal in the R-AE loss; bootstrap seeds; simulation and instrument-design
   constructions (including the coefficient vector behind B_3 = 0.01); the models in the 21 groups of Table 8.
3. **Network fits differ from the published ones.** The initial loss agrees, but the L-BFGS-B path is sensitive to
   round-off. Perturbing Japanese inputs by a relative 1e-15 moves the bullet unhedged entry of Table 5 from
   -2.746 to -0.570 and the ladder entry from -2.348 to +0.131 (`exp2_perturbation_sensitivity.csv`).
   Using the library versions listed in the package did not recover its fits.
4. **Effect on Tables 2, 3 and 7.** With the published refitted AE and R-AE outputs substituted, the five refitted
   contrasts of Table 2, the network risk levels of Table 3, Table 7 and the validation-window and cost counts
   agree with the paper (`check_*_reference_networks.csv`, `python -m exp.reference_check`). This isolates those
   gaps to the fits. It does not cover the two refit-versus-joint contrasts of Table 2.
5. **Gaps whose cause was not isolated.** Refit-versus-joint contrasts; US and German entries of Table 5 (the
   perturbation test covered Japan only); network rows of Table 6 (notably R-AE joint correlations of F and G with
   distance) and the joint-output split share; Full-reference correlations in Table 8 (PCA, W-PCA and shrinkage
   groups agreed with the package's summary, so the difference lies in the network groups); the rotating-ladder
   ES gap against PCA.
6. **Synthetic checks.** The paper reports 750 covariance pairs; 1,250 pairs from five designs defined here are
   used.

## Not reproduced

- The Lean 4 formal verification reported with the theoretical results (only numerical checks are implemented).
- Supplementary and appendix tables not listed above, including additional initialization seeds and the adaptive
  auxiliary estimators.
