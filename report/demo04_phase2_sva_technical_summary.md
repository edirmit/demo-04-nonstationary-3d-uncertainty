# Demo-04 Phase 2 SVA Technical Summary

## Purpose

Phase 2 extends the Phase 1 pilot-point uncertainty workflow by introducing conceptual-point based spatially variable prior statistics and simplified non-stationary geostatistical realizations.

The key conceptual chain is:

```text
Conceptual points
→ spatially variable mean / standard deviation / correlation scale fields
→ non-stationary Kh and Kvmul realizations
→ pilot-point log10 multiplier ensemble
→ PESTPP-IES posterior ensemble
```

## Main Interpretation

The SVA prior is more informed than the Phase 1 independent prior. Therefore, some percentage reductions are smaller in Phase 2 because the starting uncertainty is already reduced before history matching.

This should not be interpreted as poorer performance. The relevant comparison is:

- Whether the prior is geologically more credible
- Whether posterior calibration fit improves
- Whether posterior prediction uncertainty remains acceptably low

## Key Results

| Metric | Phase 1 | Phase 2 SVA | Comment |
|---|---:|---:|---|
| Head posterior RMSE | 0.0447 m | 0.0330 m | SVA improves head fit |
| Flow posterior error | 130.77 m3/day | 0.93 m3/day | SVA strongly improves flow fit |
| Prediction prior mean std | 0.9839 m | 0.5017 m | SVA prior is narrower / more informed |
| Prediction posterior mean std | 0.0870 m | 0.0931 m | Posterior prediction uncertainty is similar |
| Prediction uncertainty reduction | 90.10% | 76.28% | Lower percentage due to narrower SVA prior |

## Technical Conclusion

Phase 2 demonstrates that conceptual geological information can be translated into spatially variable prior statistics and used to build a more structured prior parameter ensemble. Compared with Phase 1, the SVA prior starts closer to the synthetic truth, especially for flow behavior, and produces an improved posterior calibration fit.

The posterior prediction standard deviation remains close to the Phase 1 result. However, Phase 2 reaches this result from a more defensible prior model, because the uncertainty is conditioned by conceptual hydrogeological regions, expected hydraulic properties, and non-stationary correlation scales.

## Recommended Figures

- `report/figures/demo04_phase1_vs_phase2_fit_rmse.png`
- `report/figures/demo04_phase1_vs_phase2_prediction_std.png`
- `report/figures/demo04_phase1_vs_phase2_reduction_pct.png`
- `model/figures/phase2_sva/ies_sva_phi_progress.png`
- `model/figures/phase2_sva/ies_sva_prediction_uncertainty_intervals.png`

## Next Development Step

The next phase should improve the non-stationary geostatistical treatment by making structural anisotropy more explicitly geometry-following. This includes structure-parallel bearing, local dip/rake handling, and potentially a cleaner separation between host-rock, regolith and structural-zone covariance models.
