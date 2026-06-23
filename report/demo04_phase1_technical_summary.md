# Demo-04 Phase 1 Technical Summary

## Project

**Title:** Non-stationary 3D uncertainty concept demo using MODFLOW 6, FloPy and PESTPP-IES

This phase demonstrates a simplified but reproducible workflow for ensemble-based history matching and prediction uncertainty analysis in a structurally controlled 3D groundwater model.

## Model Concept

The synthetic model represents a 3D hydrogeological system with:

- Host rock background hydraulic conductivity
- Regolith / weathered upper layer
- Two structural high-conductivity zones
- Recharge
- Constant-head regional boundaries
- Pumping wells
- Drain cells representing pit or gallery inflow

The model is intentionally synthetic. Its purpose is not site calibration, but workflow demonstration.

## Parameterization

The adjustable parameters are pilot-point based log10 multipliers:

```text
Kh_new    = Kh_base * 10 ** kh_log10_multiplier
Kvmul_new = Kvmul_base * 10 ** kvmul_log10_multiplier
Kv_new    = Kh_new * Kvmul_new
```

Total pilot points and parameters:

- Pilot points: 420
- Kh parameters: 420
- Kvmul parameters: 420
- Total adjustable parameters: 840

## PESTPP-IES Run

- Final IES iteration: 6
- Calibration observations: 31
- Prediction outputs: 8

## Calibration Fit Results

### Head observations

| Metric | Prior | Posterior | Reduction |
|---|---:|---:|---:|
| RMSE | 0.3987 m | 0.0447 m | 88.78% |
| MAE | 0.3304 m | 0.0348 m | - |
| Bias | 0.3293 m | -0.0188 m | - |

### Drain / pit inflow observation

| Metric | Prior | Posterior | Reduction |
|---|---:|---:|---:|
| RMSE / absolute error | 1422.83 m3/day | 130.77 m3/day | 90.81% |

## Prediction Uncertainty Results

| Metric | Value |
|---|---:|
| Mean prior prediction std | 0.9839 m |
| Mean posterior prediction std | 0.0870 m |
| Mean uncertainty reduction | 90.10% |
| Minimum prediction-specific reduction | 84.36% |
| Maximum prediction-specific reduction | 95.06% |

## Interpretation

The ensemble smoother substantially reduced both calibration mismatch and prediction uncertainty. Head observation RMSE decreased from approximately 0.399 m to 0.045 m.

Mean prediction standard deviation decreased from 0.984 m to 0.087 m.

This confirms that the workflow is functioning as intended:

1. Prior parameter uncertainty is propagated through the MODFLOW 6 model.
2. Synthetic observations constrain the ensemble.
3. PESTPP-IES updates the parameter ensemble.
4. Posterior prediction uncertainty is lower than prior prediction uncertainty.
5. Prediction points retain zero weight and are therefore evaluated as true predictions.

## Main Figures

Generated figures are available under:

```text
report/figures/
```

Recommended figures for presentation:

1. demo04_phase1_dashboard.png
2. demo04_fit_improvement_head_obs.png
3. demo04_prediction_uncertainty_reduction.png
4. demo04_prediction_uncertainty_reduction_pct.png
5. demo04_prior_posterior_parameter_distribution.png

## Next Phase

The next development phase should move from this simplified pilot-point multiplier structure toward the intended GMDSI-style conceptual workflow:

- Conceptual points
- Spatially variable prior statistics
- Non-stationary correlation lengths
- Structure-following anisotropy
- Alternative prediction-space workflows such as DSI
