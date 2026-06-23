# Demo-04 — Non-Stationary 3D Uncertainty Workflow

## Overview

This project is a synthetic MODFLOW 6 + FloPy + PESTPP-IES demonstration for groundwater model history matching and prediction uncertainty analysis.

The workflow was developed in three phases:

1. **Phase 1:** independent pilot-point prior ensemble.
2. **Phase 2:** conceptual-point based spatially variable prior statistics.
3. **Phase 3:** structure-following anisotropy and component-based structural control.

## Technical Scope

- Synthetic 3D MODFLOW 6 groundwater flow model
- FloPy-based model construction
- Pilot-point parameterization
- Prior ensemble generation
- PESTPP-IES ensemble smoother history matching
- Prediction uncertainty analysis
- Conceptual-point based spatially variable prior fields
- Structure-following anisotropy fields

## Final Key Results

| Metric | Phase 1 | Phase 2 SVA | Phase 3 Structure-following |
|---|---:|---:|---:|
| Head prior RMSE (m) | 0.3987 | 0.1938 | 0.1359 |
| Head posterior RMSE (m) | 0.0447 | 0.0330 | 0.0347 |
| Flow prior error (m3/day) | 1422.83 | 357.77 | 421.74 |
| Flow posterior error (m3/day) | 130.77 | 0.93 | 22.02 |
| Prediction prior mean std (m) | 0.9839 | 0.5017 | 0.6556 |
| Prediction posterior mean std (m) | 0.0870 | 0.0931 | 0.1110 |

## Interpretation

Phase 2 produced the most balanced numerical performance in this synthetic case. It strongly improved flow fit and maintained low posterior prediction uncertainty.

Phase 3 produced the most geologically structured prior. It improved prior head fit and added explicit structure-following anisotropy, but it requires further tuning of structural correlation scales and influence distance.

## Main Reports

- `report/demo04_phase1_technical_summary.md`
- `report/demo04_phase2_sva_technical_summary.md`
- `report/demo04_phase3_final_technical_summary.md`
- `report/demo04_v1_closeout_summary.md`

## Recommended Figures

- `report/figures/demo04_phase123_head_rmse.png`
- `report/figures/demo04_phase123_flow_error.png`
- `report/figures/demo04_phase123_prediction_std.png`
- `report/figures/demo04_phase123_reduction_percentages.png`
- `model/figures/phase2_sva/ies_sva_phi_progress.png`
- `model/figures/phase3_structure_following/ies_sf_phi_progress.png`

## Status

**Demo-04 v1.0 is technically complete.**
