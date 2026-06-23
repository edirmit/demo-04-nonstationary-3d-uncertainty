# Demo-04 Final Technical Summary

## Title

MODFLOW 6 + FloPy + PESTPP-IES demonstration of uncertainty analysis, conceptual-point based prior construction and structure-following anisotropy.

## Purpose

This demo was developed to show how a groundwater model uncertainty workflow can evolve from a simple independent pilot-point prior toward a more hydrogeologically informed prior structure.

The workflow was implemented in three phases:

1. **Phase 1:** independent pilot-point prior ensemble.
2. **Phase 2:** conceptual-point based spatially variable prior statistics.
3. **Phase 3:** structure-following anisotropy and component-based structural control.

## Conceptual Development

### Phase 1

Phase 1 used a broad pilot-point multiplier ensemble. This provided high flexibility and strong uncertainty reduction, but the prior was relatively generic and weakly tied to conceptual hydrogeology.

### Phase 2

Phase 2 introduced conceptual points. These points defined expected Kh, expected Kvmul, standard deviations and correlation scales for regolith, host rock and structural zones. These conceptual values were interpolated to the full 3D grid to create spatially variable prior statistics.

### Phase 3

Phase 3 added structure-following anisotropy. Structural cells were grouped into components, and each component was assigned a local bearing based on its geometry. This allowed the prior covariance structure to align with the interpreted structural zones rather than using only generic regional anisotropy.

## Key Numerical Results

| Metric | Phase 1 | Phase 2 SVA | Phase 3 Structure-following |
|---|---:|---:|---:|
| Head prior RMSE | 0.3987 m | 0.1938 m | 0.1359 m |
| Head posterior RMSE | 0.0447 m | 0.0330 m | 0.0347 m |
| Flow prior error | 1422.83 m3/day | 357.77 m3/day | 421.74 m3/day |
| Flow posterior error | 130.77 m3/day | 0.93 m3/day | 22.02 m3/day |
| Prediction prior mean std | 0.9839 m | 0.5017 m | 0.6556 m |
| Prediction posterior mean std | 0.0870 m | 0.0931 m | 0.1110 m |
| Prediction uncertainty reduction | 90.10% | 76.28% | 78.05% |

## Main Findings

- The best head prior fit was obtained by **Phase 3**, with prior head RMSE of 0.1359 m.
- The best posterior head fit was obtained by **Phase 2**, with posterior head RMSE of 0.0330 m.
- The best posterior flow fit was obtained by **Phase 2**, with posterior flow error of 0.93 m3/day.
- The lowest posterior prediction spread was obtained by **Phase 1**, with mean posterior prediction std of 0.0870 m.

## Interpretation

Phase 1 produced strong uncertainty reduction because it started from a broad and relatively unconstrained prior. This makes the percentage reduction large, but the prior itself is less hydrogeologically informed.

Phase 2 produced the best overall numerical behavior in this synthetic case. It strongly improved the flow fit and kept posterior prediction uncertainty low. This indicates that conceptual-point based spatially variable prior statistics are a robust and practical step beyond independent pilot-point uncertainty.

Phase 3 produced the most geologically structured prior. The structure-following prior started with the best head prior RMSE, showing that structural orientation helped the initial head field. However, the posterior flow fit and prediction spread were slightly worse than Phase 2. This suggests that the current structure-following covariance model is hydrogeologically meaningful but needs further tuning.

## Practical Conclusion

For this demo, the most balanced workflow is Phase 2 SVA. It provides a clear conceptual link between hydrogeological interpretation and prior uncertainty, while retaining enough flexibility for PESTPP-IES to achieve strong calibration and prediction performance.

Phase 3 should not be discarded. It is a more advanced and defensible framework for structurally controlled aquifers, but it requires tuning of correlation lengths, influence decay, structural-zone variance and possibly component connectivity across layers.

## Recommended Next Improvements

1. Tune structure influence decay distance.
2. Test alternative structure-parallel `ahmax` and structure-normal `ahmin` values.
3. Connect structural components vertically where they represent the same interpreted fault or fracture zone.
4. Compare prediction distributions, not only posterior RMSE.
5. Add DSI or PEST_HP as advanced uncertainty workflows.

## Recommended Figures

- `report/figures/demo04_phase123_head_rmse.png`
- `report/figures/demo04_phase123_flow_error.png`
- `report/figures/demo04_phase123_prediction_std.png`
- `report/figures/demo04_phase123_reduction_percentages.png`
- `model/figures/phase3_structure_following/phase1_phase2_phase3_metric_comparison.png`
