# Bamboo scaffold manuscript and research files

For the original-mesh comparisons, the target ranges in Appendix B, Table B.1, define the normalization for the boxplots and the component errors printed below the scaffold views. Section 2.4 defines the relative RMS rigidity error for the ledger. Section 3.4 gives the fixed displacement range for this study.

Figures 12 and 13 show the FEM deflection and the errors of the five models in each task on the original ledger mesh and nine refinements. Figure 14 tracks the whole-ledger scores. Figure 15(a–i) shows the rigidity error in each span, calculated by dividing the length-weighted RMSE by the length-weighted RMS of the assigned rigidity in that span. Panels (j,k) show the vertical lashing stiffness at L29 and the net vertical force at J1069.

**Ledger_Refinement_Profiles.pdf** gives scores by model and span. Pages 1 and 12 compare the ten forward profiles and ten inverse reconstructions, respectively. Pages 2–11 and 13–22 give the corresponding details for each mesh.

## Checking the results in Sections 3.2 to 3.5

The following checks use the archived fields and existing model outputs. They run with the Python standard library from the manuscript_studies directory. Choose another output path to keep a separate copy of a table.

    python reproduce/check_test_comparisons.py data data/test_comparisons.csv
    python reproduce/check_scaffold_cases.py . data/scaffold_comparisons.csv
    python reproduce/check_ledger_study.py Ledger_study/data data/ledger_comparisons.csv

The [test comparisons](data/test_comparisons.csv) give both pooled scores and paired case counts. For Tables 3 and 4 we pool observations within each partition. Figure 9 gives each test case equal weight. For a joint subset we use the same test range as for the full component. For example, a recovered vertical load and a ground reaction both use the test range of vertical net force. EQ measures agreement with the equilibrium equations and is dimensionless.

The [scaffold comparisons](data/scaffold_comparisons.csv) cover the 34 brace joints of the 1 kN example and the four layouts in Figure 16. For the brace score we square the three component NRMSEs, average them with equal weight and take the square root. This differs from the colour scale for local movement error in Eq. (6). The load comparison uses each model's estimate at the joint with the greatest applied force in the reference case. Positive entries in this file give downward magnitudes.

The [ledger comparisons](data/ledger_comparisons.csv) contain one row per model, mesh and task. The column at_J497 gives the absolute error in the ledger deflection at J497 in millimetres. The column max_step is the largest absolute change in signed error between consecutive ledger joints, also in millimetres. The rigidity denominator is the RMS of the assigned rigidity over the same length of ledger. Local percentage errors in L29 stiffness and J1069 force use the magnitudes of their own reference values. The rank columns order each error from smallest to largest.

## Reading the scaffold drawings

Figure 7 locates the load and supports on the complete three-dimensional mesh, traces movement along the front ledger and maps each beam element's modulus, outer diameter and wall thickness. Figures 10 and 11 use the same three-dimensional orientation, with a marked brace joint and a marked ledger joint, respectively. Their tables give sag in millimetres at the marked joint and errors over the whole scaffold. Figure 16 and the supplementary full-scaffold views magnify translations by a factor of 20. Figure 16 gives component errors beneath the model shapes and shows vertical ground and horizontal putlog reactions below each pair of layouts. The coloured fill spans the projected gap between the FEM and model centrelines. Figure 7 uses the three FEM translations. The model comparisons use the two in-plane translations. The scalar profiles, force estimates and error calculations use the unamplified fields.

## Full-test checks for the conclusions

The forward brace comparison pools squared horizontal-displacement errors over the scored brace joints in the original test cases. The [pooled brace errors](data/brace_horizontal_test_summary.csv) and [checkpoint and precision record](data/brace_horizontal_provenance.json) accompany the [brace analysis](reproduce/brace_horizontal.py). The inverse force comparison uses the same test joint, direction and applied force for the HHH and HHH+Phy estimates. The force and reaction data are in [the pooled results](data/test_load_reaction_pooled.csv) and [the case results](data/test_load_reaction_paired_cases.csv.gz). The [reproduction script](reproduce/test_load_reaction_accuracy.py) identifies the saved model exports and original FEM inputs it uses.

## Four original test layouts

Figure 16 in Section 3.5 compares forward predictions and inverse reconstructions by GNN and HHH+Phy with the FEM response on four held-out scaffolds. The [selection notes](Heldout_examples/selection_notes.md) describe how the four illustrations were chosen. Figure 9 reports the full test distributions. The [study files](Heldout_examples/README.md) and Heldout_Examples.zip include the selection method, case metrics, editable SVGs, numerical fields and reproduction scripts.

The companion sheets show the signed ground and putlog reactions calculated from the inverse estimates. Joint-level data, the plotting script and an independent check against archived FEM results accompany the sheets.

## Reading the experiment

Layout `layout_0789_lc5` was held out of training for both tasks. In the controlled study the scaffold carries self-weight and a single 1 kN downward working load at transom–ledger offset J1069. Lashing L371 transfers the load to ledger joint J497. Panel pressure is zero. Lashing L29 connects J497 on front ledger F5 to joint J77 on the standard. The four layouts in Section 3.5 and the full test distributions retain their original loads.

The ledger has nine spans, initially divided into 4, 4, 6, 4, 5, 6, 3, 4 and 4 elements. At each step the longest element in each span is split into equal halves, taking the leftmost in a tie. The original joints and material boundaries remain in place. The finest mesh has nine additional elements per span. All mesh levels share the loading point, supports, assigned member properties and spring stiffnesses. The 3.723613 kN scaffold weight is conserved. Its nodal distribution changes with subdivision.

The displacement profiles, NRMSE and NMAE use every joint in the span or ledger on the current mesh. Each joint appears once in the whole-ledger score. The ledger has 41 joints at baseline and 122 at the final refinement. All levels use the original ledger's FEM vertical displacement range of 23.348730 mm as the denominator. Higher percentages mean larger errors and can exceed 100%.

In each span or over the entire ledger, the reference RMS rigidity is the square root of the length-weighted mean of the squared assigned rigidity values. The relative RMS error divides the physical RMSE by that reference RMS and multiplies by 100. The reference RMS for the whole ledger is 0.853285 kN m². The inverse detail sheets on pages 13–22 of the companion profiles retain the NRMSE and NMAE normalized by the original whole-ledger rigidity range of 0.222446 kN m².

The assigned vertical stiffness of L29 is 44.8 kN/m. The reference net force at J1069 is −1.001783 kN, including the downward working load and the weight assigned to this joint. The ledger displacement is read at J497. Model force estimates are signed, with upward positive. The inverse displacement curves come from solving the full scaffold with the predicted properties and free-joint vertical forces. We calculate inverse equilibrium at the observed movements before solving for the reconstructed shape. For each force and moment component we average the squared normalized residuals over all eligible equations on that mesh. The sum of these means gives EQ.

## Numerical records

| File in Ledger_study/data | Contents |
|---|---|
| ledger_metrics.csv | Per-span and whole-ledger errors for every model and mesh. Whole-member rows have span equal to `all`. For inverse rigidity, `ei_rmse_knm2` is the physical RMSE, `ei_reference_rms_knm2` is the regional reference RMS and `ei_relative_rms_pct` is their ratio in percent. The table also retains the ledger-range scores `ei_nrmse_pct` and `ei_nmae_pct`. |
| ledger_profiles.csv | Observed and forward-predicted or inverse-reconstructed vertical displacement along the ledger in mm. |
| ledger_ei_profiles.csv | Assigned and predicted flexural rigidity at every ledger element. |
| ledger_points.csv | Assigned stiffness at L29 and net force at J1069, predictions, signed errors and absolute percentage errors. |
| crossing_substitutions_k09.csv | Eight FEM reconstructions using the HH or HHH predictions on the finest mesh. Each row identifies which model supplied the L29 vertical stiffness and J1069 net force. |
| ledger_spans.csv | Original boundaries and number of elements in each span at every refinement. |
| fields_k00.npz through fields_k09.npz | Whole-scaffold FEM results, network outputs, inverse solutions and balance residuals. Field names and units are documented in model_fields.md. |
| local_score_checks.json, native_graph_checks.csv | Independently reconstructed regional scores and comparisons against the original graph preprocessing. |

The exported mesh tables are in Ledger_study/geometry. The native-case checks, worked-joint evidence, MATLAB and Illustrator masters, figure provenance and active TeX sources are included in this edition. The Overleaf ZIP contains the sources and figures needed to compile the paper. The separate Ledger_Refinement_Data.zip contains the mesh study and all four manuscript plots. Earlier dated editions retain the historical experiments.

## Reproducing the ledger study

From the Ledger_study directory the following commands run against the packaged inputs. NumPy, pandas and Matplotlib are required for the figures. The drawing checks also use pypdfium2.

    python aggregate.py data geometry
    python plot_ledger.py data regenerated
    python verify_ledger_plates.py data regenerated
    python verify_models.py data native_check

For a fresh evaluation from the bundled checkpoints, follow the instructions in [Ledger_study/README.md](Ledger_study/README.md). Sections 1 and 2 of [Readme.pdf](../Readme.pdf) explain how to run the four examples and repeat the substitutions on the finest mesh.

All ten meshes represent the same scaffold and loads. Each added node provides another simulated movement observation to the inverse models.

To publish regenerated artwork with its printed figure number or stage figure files for an existing script, see [Publishing regenerated artwork](../PUBLISHING_FIGURES.md).
