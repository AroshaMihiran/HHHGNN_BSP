# Mesh refinement of loaded ledger F5, layout 0789

The manuscript follows the same nine spans from their original 40 elements to 121 elements. Figures 12 and 13 show the vertical displacement and prediction or reconstruction error. Figure 14 compares the whole-ledger errors. Figure 15 follows the nine span rigidities, the stiffness of L29 and the force at J1069. The detailed values for each model and span appear in the 22-page profile atlas at figures/ledger_mesh_atlas.pdf.

## Reading the experiment

The scaffold is layout_0789_lc5, a geometry held out in both tasks. A 1 kN working force acts downwards at transom joint J1069 in addition to self-weight. L371 ties the vertical movement of this joint to that of ledger joint J497 at the same crossing. L29 connects J497 to standard joint J77 with finite vertical stiffness. The force is evaluated at J1069. The reported ledger displacement includes J497 once, with no extra observation at the transom. Panel pressure is zero throughout the illustrated comparisons. The published test distributions use the original archived loads.

The ledger has nine spans, initially divided into 4, 4, 6, 4, 5, 6, 3, 4 and 4 elements. At each step one element is split in each span. The original joints and material boundaries remain in place. The finest mesh has nine additional elements per span. All mesh levels share the loading point, supports, assigned member properties and spring stiffnesses. The 3.723613 kN scaffold weight is conserved. Its nodal distribution changes with subdivision.

The displacement profiles, NRMSE and NMAE use every joint in the span or ledger on the current mesh. Each joint appears once in the whole-ledger score. The ledger has 41 joints at baseline and 122 at the final refinement. All levels use the original ledger's FEM vertical displacement range of 23.348730 mm as the denominator. Higher percentages mean larger errors and can exceed 100%.

In each span or over the entire ledger, the reference RMS rigidity is the square root of the length-weighted mean of the squared assigned rigidity values. The relative RMS error divides the physical RMSE by that reference RMS and multiplies by 100. The reference RMS for the whole ledger is 0.853285 kN m². The inverse detail sheets on pages 13–22 of the companion profiles retain the NRMSE and NMAE normalized by the original whole-ledger rigidity range of 0.222446 kN m².

The assigned vertical stiffness of L29 is 44.8 kN/m. The reference force at J1069 includes the downward working force and the joint's share of gravity. Model force estimates are signed, with upward positive. The inverse displacement curves come from solving the full scaffold with the predicted properties and free-joint vertical forces. Its diagnostic equilibrium loss is calculated using the original observed movements and the predictions, before that solve. The score is the sum of component-wise means of squared normalized residuals of eligible equilibrium equations. Each refinement uses all eligible equations at the current mesh density.

## Numerical records

| File in Ledger_study/data | Contents |
|---|---|
| ledger_metrics.csv | Per-span and whole-ledger errors for every model and mesh. Whole-member rows have span equal to `all`. For inverse rigidity, `ei_rmse_knm2` is the physical RMSE, `ei_reference_rms_knm2` is the regional reference RMS and `ei_relative_rms_pct` is their ratio in percent. The table also retains the ledger-range scores `ei_nrmse_pct` and `ei_nmae_pct`. |
| ledger_profiles.csv | Observed and forward-predicted or inverse-reconstructed vertical displacement along the ledger in mm. |
| ledger_ei_profiles.csv | Assigned and predicted flexural rigidity at every ledger element. |
| ledger_points.csv | Assigned stiffness at L29 and net force at transom joint J1069, predictions, signed errors and absolute percentage errors. |
| crossing_substitutions_k09.csv | Eight FEM reconstructions using the HH or HHH predictions on the finest mesh. Each row identifies which model supplied the L29 vertical stiffness and J1069 net force. |
| ledger_spans.csv | Original boundaries and number of elements in each span at every refinement. |
| fields_k00.npz through fields_k09.npz | Whole-scaffold FEM results, network outputs, inverse solutions and balance residuals. Field names and units are documented in model_fields.md. |
| local_score_checks.json, native_graph_checks.csv | Independently reconstructed regional scores and comparisons against the original graph preprocessing. |

## Reproduce the manuscript study

Install the reviewer environment from Supplementary_Materials/requirements.txt. In a terminal, change to Supplementary_Materials/manuscript_studies/Ledger_study. All commands below use paths relative to this directory. A separate folder named replayed collects your results.

To rebuild all ten meshes from the original 0789 input files and evaluate the five forward and five inverse models, run

    python mesh_ledger.py replayed/geometry --export-meshes
    python replay_portable.py --geometry replayed/geometry --output replayed/data

The original six source CSVs and the recorded split are under geometry/source_layout. The archived inputs for each controlled mesh are under geometry/meshes. Omitting --geometry uses these archived controlled meshes. Each level receives its own FEM reference solution and the unchanged ten study checkpoints. Every inverse model receives the three observed movements at every joint of that mesh. The script then reconstructs the full scaffold by FEM, exports node/element/lashing fields, calculates the 1,000 regional records and checks their model ordering and numerical values against the archived study. Each model can be evaluated on CPU. The complete supplement is required for its weights and solver. If the study is placed elsewhere, pass the Supplementary_Materials directory via --supplement.

To calculate only the regional scores from the archived fields, run

    python replay_portable.py --from-archive --output replayed/archived

To repeat the eight local substitution solves on the finest mesh, including the two unmodified HH and HHH reconstructions, run

    python crossing_substitutions.py --output replayed/crossing_substitutions.csv

The default uses the study's archived predictions. To repeat the same solves using your fresh predictions, run

    python crossing_substitutions.py --data replayed/data --output replayed/crossing_substitutions_fresh.csv

To draw the four manuscript figures and the complete profile atlas from the results, run

    python plot_ledger.py replayed/data replayed/figures

The following optional check reads back the plotted values and the numbers in the atlas. It also requires pypdfium2.

    python -m pip install pypdfium2
    python verify_ledger_plates.py replayed/data replayed/figures

The script run_models.py in this directory preserves the original author-side evaluation code. The portable entry point for this study is **replay_portable.py**. All ten meshes use a single prescribed geometry, material assignment and loading condition. Repeating the experiment tests the reported scores under refinement on that scaffold.

To publish regenerated artwork with its printed figure number or stage figure files for an existing script, see `PUBLISHING_FIGURES.md` in the supplementary directory or at the top of the standalone study archive.
