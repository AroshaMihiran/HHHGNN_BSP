# Accuracy, training and computational cost

The four parity figures cover 50 checkpoint–target combinations. Every native test observation eligible under the original supervision masks contributes to the corresponding density. A1 denotes GNN, A3 denotes H (beams and lashings), A4 denotes HH (with spans), A5 denotes HHH (with spans and continuous members) and A7 denotes HHH+Phy (HHH trained with the equilibrium penalty).

## Redraw the figures

Run these commands from the evidence directory using Python, NumPy, pandas and Matplotlib.

    python scripts/plot_accuracy.py
    python scripts/plot_learning.py
    python scripts/plot_epoch_diagnostics.py data figures --guide
    python scripts/check_epoch_diagnostics.py data
    python scripts/check_evidence.py

The plotting commands redraw the figures from the supplied observations. The final command checks the ZIPs, all 50 observation totals and the timing calculations. Titles use DejaVu Serif. Other labels use Times New Roman where installed, with STIXGeneral as a fallback on other systems. The supplied PDFs embed the fonts used on the authors' workstation.

| Data in the data folder | Meaning |
|---|---|
| forward_parity_cells.npz, inverse_parity_cells.npz | Complete two-dimensional counts for each model and target. Reference values are on the first axis. The entries ending in _edges give the common transformed bin boundaries for that target. |
| forward_parity_metrics.csv, inverse_parity_metrics.csv | Per-target population, unit, RMSE, MAE, NRMSE and coefficient of determination. The last two columns quantify differences against the independent replay used for the manuscript tables. |
| split_accuracy.csv, scaffold_case_splits.csv | Pooled training, validation and test scores on the original meshes and the corresponding task-specific case assignments. |
| training_curves.csv, training_curves_provenance.csv, checkpoints.json | Per-epoch training and validation histories, selected checkpoints, loss-history fingerprints and exact inference-weight identifiers. |
| normalized_native_cases.csv.gz, native_inverse_cases.csv.gz, vertical_spring_case_errors.csv.gz | Native-mesh case-level errors and equilibrium scores. Stiffness columns in native_inverse_cases.csv.gz use the original export's natural-log scale. Physical-unit stiffness errors are in the parity and split tables. |
| test_load_reaction_*, brace_horizontal_test_*, ledger_refinement_winners.csv | Group-specific errors at load and reaction sites, longitudinal movement of brace joints, and model rankings at each mesh increment. The four illustrated cases and final loaded-ledger study have separate companion archives next to the manuscript. |
| training_costs.csv, runtime_environment.csv, runtime_summary.csv, case_costs.csv, ten_checkpoint_pass*.csv | Recorded training times and computing resources, raw timing repetitions, CPU FEM and graph costs, and the separately timed all-model GPU passes. |

To recollect the parity cells from the source project, run the following in the CUDA-enabled PyTorch environment. PROJECT contains core/ and models/Final_Models/, including the full original per-entity exports. FORWARD_CACHE contains the original unnormalized forward graphs. The collector replays the forward GNN, H and HH and reads original predictions for the remaining seven model/task combinations. The split and supervision populations are checked. Rendering the supplied NPZ cells does not require the raw data or a GPU.

    python scripts/collect_accuracy.py forward PROJECT FORWARD_CACHE
    python scripts/collect_accuracy.py inverse PROJECT FORWARD_CACHE
    python scripts/time_checkpoint_passes.py PROJECT FORWARD_CACHE

The all-model timing command also reads the original inverse graph cache. To repeat the original workflow benchmark, run scripts/benchmark_cost.py with PROJECT, RAW_DATASET, FORWARD_CACHE and a new output directory as its four arguments. The FEM workflow assembles and factorizes once, solves four basic load vectors and forms eight combinations. One forward pass predicts one gravity combination. Graph preparation, prediction and optional inverse reconstruction are separate operations. There is no historical timing for production of the entire dataset or benchmark against an iterative inverse procedure.

The lossless archived inputs for the reference illustrations are in archives/nov25_cases.zip. Sections 1 and 2 of the guide describe how to run the four illustrated original test cases and the controlled loaded-ledger study using the bundled inputs and checkpoints.

See data/epoch_diagnostic_coverage.csv for the quantities recorded during training. The ten original histories are in data/original_training_histories.zip. The five forward checkpoint scores use data/forward_validation_checkpoint_eq.csv.gz and the batch aggregation specified in the figure caption. data/forward_boundary_histories.csv holds the recorded ground-support and putlog penalties.

The inverse validation equilibrium at each model’s selected checkpoint is recorded in data/inverse_validation_checkpoint_eq_summary.csv. The raw per-epoch values are in the original training histories.

To publish regenerated artwork with its printed figure number or stage figure files for an existing script, see [Publishing regenerated artwork](../PUBLISHING_FIGURES.md).
