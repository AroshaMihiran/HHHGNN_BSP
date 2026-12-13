# Bamboo scaffold prediction and inverse identification

Supplementary materials for *Hierarchical Heterogeneous Hypergraph Learning for Forward Response Prediction and Inverse Identification of Bamboo Scaffolds*.

**[Open Readme.pdf](Supplementary_Materials/Readme.pdf)** · [Browse all materials](Supplementary_Materials/) · [Run the models](Supplementary_Materials/RUN_MODELS.md)

The forward models predict joint displacements and rotations from the scaffold geometry, properties and loads. The inverse models estimate member rigidities, lashing stiffnesses and nodal forces from simulated joint movements. A finite-element analysis then gives the deformed shape implied by those estimates.

## Find the evidence

The section numbers below refer to [Readme.pdf](Supplementary_Materials/Readme.pdf), which describes the folders and explains how to run the examples. The PDFs and tables can be read without installing software.

| Guide | Question | Files |
| --- | --- | --- |
| §1 · pp. 1–2 | How do the predictions compare with the finite-element solution? | [Four scaffold comparisons](Supplementary_Materials/manuscript_studies/Heldout_examples/Full_scaffold_comparisons.pdf) · [Example inputs](Supplementary_Materials/examples/) · [Layout 0496 outputs](Supplementary_Materials/examples/preview_0496/) |
| §2 · p. 3 | What changes when the same nine ledger spans are refined? | [Profiles for all ten meshes](Supplementary_Materials/manuscript_studies/Ledger_Refinement_Profiles.pdf) · [Refinement and local substitution checks](Supplementary_Materials/manuscript_studies/Ledger_study/README.md) |
| §3 · pp. 4–10 | How accurate are the models across the original test sets? | [Forward scores](Supplementary_Materials/evidence/data/forward_parity_metrics.csv) · [Inverse scores](Supplementary_Materials/evidence/data/inverse_parity_metrics.csv) · [Training curves](Supplementary_Materials/evidence/data/training_curves.csv) · [Plots and checks](Supplementary_Materials/evidence/README.md) |
| §4 · p. 10 | How much time did training and prediction take? | [Training costs](Supplementary_Materials/evidence/data/training_costs.csv) · [Timing summary](Supplementary_Materials/evidence/data/runtime_summary.csv) · [Computing environment](Supplementary_Materials/evidence/data/runtime_environment.csv) |

The four [illustrative layouts](Supplementary_Materials/manuscript_studies/Heldout_examples/selection_notes.md) are shared by both test sets. The accuracy tables cover all 1,393 forward and 1,418 inverse test cases. The mesh study follows a separate layout, 0789, under a 1 kN downward working load at transom–ledger offset J1069 and self-weight. Lashing L371 transfers the load to J497 on the ledger, which grows from 40 to 121 elements.

## Reproduce a prediction

Download or clone the repository with its folder structure intact. Follow the [Python setup instructions](Supplementary_Materials/RUN_MODELS.md#install-the-environment) first. From the repository root, run

```sh
cd Supplementary_Materials
python run_models.py --layout examples/layout_0496_lc3 --models all --output results/0496
python verify_outputs.py --case layout_0496_lc3 --results results/0496
```

This runs five forward and five inverse models on the CPU. Open `results/0496` to compare forward predictions, inverse reconstructions and identified properties. The last command checks 40 results against the archived values. To check the supplied example without running inference, use `--results examples/preview_0496` in the last command.

| Model | Relations and training |
| --- | --- |
| GNN | Local graph baseline |
| H | Separate beam and lashing relations |
| HH | H with span groups |
| HHH | HH with continuous-member groups |
| HHH+Phy | HHH trained with an additional equilibrium penalty |

The [model definitions and solver](Supplementary_Materials/code/) and [trained models](Supplementary_Materials/models/) support these examples and the [ledger replay](Supplementary_Materials/manuscript_studies/Ledger_study/README.md). The [archived data and scripts](Supplementary_Materials/evidence/) support checks of the reported distributions and timings. Retraining or repeating inference on every case requires the original project and complete dataset, which are outside this repository.

## Figures and file integrity

The [study index](Supplementary_Materials/manuscript_studies/README.md) connects the manuscript figures to their data. See the [figure register](Supplementary_Materials/manuscript_studies/figures/FIGURES.csv) for the numbered artwork and [editing notes](Supplementary_Materials/manuscript_studies/figures/EDITING.md) for the Illustrator and equation sources.

The [SHA-256 manifest](Supplementary_Materials/SHA256SUMS.csv) lists each distributed file under `Supplementary_Materials/` except the manifest itself. Run `python verify_package.py` from the repository root to check the files with the Python standard library.
