# Four held-out scaffolds in Figure 16

Figure 16 compares the FEM solution, forward predictions and inverse reconstructions on four layouts shared by the two test sets. The first page shows layout_0496_lc3 and layout_0902_lc6. The second shows layout_0306_lc7 and layout_0918_lc5. Both pages include component errors, load estimates and support reactions. In the data files, A1 denotes GNN and A7 denotes HHH+Phy. The [selection notes](selection_notes.md) describe the ranking and eligibility criteria.

The scaffold and reaction panels have separate Illustrator masters in [detailed_figures](detailed_figures/). The [numbered manuscript figures](../figures/) include the print PDFs, editable masters and Illustrator_Links. The [supplementary comparison](Full_scaffold_comparisons.pdf) pairs each set of scaffold panels with its reaction plots.

The [ledger profiles](ledger_profiles/heldout_ledger_profiles.pdf) show one loaded ledger per case. For these profiles the displacement RMSE in millimetres covers all distinct joints on that ledger. GNN gives the closer inverse reconstruction on the selected ledgers of layouts 0902 and 0918. Figure 16 instead reports vertical displacement NRMSE across the whole scaffold, where GNN is closer only on layout 0902. The ledger errors are in [the ledger audit](data/heldout_ledger_profiles_audit.csv).

## Reading the comparison

The FEM reference is the archived solution for the combination of self-weight, working load and impact. Working forces include platform pressure converted to equivalent nodal forces. The orthographic view uses the original scaffold projection with 25 degrees of azimuth and 15 degrees of elevation. In-plane translations in the FEM, prediction and reconstruction drawings are magnified by a factor of 20. Ground pins are marked by open triangles. Arrow length uses a separate common scale on both pages. Only working and impact forces are drawn. Where both act at one joint, their arrow tips are separated slightly on the page for legibility.

Rows beneath the model shapes give component errors in the order printed. Motion errors compare a forward prediction or an inverse FEM reconstruction with the same recorded movements. EI, KUz and Sz compare directly predicted flexural rigidity, vertical lashing stiffness and vertical net nodal force with their respective references. Each NRMSE is 100 times the RMSE over eligible observations on that scaffold divided by the full test range of the component. The marked joint in each reference panel carries the largest applied working-plus-impact force in that layout. The force row shows its downward magnitude in kN for the reference and inverse estimates. The local motion colours combine eligible displacement and rotation errors relative to the corresponding reference RMS movements within that layout. The upper colour limit is 100%. The error band uses 42% opacity, as in the controlled-load comparisons. EQ is the dimensionless equilibrium score from the manuscript. Inverse EQ is evaluated at the observed movements, before the FEM reconstruction.

At a vertically unrestrained joint, subtracting signed nodal self-weight from predicted net force gives an estimate of the combined working and impact force. A reaction also contributes to net force at a vertical restraint. The paired load arrows therefore use free vertical coordinates. The two arrows at a joint share the same reference position and are offset slightly across the page so their lengths can be compared. Upward is positive. The signed force errors for loaded and unloaded joints remain available in the archived metrics.

## Figure files

The detailed vector PDFs are in `detailed_figures` and the corresponding SVGs are in `artwork`. The four compressed NPZs contain the joint, member and lashing identifiers and coordinates, connectivity, scoring masks, assigned and predicted fields, FEM movements, both reconstructed shapes and the scores printed in the figures. The file example_metrics.csv lists all plotted scores and applied-force diagnostics. The checkpoints.csv file records the weights used by the inference initializer. The original test comparisons and independent checks are in archive_check.csv, original_load_audit.csv, archived_reconstructed_nrmse.csv and field_audit.csv.

To regenerate and check the two detailed comparison sheets from the included arrays, run these commands in the Heldout_examples directory with NumPy, pandas, Matplotlib and pypdfium2 installed. The script uses the same scaffold projection as Figures 10 and 11. The Illustrator masters contain the final layout and typography.

    python plot_heldout_examples.py data regenerated --selection data/selected_cases.csv
    python verify_example_plots.py data regenerated

To re-extract the arrays, use the project's PyTorch environment, the native dataset, the archived prediction exports and the Final_Models checkpoints. Run from the Heldout_examples directory of the full manuscript edition. Replace WORKSPACE with the v25 project path and DATASET with its sibling DATASET path. The original forward GNN evaluation uses CUDA precision. The inverse beams, links and forces come from the saved prediction exports.

    python select_examples.py ../data DATASET selection_rerun
    python extract_test_examples.py --workspace WORKSPACE --edition .. --selected data/selected_cases.csv --output fields_rerun

For an independent check, replace INVERSE_MODELS with the original Final_Models/inverse directory. These scripts read the original geometry and saved member, lashing and nodal force predictions, reconstruct each scaffold a second time and compare the results with the figure fields. Their output tables are already included in data.

    python check_original_forces.py data/selected_cases.csv DATASET INVERSE_MODELS data/original_load_audit.csv
    python check_saved_reconstructions.py WORKSPACE data/selected_cases.csv ../data data/archived_reconstructed_nrmse.csv
    python verify_fields.py DATASET ../data data data data/field_audit.csv

## Ground and putlog reactions

The reaction panels in Full_scaffold_comparisons.pdf show each vertical ground reaction in kN and each horizontal putlog reaction along x in N. The plots follow the scaffold from left to right. The outermost points in each base plot are the two brace feet. Between them the standard bases alternate front and back, starting with J1 and J2 at the left, then J3 and J4 at the next position. Putlogs at a common horizontal position run from bottom to top. The FEM line, open GNN circles and HHH+Phy crosses refer to the same restrained coordinates. Subtracting the known external force from the directly predicted net force gives the predicted reaction. Out-of-plane reactions are outside the two force outputs. The joint values and case RMSEs are in data/heldout_reactions.csv and data/heldout_reaction_rmse.csv. Run plot_reactions.py from this edition to generate the plots. The companion verify_reactions.py checks them against the archived FEM and model exports.

Numbers on the horizontal axes identify the joints in the FEM data. The circle and cross below each plot give the GNN and HHH+Phy NRMSE, respectively. Bold type marks the smaller error. For each layout and reaction component, divide the RMSE across its restrained joints by the range of the corresponding net force on the full inverse test set and multiply by 100. The denominators are 34.605397 kN for the bases and 1.043693 kN for the putlogs. Both numerator and denominator use kN, even though the putlog plots display N.

The [reaction error file](data/heldout_reaction_errors.csv) gives the two NRMSEs, the joint with each model's largest absolute error and the other model's absolute error at that joint. The CSV stores all forces in kN. Multiply by 1,000 for the putlog errors in N in Section 3.5. The largest absolute errors in the four illustrated cases all occurred on layout 0306. These comparisons describe the selected cases.

To publish regenerated artwork with its printed figure number or stage figure files for an existing script, see `PUBLISHING_FIGURES.md` in the supplementary directory or at the top of the standalone study archive.

In Figure 16(a,b), the four inverse scaffold views are linked vector panels. Keep Figure_16_heldout_comparison_a_vector_panels.pdf beside the Illustrator master when moving the figure. Each page of the companion contains one inverse view. The scaffold groups can be resized in the master, where the score labels and their backgrounds are editable. Illustrator 30.3 can reach its stack limit when exporting both rows together. The complete print PDF is supplied. After editing the master, exporting the two layout rows separately is the tested fallback.
