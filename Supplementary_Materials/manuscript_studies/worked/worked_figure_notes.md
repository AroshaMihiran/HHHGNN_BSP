# Worked scaffold and joint figures

## Load path in layout 0789

The controlled case uses the original mesh of layout 0789, case 5. A downward working load of 1.00 kN acts at the transom–ledger offset J1069. The self-weight of the scaffold is 3.723613 kN. Panel pressures, impacts and wind loads are zero.

The working load and the 1.783 N nodal weight at J1069 act on the transom side of lashing L371. The transom supplies an upward force of 0.682 N at this joint. L371 transfers 1,001.101 N downwards to joint J497 on front ledger F5. At J497, this force and the 1.161 N nodal weight are balanced by the left and right ledger segments and by lashing L29, which connects the ledger to the standard at J77. The corresponding upward forces are 46.510, 34.838 and 920.913 N. The values are rounded independently.

## Reading the figures

In Figure 7, panels (a), (b) and (d) show the same orthographic view at an azimuth of 25° and an elevation of 15°. The arrow in (a) locates the load at J1069. The dark line identifies ledger F5. The coordinates of J1069 and J497 coincide in the FEM representation, although the two joints have separate records in the equations of equilibrium.

Panel (b) magnifies the three FEM translations twentyfold. Colour gives the signed vertical displacement in millimetres, and dotted lines show the original scaffold. The enlarged spring marks L29 and the two endpoints of the leader locate J77 and J497 in the deformed configuration. J1361 is the point of greatest downward movement on the front brace. Panel (c) gives the unamplified horizontal displacement, vertical displacement and rotation about the Y axis at the 41 joints along F5, ordered by their original X coordinate. The circle in each profile locates J497. Panel (d) shows the elastic modulus, outer diameter and wall thickness assigned to each of the 1,168 beam elements. Each colour scale spans the corresponding range of assigned values.

Figure 8 resolves the actions on the two ends of L29. The circled cross denotes the positive Y direction into the page. The beam directions are below (b), above (a), left (l) and right (r). The applied action at each of J497 and J77 is its own nodal weight. The vertical action of L371 on J497 already accounts for the force transferred from J1069. The force and moment records for all three joints are in `data/worked_joint_actions.csv`, with loads, properties and displacements in `data/worked_case_audit.json`.

## Finite-element checks

Run the following commands from `manuscript_studies`. The geometry script reads the source layout in `Ledger_study/geometry/source_layout`. The reference solver is in the supplementary `code` directory. The independent vectorized assembly is in `reproduce/fast_fem.py`.

    python reproduce/mesh_ledger.py regenerated/geometry --export-meshes
    python reproduce/check_reference.py ../code regenerated/geometry/meshes regenerated/checks
    python reproduce/worked_scaffold.py --workspace ../code --reference regenerated/geometry/meshes/k00 --out regenerated/checks

Across the ten meshes, the vertical reaction imbalance is below 1.36 × 10⁻⁷ kN and the two solvers agree on vertical displacements to within 4.5 × 10⁻⁷ mm. The largest absolute residual in the six equilibrium equations at each of the three joints is below 2.8 × 10⁻⁸ kN for forces or kN m for moments. With the point load alone, the vertical displacement at any original joint differs from its original-mesh value by at most 6.6 × 10⁻⁶ mm. Including gravity raises this bound to 0.0107 mm as the lumped member weights are redistributed. Across the ten meshes, the total weight varies by less than 9 × 10⁻¹⁶ kN and its first moments by less than 4 × 10⁻¹⁵ kN m. See `data/FEM_mesh_replay.csv` and the geometry audits in `Ledger_study/geometry`.

## Local model comparison

For the forward models, the deformation of L29 is the absolute difference between the predicted vertical displacements at J77 and J497. Multiply the difference in metres by 1,000 to obtain millimetres. For the inverse models, read the vertical stiffness assigned to L29. A stiffness of 1 kN/m equals 1 N/mm. The two quantities therefore come from separate predictions.

| Model | Forward deformation (mm) | Inverse stiffness (N/mm) |
| --- | ---: | ---: |
| FEM reference | 20.556 | 44.80 |
| GNN | 20.635 | 46.21 |
| H | 22.109 | 47.35 |
| HH | 18.699 | 48.45 |
| HHH | 19.123 | 43.06 |
| HHH+Phy | 19.295 | 45.86 |

In `Ledger_study/data/fields_k00.npz`, use the second column of each `forward_direct_A*` movement array for the deformation and the second column of the corresponding `inverse_link_A*` array at `link_ids == 'L29'` for stiffness. The independent outputs in `Ledger_study/native_check/fields_k00.npz` agree for all five models. The local scores are in `data/spatial_loaded_lashing_and_brace.csv`.

## Figure files and verification

Open `figures/Figure_7_worked_scaffold_case.fig` in MATLAB to edit the plotted objects. The following MATLAB R2026a commands recreate the native drawing from the saved display arrays. To rebuild those arrays from the FEM tables, replace the first argument with `'Ledger_study/geometry/meshes/k00'`.

    addpath('reproduce')
    worked_scaffold_matlab('data/worked_scaffold_fields.mat','regenerated')

The print script uses the native vector exports, DejaVu Serif Bold for headings and Times New Roman for body labels. It also marks L29 and extends the six profile axes. The verification script checks the plotted coordinates, displacement colours, profiles and material property maps against the native FEM tables.

    python reproduce/print_worked_scaffold.py regenerated regenerated/print ../figure_fonts/DejaVuSerif-Bold.ttf
    python reproduce/verify_worked_scaffold.py Ledger_study/geometry/meshes/k00 regenerated/print

For Figure 8, run `reproduce/draw_lashing_balance.jsx` in Adobe Illustrator to refresh the numerical labels in the matching numbered Illustrator master. The script preserves the artboard, direction of the plotted actions and editable vectors. Labels use Times New Roman and headings use Times New Roman Bold. The following commands prepare the print PDF from the PDF-compatible master, check its actions and export the SVG.

    python reproduce/prepare_lashing_pdf.py figures/illustrator/Figure_8_worked_lashing_balance.ai figures/Figure_8_worked_lashing_balance.pdf
    python reproduce/check_lashing_export.py figures/Figure_8_worked_lashing_balance.pdf data
    python reproduce/export_balance_svg.py figures/Figure_8_worked_lashing_balance.pdf figures/Figure_8_worked_lashing_balance.svg

The two-page inclusion test checks both figures in a rendered TeX document. Supply the local Tectonic executable and cache paths.

    python reproduce/verify_inclusion.py figures TECTONIC_EXECUTABLE TECTONIC_CACHE

