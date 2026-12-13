# Worked scaffold and joint figures

Both figures use the native three-dimensional FEM mesh of layout 0789, case 5, with a downward working force of 1.00 kN on J497 and the exported nodal self-weight. All panel pressures, impacts and wind forces are zero. Panels (a), (b) and (d) share the original orthographic basis at 25 degrees azimuth and 15 degrees elevation. Both scaffold faces and the transoms are drawn from the actual three-dimensional coordinates. The load view emphasises the loaded front ledger F5. The FEM shape in (b) is obtained by magnifying all three translations twentyfold before projecting the displaced coordinates. Colour gives signed vertical FEM displacement in millimetres. Its dotted centrelines trace the complete original geometry. The two end markers on the leader locate the deformed endpoints J77 and J497 of lashing L29. The enlarged spring identifies L29 and J1361 marks the front brace's largest downward movement. Panel (c) shows unamplified FEM motion at the 41 joints along F5, ordered by undeformed X coordinate. A dotted line and circle identify J497 in each profile. Horizontal displacement is in micrometres, vertical displacement in millimetres and rotation in milliradians. Panel (d) maps all 1,168 assigned beam-element properties onto the original 3D scaffold. The three independent linear scales run from the observed minima to the observed maxima for elastic modulus (GPa), outer diameter (mm) and wall thickness (mm). Each element takes its own assigned value. The second figure preserves the author's crossing diagram and attaches the calculated signed actions to the two joint free bodies. Its PDF and SVG contain vector paths. The layered Illustrator master retains editable text.

Figure 7(a) labels J497 at the 1 kN load arrow and identifies the loaded ledger F5. Its coordinate arrows use the same orthographic projection as the scaffold. The circled cross in Figure 8(a) indicates the positive Y direction into the page. Figure 8 marks the beam-end direction beside the signed action in all three balances. The corresponding direction keys are below (b), above (a), left (l) and right (r).

## Drawing files

The MATLAB display arrays are in `data/worked_scaffold_fields.mat`. Open `figures/Figure_7_worked_scaffold_case.fig` in MATLAB to edit the plotted objects. From the edition folder, rebuild the editable FIG, vector PDF and SVG, and PNG with MATLAB R2026a:

    addpath('reproduce')
    worked_scaffold_matlab('data/worked_scaffold_fields.mat','regenerated')

From the same folder, the source-field verification checks plotted geometry, signed displacement colours, response profiles and physical property colours against the original k00 FEM tables:

    python reproduce/verify_worked_scaffold.py Ledger_study/geometry/meshes/k00 figures

The signed crossing actions and displacements are in `data/worked_joint_actions.csv` and `data/worked_case_audit.json`. Run `reproduce/draw_lashing_balance.jsx` in Adobe Illustrator to make `figures/illustrator/Figure_8_worked_lashing_balance.ai`. The script uses the two data files and Times New Roman. The AI master contains a PDF-compatible vector page. For LaTeX inclusion, remove only its always-visible layer wrappers and verify visually identical pixels:

    python reproduce/prepare_lashing_pdf.py figures/illustrator/Figure_8_worked_lashing_balance.ai figures/Figure_8_worked_lashing_balance.pdf
    python reproduce/check_lashing_export.py figures/Figure_8_worked_lashing_balance.pdf data
    python reproduce/export_balance_svg.py figures/Figure_8_worked_lashing_balance.pdf figures/Figure_8_worked_lashing_balance.svg

The first two commands require pypdf, NumPy and pypdfium2. The separate SVG export uses PyMuPDF and NumPy. Rendering the published SVG and PDF at the same size gave a mean channel difference of 1.31 on the 0–255 scale. A separate two-page TeX proof checked both figures for visible line work, labels and signed force values against the independent PDF renders. The proof can be repeated using `python reproduce/verify_inclusion.py figures TECTONIC_EXECUTABLE TECTONIC_CACHE`.

## Independent FEM calculation

From the project directory containing `BSP_Fem_Solver.py`, set `BSP_MODEL_WORKSPACE` to that directory and `BSP_DATASET_DIR` to the original DATASET folder. Use the generator and original solver to create the pressure-free input tables, verify both finite-element solutions at every mesh, and produce the native joint and beam actions. The example uses the script paths relative to the edition.

    python reproduce/mesh_ledger.py regenerated/geometry --export-meshes
    python reproduce/check_reference.py WORKSPACE regenerated/geometry/meshes regenerated/checks
    python reproduce/worked_scaffold.py --workspace WORKSPACE --reference regenerated/geometry/meshes/k00 --out regenerated/checks

The check runs the original six-degree-of-freedom Timoshenko solver and the independently vectorized assembly with the same 1 kN point force and gravity. The largest vertical reaction imbalance across the ten meshes is 1.36 × 10⁻⁷ kN and the largest difference in vertical displacement between solvers is below 4.8 × 10⁻⁷ mm. All six signed equations for the two worked joints balance within 5 × 10⁻⁸ kN or kN m. Repeating the solve with only the point load changes vertical displacements at original joints by at most 6.6 × 10⁻⁶ mm through refinement. With gravity, redistribution of the lumped beam weight causes changes up to 0.0107 mm. The archived total gravity is 3.723613 kN. Across refinements its drift remains below 9 × 10⁻¹⁶ kN and its first-moment drift below 4 × 10⁻¹⁵ kN m.

The numerical and production evidence is in `data/FEM_mesh_replay.csv`, `data/worked_joint_actions.csv`, `data/worked_case_audit.json`, the image source paths above and the input and figure SHA-256 registers. The drawing of L29 accounts for the other lashing at the same ledger joint, L371. The working force is applied to the ledger side, J497, while J1069 remains the other endpoint of the transom lashing.

The local model comparison uses `Ledger_study/data/fields_k00.npz`. For both supervised endpoints of L29, take the magnitude of the difference of column 1 (zero-based) of each `forward_direct_A*` movement array and multiply by 1000 to convert m to mm. For the inverse estimates read column 1 of the matching `inverse_link_A*` array at `link_ids == 'L29'`. A kN/m is numerically equal to a N/mm. Independent archived outputs in `Ledger_study/native_check/fields_k00.npz` reproduce these results.

| Model | Vertical deformation (mm) | Vertical stiffness (N/mm) |
| --- | ---: | ---: |
| FEM | 20.556 | 44.80 |
| GNN | 19.00 | 55.35 |
| H | 23.19 | 57.59 |
| HH | 20.45 | 56.24 |
| HHH | 19.11 | 54.18 |
| HHH+Phy | 20.94 | 58.23 |


## Preparing the print lettering

The MATLAB figure and layered Illustrator master retain editable geometry and labels. Regenerate the vector exports with worked_scaffold_matlab.m and draw_lashing_balance.jsx. Pass the PDF-compatible Illustrator master through prepare_lashing_pdf.py first. Both native drawings use Times New Roman for body labels. The distributed publication_lettering.py applies the embedded DejaVu Serif Bold heading face using PyMuPDF and the DejaVuSerif-Bold.ttf file. Supply distinct native and published filenames. For MATLAB also supply the source and final SVG paths. The MATLAB SVG retains live labels, original element polylines and colour values. Use export_balance_svg.py on the finalized Illustrator PDF to generate an SVG with editable headings and labels. In Figure 8 the dashed black rules separate the beam-action headings and their values.
