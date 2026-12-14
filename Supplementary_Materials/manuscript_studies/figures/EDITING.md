# Editing a figure in Illustrator

Open the .ai file with the same name as the published figure PDF. FIGURES.csv matches each file to its printed figure number. For Figure 16, edit Figure_16_heldout_comparison_a.ai and Figure_16_heldout_comparison_b.ai for the scaffold panels on pages 23 and 24. Edit Figure_16_heldout_reactions_a.ai and Figure_16_heldout_reactions_b.ai for the reaction strips below them. Save each revised print PDF under its existing name to update the corresponding panel when compiling the paper.

The illustrator/ subfolder also holds the original author-created Illustrator drawings. The same-named .ai files beside the print PDFs match this edition.

Some mathematical symbols are individual vector paths. Geometry PDFs from the previous editing workflow are available in Illustrator_Links.

For a formula with a fraction, subscript or matrix, edit its .tex file in equations/ and compile it with XeLaTeX or Tectonic. In Illustrator choose **File > Place** to insert the resulting PDF, or replace a previously placed equation with the Links panel. The .svg version contains outlined vector glyphs, so it can also be ungrouped to move individual symbols without installing the math fonts. The typeset formula is edited most directly in the companion TeX source. The native authoring files and figure-production scripts are in the supplementary manuscript_studies directory.

To update the paper after editing, save the Illustrator master and export a PDF with the same filename and artboard size as its LaTeX figure. The [figure register](FIGURES.csv) lists the PDF names used in the manuscript. The manuscript LaTeX project is separate from this repository. Numeric curves and fields can also be regenerated from the archived data with their plotting scripts.

Use `Figure_<number>_<name>` for artwork and its editable companions. Use the printed number, including appendix and supplement prefixes. For example, `Figure_16_heldout_comparison_a.ai` and `Figure_16_heldout_comparison_a.pdf` are the editable master and the manuscript export for the same panels.

Keep figure headings and labels as editable text. Use the face, weight and point size of the printed figure, including DejaVu Serif for panel headings and STIX General for mathematical labels where used. The [figure fonts and licences](../../figure_fonts/) are included for editing on another computer.

## Editing individual objects

To resize a complete scaffold, use **Selection (V)** and select its group in the Layers panel. In Figure 4 the renders are on the **Scaffold illustrations** layer. In Figure 5, expand **(a) Scaffold and ledger** and select **Scaffold select this group to resize**. Drag a corner handle, holding Shift to preserve the proportions. If the handles are hidden, choose **View → Show Bounding Box**. Each output on **(c) Prediction heads** is a group containing one feature cell and its separate label. Select the bands on the enlarged ledger in panel (a) to edit the four elements, the two spans or the continuous member. The scaffold and its lashing symbols remain separately editable.

Use **Direct Selection (A)** to edit an individual curve or path. Double-click a group to work inside it, or use **Type (T)** to edit a label. The original Blender renderings can be scaled as embedded images. The vector projections can also be edited one path at a time.

For Figures 1, 2 and 4, edit the three-dimensional geometry or camera in the original Blender scenes. On the author’s workstation these are under `Downloads/paper_updated_withallfiles/manuscript/Blenderfigure/renders/`. Figure 1 uses `physical.blend`, the `detail_*.blend` connection views and the `load_*.blend` load views. Figure 2 uses `physical.blend`, `fem.blend`, `fem_deformed_figure1.blend` and the four forward and inverse scenes in `qualitative/`. Figure 4 uses `physical.blend`, `fem_links_offsets.blend` and the connection views from Figure 1.

In Figure 16(a,b), the four inverse scaffold views are linked vector panels. Keep Figure_16_heldout_comparison_a_vector_panels.pdf beside the Illustrator master when moving the figure. Each page of the companion contains one inverse view. The scaffold groups can be resized in the master, where the score labels and their backgrounds are editable. Illustrator 30.3 can reach its stack limit when exporting both rows together. The complete print PDF is supplied. After editing the master, exporting the two layout rows separately is the tested fallback.

The axes in Figures 10, 11 and the full-scaffold views of Figure 16 are grouped on **Global coordinates**. The **Editable text** layer contains the scores and their highlights. In Figure 9 each diamond marks the same 1 kN example. The forty plotted scores are listed in `data/controlled_0789_box_positions.csv` in the supplementary study files.

## Colour key

Figure 5(b) gives the colours of the three hierarchy levels. Use these RGB values for model series and a 20% tint on white behind the best values. The number stays black.

| Model | Series | Result tint |
| --- | --- | --- |
| GNN | #606568 | #DFE0E1 |
| H | #CD741D | #F5E3D2 |
| HH | #37834D | #D7E6DB |
| HHH | #7254A3 | #E3DDED |
| HHH+Phy | #255F91 | #D3DFE9 |

In Figures 2 and 5, the forward boxes shade from #E9F5FA to #B5D9EB and the inverse boxes from #F2F3F4 to #C5C9CD. Figure 5(a) uses a separate gradient for each level of the hierarchy. The scales for displacement, error and observation count retain their own keys. Each plot that compares training and validation uses its own line key.
