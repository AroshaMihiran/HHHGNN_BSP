# Editing the reviewer guide figures

Use FIGURES.csv to find the .ai file for a figure number. Each .ai sits beside the PDF included by report/evidence.tex. 

Save an edited copy as a PDF with the original artboard size and the corresponding filename, then compile report/main.tex. The figures can also be redrawn using the data and scripts listed in the evidence README.

Use `Figure_<number>_<name>` for artwork and its editable companions. Use the printed number, including appendix and supplement prefixes. For example, `Figure_16_heldout_comparison_a.ai` and `Figure_16_heldout_comparison_a.pdf` are the editable master and the manuscript export for the same panels.

Keep figure headings and labels as editable text. Use the face, weight and point size of the printed figure, including DejaVu Serif for panel headings and STIX General for mathematical labels where used. The [figure fonts and licences](../../figure_fonts/) are included for editing on another computer.

## Editing individual objects

Open the numbered Illustrator master and use **Direct Selection (A)** to select a curve or drawing path. Double-click a group to edit objects inside it. Use **Type (T)** on a text label. An embedded rendering can be selected and moved as an image.

## Colour key

Figure 5(b) gives the colours of the three hierarchy levels. Use these RGB values for model series and a 20% tint on white behind the best values. The number stays black.

| Model | Series | Result tint |
| --- | --- | --- |
| GNN | #606568 | #DFE0E1 |
| H | #CD741D | #F5E3D2 |
| HH | #37834D | #D7E6DB |
| HHH | #7254A3 | #E3DDED |
| HHH+Phy | #255F91 | #D3DFE9 |

The density scale in Figures S1–S4 encodes the number of observations. In Figures S5 and S6, training and validation histories have their own key. The model colours distinguish the checkpoint comparisons in Figure S6.
