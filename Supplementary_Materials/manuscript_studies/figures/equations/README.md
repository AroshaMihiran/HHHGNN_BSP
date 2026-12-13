# Using the equation files

The table in equations.csv maps each numbered equation in the manuscript to its LaTeX source and both vector formats. Adjacent equations that share an alignment are saved together. The figure_equations subfolder contains the beam and lashing matrices and the force-balance expressions drawn in Figures 4 and 6.

For an algebraic change, edit the .tex file and compile it using XeLaTeX or Tectonic. For example, run the following in this folder.

    tectonic A_2_beam.tex

Place the resulting vector PDF in Illustrator using File > Place. If it was previously placed as a link, update the link after recompiling. For a graphical change to an individual symbol, open the matching SVG. Its glyphs and fraction rules are vector paths. The point dimensions match the PDF and the formula scales as a group.

When revising the paper itself, the source named in the third column of equations.csv is authoritative. The separate equation files are for use in artwork.

