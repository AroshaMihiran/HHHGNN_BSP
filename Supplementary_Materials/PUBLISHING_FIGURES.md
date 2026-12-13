### Publishing regenerated artwork

The plotting scripts write the working filenames used in the original experiments. Run their numerical and drawing checks in that working folder. Then copy the checked figures to a publication folder with the figure number added to each filename. From the directory containing the publishing script and the mapping CSV, run

```text
python publish_figure_files.py FIGURE_FILENAMES.csv regenerated numbered_figures
```

The CSV pairs `original_stem` with `numbered_stem`. For example, `heldout_comparison_a` maps to `Figure_16_heldout_comparison_a`. The script copies the matching PDF, SVG, Illustrator master and other matching companions it finds. Illustrator geometry in `Illustrator_Links` keeps the relative filenames recorded in the master. A second run skips identical files. Use a fresh output folder for a new version or pass `--replace` when updating existing artwork intentionally.

To run an older check directly on published artwork, copy the files back to their working names in a scratch folder. This example stages the files referenced in the mapping.

```text
python publish_figure_files.py FIGURE_FILENAMES.csv numbered_figures working_figures --working-names
```

For scripts that expect a specific directory structure, first copy the reproduction project to a scratch location. Run the reverse command once inside each affected directory, including `figures/illustrator` when a script reads an author-created master. Passing the same directory as source and destination keeps both filename forms there. Dataset paths, numerical output tables and plotting script names follow the commands in the study README.

To register a new figure, add a row to `FIGURE_FILENAMES.csv` using the number printed in its caption. Give each separately editable panel a descriptive suffix, and use the same stem for every format.

Keep figure headings and labels as editable text. Match the face, weight and point size of the printed figure. The complete supplement supplies the DejaVu Serif and STIX General faces in the figure_fonts directory.
