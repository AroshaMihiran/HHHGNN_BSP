"""Locate the public supplementary package from the ledger study or a supplied path."""
from pathlib import Path


def supplementary(study, supplied=None):
    if supplied is not None:
        choices=[Path(supplied).resolve()]
    else:
        choices=[candidate for parent in Path(study).resolve().parents
                 for candidate in (parent,parent/"Supplementary_Materials")]
    for folder in choices:
        if ((folder/"code/inverse_solver.py").is_file() and (folder/"code/fem_solver.py").is_file()
                and (folder/"models/checkpoints.json").is_file() and (folder/"run_models.py").is_file()):
            return folder
    raise FileNotFoundError("Cannot locate Supplementary_Materials. Pass its directory with --supplement.")
