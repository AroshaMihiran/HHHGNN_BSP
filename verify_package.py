"""Verify the distributed supplementary files with the Python standard library."""
import csv
import hashlib
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent / "Supplementary_Materials"
    failures = 0
    checked = set()
    with (root / "SHA256SUMS.csv").open(encoding="utf-8-sig", newline="") as manifest:
        for row in csv.DictReader(manifest):
            name = row["relative_path"]
            path = (root / name).resolve()
            if not path.is_relative_to(root) or path in checked:
                raise ValueError(f"Invalid or repeated path in manifest: {name}")
            checked.add(path)
            try:
                digest = hashlib.sha256()
                with path.open("rb") as source:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(block)
                if digest.hexdigest() == row["sha256"]:
                    continue
                print(f"Checksum mismatch: {name}")
            except OSError as error:
                print(f"Cannot read {name}: {error}")
            failures += 1
    if not checked:
        raise ValueError("Empty checksum manifest")
    print(f"{len(checked) - failures} of {len(checked)} supplementary files verified.")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
