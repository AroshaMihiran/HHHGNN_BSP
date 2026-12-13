"""Copy regenerated figure artwork between its working names and its publication names."""

import argparse
import csv
import filecmp
from pathlib import Path, PureWindowsPath
import shutil
from tempfile import NamedTemporaryFile


ART_FORMATS = {'.ai', '.pdf', '.svg', '.png', '.eps', '.jpg', '.jpeg', '.tif', '.tiff',
               '.fig', '.blend', '.txt', '.tex'}


def read_mapping(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'original_stem', 'numbered_stem'}.issubset(reader.fieldnames or []):
            raise ValueError('The mapping must contain original_stem and numbered_stem columns.')
        rows = [(r['original_stem'].strip(), r['numbered_stem'].strip()) for r in reader]
    for column in zip(*rows):
        if len(set(name.casefold() for name in column)) != len(column):
            raise ValueError('Each original stem and each numbered stem must be unique.')
        if any(not name or name in {'.', '..'} or PureWindowsPath(name).name != name
               or ':' in name for name in column):
            raise ValueError('Use filename stems without directory components in the mapping.')
    return rows


def copy_file(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        scratch = Path(tmp.name)
    try:
        shutil.copy2(source, scratch)
        scratch.replace(target)
    finally:
        scratch.unlink(missing_ok=True)


def publish(mapping, source_dir, output_dir, working_names=False, replace=False):
    names = read_mapping(mapping)
    lookup = {(new if working_names else old).casefold(): (old, new) for old, new in names}
    copies = {}
    for source in source_dir.iterdir():
        if not source.is_file() or source.suffix.lower() not in ART_FORMATS:
            continue
        matched = lookup.get(source.stem.casefold())
        if matched is None:
            continue
        old, new = matched
        target = output_dir / ((old if working_names else new) + source.suffix)
        copies[target] = source
        if source.suffix.lower() == '.ai':
            # The saved native masters refer to these placed PDFs by relative path.
            for stem in (old, new):
                link = Path('Illustrator_Links') / (stem + '_geometry.pdf')
                if (source_dir / link).is_file():
                    copies[output_dir / link] = source_dir / link
    if not copies:
        raise ValueError(f'No mapped figure artwork found in {source_dir}.')
    pending = []
    for dest, source in sorted(copies.items()):
        if dest.exists():
            if filecmp.cmp(source, dest, shallow=False):
                continue
            if not replace:
                raise FileExistsError(f'{dest} already contains different artwork. Use a fresh output directory or --replace.')
        pending.append((source, dest))
    for source, dest in pending:
        copy_file(source, dest)
    print(f'{len(pending)} files copied, {len(copies) - len(pending)} already identical in {output_dir}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mapping', type=Path, help='CSV with original_stem and numbered_stem columns')
    parser.add_argument('source_directory', type=Path, help='directory containing artwork to publish')
    parser.add_argument('output_directory', type=Path, help='directory for the matched artwork and its companions')
    parser.add_argument('--working-names', action='store_true', help='restore original filenames for use by the plotting checks')
    parser.add_argument('--replace', action='store_true', help='replace different artwork already in the output directory')
    args = parser.parse_args()
    try:
        publish(args.mapping, args.source_directory, args.output_directory, args.working_names, args.replace)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')
