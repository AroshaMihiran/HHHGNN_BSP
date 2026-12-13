"""Export Figure 5's printed page from its editable Illustrator master."""
import argparse
import io
from pathlib import Path

import pypdfium2 as pdfium
from pypdf import PdfReader, PdfWriter

MASTER = 'Figure_5_message_groups.ai'


def master_path(source):
    source = Path(source)
    if source.is_dir():
        candidates = (source / MASTER, source / 'figures' / MASTER)
    elif source.name == MASTER:
        candidates = (source,)
    elif source.name.lower() in {'fig05_architectures_1.ai', 'figure_5_architectures_1.ai'}:
        # Older command lines may still name the message-path drawing. The
        # completed three-panel composition is held in the numbered master.
        candidates = (source.parent / MASTER, source.parent.parent / MASTER,
                      Path(__file__).resolve().parents[1] / 'figures' / MASTER)
    else:
        raise ValueError(f'Expected the numbered Figure 5 Illustrator master: {source}')
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f'Could not locate {MASTER} from {source}.')


def final_pdf(source):
    # Copy the printable vector page. Keep native layers and editable stroke
    # definitions in the Illustrator file used as the source.
    reader = PdfReader(master_path(source))
    if len(reader.pages) != 1:
        raise ValueError('Figure 5 is expected to contain one artboard.')
    writer = PdfWriter()
    writer.add_page(reader.pages[0], excluded_keys=['/PieceInfo', '/Thumb', '/Metadata', '/LastModified'])
    writer.compress_identical_objects(remove_duplicates=True, remove_unreferenced=True)
    result = io.BytesIO()
    writer.write(result)
    return result.getvalue()


def verify(source, output_bytes):
    with pdfium.PdfDocument(str(master_path(source))) as original, pdfium.PdfDocument(output_bytes) as exported:
        before, after = original[0], exported[0]
        if len(exported) != 1 or before.get_size() != after.get_size():
            raise ValueError('The exported artboard differs from the Illustrator master.')
        ink_before = before.render(scale=2).to_pil().convert('RGB')
        ink_after = after.render(scale=2).to_pil().convert('RGB')
        if ink_before.tobytes() != ink_after.tobytes():
            raise ValueError('The exported artwork differs from the Illustrator master.')
        words = ' '.join(after.get_textpage().get_text_range().split())
        if not all(label in words for label in ('Two bays, two lifts', 'Joint 2', 'Forward model', 'Inverse model',
                                               'HH (H+span)', 'HHH (HH+long)', 'Lashing head',
                                               'Gather', 'Scatter', 'Beam element', 'Whole ledger (long)',
                                               'Front ledger', 'Standard', 'Transom')):
            raise ValueError('Expected the scaffold, joint update and both prediction tasks.')
        text = after.get_textpage()
        height = after.get_height()
        rows = [(359.85, ['Ux', 'Sx', 'Sz']), (375.85, ['Uz', 'EA', 'EI']),
                (391.85, ['Ry', 'KUx', 'KUz', 'KRy'])]
        for y, expected in rows:
            for column, symbol in enumerate(expected):
                x = 135.0 if column == 0 else 388.0 + 25.5 * (column - 1)
                cell_ink = text.get_text_bounded(x+.35, height-y-.1, x+4.7, height-y+4.25)
                if cell_ink.strip():
                    raise ValueError(f'A printed symbol overlaps the single output cell: {cell_ink!r}')
                ink = text.get_text_bounded(x+6.5, height-y-4.15, x+25.0, height-y+8.15)
                if ''.join(ink.split()) != symbol:
                    raise ValueError(f'Unexpected output label in Figure 5: {ink!r} for {symbol}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path, help=f'editable {MASTER}')
    parser.add_argument('output', type=Path, help='destination vector PDF')
    args = parser.parse_args()
    if master_path(args.original).resolve() == args.output.resolve():
        parser.error('The export must be a separate PDF file.')
    artwork = final_pdf(args.original)
    verify(args.original, artwork)
    args.output.write_bytes(artwork)


if __name__ == '__main__':
    main()
