"""Make a visible, layered Illustrator PDF safe to embed as a form in a LaTeX PDF."""
import argparse
from io import BytesIO
from pathlib import Path
import re

import numpy as np
import pypdfium2 as pdfium
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ContentStream, DecodedStreamObject, NameObject


def raster(content):
    with pdfium.PdfDocument(content) as doc:
        assert len(doc) == 1
        return np.asarray(doc[0].render(scale=2).to_pil()).copy()


def publish(source, destination):
    raw = source.read_bytes()
    reader = PdfReader(BytesIO(raw))
    writer = PdfWriter(clone_from=reader)
    page = writer.pages[0]
    if "/OCProperties" not in writer.root_object:
        destination.write_bytes(raw)
        return
    state = writer.root_object["/OCProperties"]["/D"]
    on = {ref.idnum for ref in state["/ON"]}
    properties = page["/Resources"]["/Properties"]
    assert all(ref.idnum in on for ref in properties.values())
    assert not state.get("/OFF") and "/XObject" not in page["/Resources"]
    allowed = set(properties.keys())
    entries = []
    for operands, command in ContentStream(page["/Contents"], writer).operations:
        if command == b"BDC":
            assert operands[0] == "/OC" and operands[1] in allowed
            entries.append(operands[1])
        assert command != b"BMC"
    assert set(entries) == allowed and len(entries) == len(allowed)
    # Preserve the original drawing and text operands byte for byte.
    stream = page["/Contents"].get_object().get_data()
    stream, opened = re.subn(rb"(?m)^/OC /MC[0-9]+ BDC[ \t]*\r?$", b"", stream)
    stream, closed = re.subn(rb"(?m)^EMC[ \t]*\r?$", b"", stream)
    assert opened == closed == len(entries)
    rendered = DecodedStreamObject()
    rendered.set_data(stream)
    page.replace_contents(rendered.flate_encode())
    del page["/Resources"]["/Properties"]
    del writer.root_object["/OCProperties"]
    buf = BytesIO()
    writer.write(buf)
    prepared = buf.getvalue()
    np.testing.assert_array_equal(raster(raw), raster(prepared))
    destination.write_bytes(prepared)
    print(f"Removed {opened} always-visible layer wrappers. All vector drawing commands retained; raster identity verified.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    publish(args.source, args.destination)
