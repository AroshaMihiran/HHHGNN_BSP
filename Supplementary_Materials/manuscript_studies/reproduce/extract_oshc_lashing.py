"""Read the centres of the published Test 1 markers in the OSHC lashing tests.

Usage: python reproduce/extract_oshc_lashing.py REPORT.pdf data/oshc_lashing_curves.csv

Source: Occupational Safety and Health Council (2016), Study on Safe Usage of
Bamboo and Mixed Scaffoldings, Figures 2-5(a,b) and 2-8(b), printed pp. 26, 28.
https://www.oshc.org.hk/oshc_data/files/OSHInformation/Research/Safe_Usage_of_Bamboo_and_Mixed_Scaffoldings_English.pdf

The report draws Test 1 as blue diamonds. Axis limits and their positions in
PDF points below are taken from the endpoint ticks of each chart. Precision is
limited by the coordinates printed in the PDF, not the test instrument.
"""
import argparse
import csv
import hashlib
import re
from pathlib import Path

from pypdf import PdfReader


SOURCE_SHA = "a423284f9be71dc9a9e7a67affc96b2c395e06cf0ceecf270574852bccc7121f"
NUMBER = r"(-?\d+(?:\.\d+)?)"
DIAMOND = re.compile(
    rf"{NUMBER} {NUMBER} m\s+{NUMBER} {NUMBER} l\s+"
    rf"{NUMBER} {NUMBER} l\s+{NUMBER} {NUMBER} l\s+h\s+f\b"
)


def blue_markers(stream, fill, axes):
    """Recover filled markers with the prescribed colour inside the axes."""
    x0, x1, y0, y1, xmax, ymax = axes
    markers = []
    # The same marker style is used in the legend and in both charts per
    # page. The axis box and fill together identify only plotted points.
    for block in stream.split(fill)[1:]:
        block = re.split(r"(?:\d+(?:\.\d+)? ){3}rg\b", block, maxsplit=1)[0]
        for match in DIAMOND.finditer(block):
            xt, yt, xr, yr, xb, yb, xl, yl = map(float, match.groups())
            if abs(xt-xb) > .05 or abs(yr-yl) > .05:
                continue
            x = (xr+xl) / 2
            y = (yt+yb) / 2
            if x0 <= x <= x1 and y0 <= y <= y1:
                markers.append(((x-x0)*xmax/(x1-x0), (y-y0)*ymax/(y1-y0)))
    assert all(b[0] > a[0] for a, b in zip(markers, markers[1:]))
    return markers


def extract(source, output):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError("This extractor is calibrated to the cited OSHC report edition.")
    document = PdfReader(source)
    charts = [
        ("slip_full", 35, "0.271 0.447 0.655 rg", (158.96, 428.35, 600.39, 758.47, 60, 1.6)),
        ("slip_initial", 35, "0.271 0.447 0.655 rg", (150.35, 447.16, 299.32, 504.57, 25, 1.6)),
        ("rotation", 37, "0.31 0.506 0.741 rg", (168.97, 461.81, 390.32, 528.68, .5, .07)),
    ]
    expected_counts = {"slip_full": 96, "slip_initial": 43, "rotation": 121}
    printed_slopes = {"slip_initial": .066, "rotation": .121}
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("panel", "test", "point", "x", "y"))
        for panel, page, ink, axes in charts:
            stream = document.pages[page].get_contents().get_data().decode("latin-1")
            pairs = blue_markers(stream, ink, axes)
            if len(pairs) != expected_counts[panel]:
                raise ValueError(f"Unexpected Test 1 marker count in {panel}")
            fit = sum(x*y for x, y in pairs) / sum(x*x for x, y in pairs)
            if panel in printed_slopes and round(fit, 3) != printed_slopes[panel]:
                raise ValueError(f"Test 1 markers disagree with the reported fit in {panel}")
            for i, (x, y) in enumerate(pairs, 1):
                writer.writerow((panel, 1, i, f"{x:.7f}", f"{y:.7f}"))
            print(f"{panel}: {len(pairs)} points, largest horizontal coordinate {pairs[-1][0]:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    extract(args.report, args.output)
