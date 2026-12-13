"""Prepare Figure 6 for Adobe Illustrator, with live headings and mathematical labels.

Run from the manuscript directory:
    python reproduce/prep_svg_import.py path/to/working-copy.svg

The drawing, including its numerical symbols, comes from training_objectives.py.
The companion font directory supplies the DejaVu and STIX faces used in this plate.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import re
from xml.dom import minidom
from training_objectives import diagram


def expand_section_hatch(filename, output):
    # Illustrator can drop the Matplotlib SVG pattern. Expand the straight
    # hatch strokes into exact chords of the outer circle. The existing white
    # inner circle covers them in the hollow core.
    tree = minidom.parse(str(filename))
    patterns = tree.getElementsByTagName("pattern")
    if len(patterns) != 1:
        raise ValueError("Expected one hatching pattern for the circular culm.")
    pattern = patterns[0]
    pattern_ref = "url(#" + pattern.getAttribute("id") + ")"
    painted, = [p for p in tree.getElementsByTagName("path") if pattern_ref in p.getAttribute("style")]
    coords = [float(n) for n in re.findall(r"[-\d.]+", painted.getAttribute("d"))]
    lo_x, hi_x = min(coords[::2]), max(coords[::2])
    lo_y, hi_y = min(coords[1::2]), max(coords[1::2])
    x, y = (lo_x+hi_x)/2, (lo_y+hi_y)/2
    radius = (hi_x-lo_x)/2
    if not math.isclose(hi_y-lo_y, 2*radius):
        raise ValueError("Hatched section must be circular.")
    template, = pattern.getElementsByTagName("path")
    origins = re.findall(r"M\s*([-\d.]+)\s+([-\d.]+)", template.getAttribute("d"))
    offsets = [float(a)+float(b) for a,b in origins]
    spacing = offsets[1]-offsets[0]
    # The pattern is repeated in both directions, with x+y constant on each line.
    center = x+y
    distance = math.sqrt(2)*radius
    segments = []
    for k in range(math.ceil((center-distance-offsets[0])/spacing),
                   math.floor((center+distance-offsets[0])/spacing)+1):
        delta = offsets[0]+k*spacing-center
        half = math.sqrt(max(0, (radius**2 - delta**2/2)/2))
        mx, my = x+delta/2, y+delta/2
        segments.append(f"M {mx-half:.5f} {my+half:.5f} L {mx+half:.5f} {my-half:.5f}")
    foreground = tree.createElement("path")
    foreground.setAttribute("d", " ".join(segments))
    style = re.sub(r"fill:[^;]+;", "fill: none;", template.getAttribute("style"), count=1)
    foreground.setAttribute("style", style)
    background, = pattern.getElementsByTagName("rect")
    fill = background.getAttribute("fill")
    painted.setAttribute("style", re.sub(r"fill: url\([^)]*\)", "fill: " + fill, painted.getAttribute("style")))
    painted.parentNode.insertBefore(foreground, painted.nextSibling)
    pattern.parentNode.removeChild(pattern)
    output.write_bytes(tree.toxml(encoding="utf-8"))


def prepare(destination):
    destination = destination.resolve()
    if destination.suffix.lower() != ".svg":
        raise ValueError("Use an .svg filename for the Illustrator working copy.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        diagram(Path(temporary))
        expand_section_hatch(Path(temporary) / "training_objectives.svg", destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("working_copy", type=Path, help="SVG to open in Illustrator")
    prepare(parser.parse_args().working_copy)
