"""Typeface and sizing shared by the manuscript's publication drawings."""
from pathlib import Path
import os


def style_plot(figure):
    from matplotlib.text import Text
    titles = {id(t) for ax in figure.axes for t in (ax.title, ax._left_title, ax._right_title)}
    for t in figure.findobj(Text):
        if not t.get_text() or not t.get_visible():
            continue
        bold = str(t.get_fontweight()) in {"bold", "semibold", "heavy", "700"}
        is_title = id(t) in titles or (bold and (t.get_text().startswith("(") or t.get_fontsize() >= 9.4))
        t.set_fontfamily("DejaVu Serif" if is_title else "Times New Roman")
        t.set_fontsize(t.get_fontsize() * (1.045 if is_title else 1.065))


def register_print_fonts():
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    folders = [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
               Path("/usr/share/fonts/truetype/dejavu"), Path("/Library/Fonts")]
    if os.environ.get("SCAFFOLD_FONT_DIR"):
        folders.insert(0, Path(os.environ["SCAFFOLD_FONT_DIR"]))
    try:
        import matplotlib
        folders.append(Path(matplotlib.get_data_path()) / "fonts/ttf")
    except ImportError:
        pass
    for name, file in [("PaperTitle", "DejaVuSerif-Bold.ttf"), ("PaperRoman", "times.ttf"),
                       ("PaperBold", "timesbd.ttf"), ("PaperItalic", "timesi.ttf")]:
        found = next((d/file for d in folders if (d/file).is_file()), None)
        if not found:
            raise FileNotFoundError(f"Set SCAFFOLD_FONT_DIR to a folder containing {file}")
        pdfmetrics.registerFont(TTFont(name, str(found)))
