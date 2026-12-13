"""Export the published views from the original PDF-compatible Illustrator files."""
import argparse
from pathlib import Path

from clean_message_groups import final_pdf, verify
from scaffold_labels import export_scaffold

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("originals", type=Path)
    parser.add_argument("figures", type=Path)
    args=parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    export_scaffold(args.originals/"fig01_scaffold_terminology2.ai", args.figures/"scaffold.pdf")
    architecture = args.originals / 'Figure_5_message_groups.ai'
    if not architecture.is_file():
        architecture = Path(__file__).resolve().parents[1] / 'figures' / 'Figure_5_message_groups.ai'
    strip=final_pdf(architecture)
    verify(architecture,strip)
    (args.figures/"message_groups.pdf").write_bytes(strip)

if __name__=="__main__":
    main()
