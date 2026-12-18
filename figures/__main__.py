"""Render vector figures from the archived data, without reading the reference PDFs."""

import argparse
import shutil
import subprocess
from pathlib import Path
from xml.etree import ElementTree

import matplotlib as mpl
import matplotlib.pyplot as plt

from . import examples, method, precision, scaling
from .style import STYLE

PLOTS = {
    "1": ("fig1_method", method),
    "2": ("fig2_precision", precision),
    "3": ("fig3_scaling", scaling),
    "4": ("fig4_examples", examples),
}


REFERENCE = Path(__file__).with_name("reference")


def rendered_page(path):
    # PDF metadata and compression can differ even when the artwork matches.
    return subprocess.run(
        ["pdftoppm", "-r", "216", "-singlefile", str(path.resolve())],
        check=True,
        stdout=subprocess.PIPE,
    ).stdout


def labels(path):
    """Extract individual words and their positions in PDF points."""
    xml = subprocess.check_output(["pdftotext", "-bbox", str(path.resolve()), "-"])
    return [
        (word.text, float(word.get("xMin")), float(word.get("yMin")))
        for word in ElementTree.fromstring(xml).findall(".//{*}word")
    ]


def check_labels(path):
    # Font metrics may differ across FreeType builds. Match each occurrence
    # once, at its own position, so exchanging two numbers still fails.
    expected = labels(REFERENCE / path.name)
    observed = labels(path)
    if not expected or len(expected) != len(observed):
        raise SystemExit(f"Unexpected number of labels in {path}")
    for text, x, y in expected:
        for i, (other, u, v) in enumerate(observed):
            if text == other and max(abs(x - u), abs(y - v)) <= 2:
                observed.pop(i)
                break
        else:
            raise SystemExit(f"Missing or shifted label {text!r} near ({x:.1f}, {y:.1f}) in {path}")
    print(f"{path} matches all {len(expected)} words and numbers within 2 points")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/figures"))
    parser.add_argument("--only", choices=PLOTS, help="Draw just this figure number")
    parser.add_argument(
        "--check-pixels",
        action="store_true",
        help="Compare renders to the ISMB PDFs using pdftoppm",
    )
    parser.add_argument(
        "--check-labels",
        action="store_true",
        help="Compare words, numbers and positions with pdftotext",
    )
    args = parser.parse_args()
    if args.check_labels and not shutil.which("pdftotext"):
        parser.error("--check-labels requires pdftotext from Poppler")
    if args.check_pixels and not shutil.which("pdftoppm"):
        parser.error("--check-pixels requires pdftoppm from Poppler")
    if args.out.resolve() == REFERENCE.resolve():
        parser.error("Choose an output directory separate from the reference figures")
    args.out.mkdir(exist_ok=True, parents=True)
    with mpl.rc_context(STYLE):
        for number, (name, plot) in PLOTS.items():
            if args.only and number != args.only:
                continue
            fig = plot.draw()
            path = args.out / (name + ".pdf")
            fig.savefig(
                path,
                metadata={
                    "Title": "RNAplfold-Z | " + name,
                    "Creator": "RNAplfold-Z",
                    "CreationDate": None,
                },
            )
            plt.close(fig)
            if args.check_labels:
                check_labels(path)
            if args.check_pixels:
                if rendered_page(path) != rendered_page(REFERENCE / path.name):
                    raise SystemExit(
                        f"{path} differs from the reference at 216 dpi. Check plotting versions and fonts."
                    )
                print(f"{path} matches at 216 dpi")
            elif not args.check_labels:
                print(path)


if __name__ == "__main__":
    main()
