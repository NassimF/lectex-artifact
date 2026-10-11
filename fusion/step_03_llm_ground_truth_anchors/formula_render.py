"""Render a LaTeX formula to a PNG, for human-facing documents only.

Spec: ./spec/ (symlink to specs/2026-09-03-llm-ground-truth-anchors/)

Real LaTeX, not a subset renderer: pdflatex with the standalone class, then
pdftoppm to PNG. matplotlib's mathtext was the cheaper option and was rejected
because it cannot typeset `\\begin{array}` or `\\geqslant`, both of which appear
in this corpus, and a formula that silently renders wrong is worse for a hand
labeller than one that visibly fails.

Nothing in the measured pipeline calls this. It exists so a person can read a
formula without parsing LaTeX in their head; no verdict, metric or key depends
on it.

Output is cached by sha256 of the formula under
results/fusion/step_03b_llm_anchors/formula_png/ (gitignored), so re-running a
document generator costs nothing after the first pass.

A formula that fails to compile returns None. Callers must show the failure in
the document rather than dropping the formula, so a labeller never sees a short
list and assumes it is complete.
"""

import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

DPI = 300
TEMPLATE = r"""\documentclass[preview,border=2pt,varwidth=16cm]{standalone}
\usepackage{amsmath,amssymb,amsfonts,mathrsfs}
\begin{document}
$\displaystyle %s$
\end{document}
"""


def _tools_present() -> None:
    for tool in ("pdflatex", "pdftoppm"):
        assert shutil.which(tool), (
            f"{tool} not on PATH; formula rendering needs a TeX installation and poppler")


def render(formula: str, cache_dir: Path) -> Path | None:
    """PNG path for `formula`, or None if LaTeX refused to compile it.

    Cached by content hash, so the cache never goes stale: a changed formula is
    a different key rather than an overwritten file.
    """
    _tools_present()
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(formula.encode()).hexdigest()[:16]
    png = cache_dir / f"{key}.png"
    failed = cache_dir / f"{key}.failed"
    if png.exists():
        return png
    if failed.exists():          # do not re-run pdflatex on a known bad formula
        return None

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "f.tex").write_text(TEMPLATE % formula)
        r = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "f.tex"],
            cwd=tmp, capture_output=True, text=True)
        if r.returncode != 0 or not (tmp / "f.pdf").exists():
            failed.write_text(f"{formula}\n\n{r.stdout[-2000:]}")
            return None
        subprocess.run(["pdftoppm", "-png", "-r", str(DPI), "-singlefile",
                        "f.pdf", "f"], cwd=tmp, check=True, capture_output=True)
        shutil.copy(tmp / "f.png", png)
    return png


def display_size_in(png: Path, max_in: float) -> tuple[float, float]:
    """(width, height) in inches at natural size, shrunk to fit `max_in` wide.

    Callers use the height to decide inline versus display placement: a tall
    render is a multi-line formula and reads badly spliced into a sentence.
    """
    from PIL import Image
    with Image.open(png) as im:
        w, h = im.size
    width = min(w / DPI, max_in)
    return width, width * h / w


def display_width_in(png: Path, max_in: float) -> float:
    """Natural typeset width in inches, shrunk to fit `max_in`.

    Natural size means the formula appears at roughly the point size LaTeX would
    have set it at, so it sits beside 10pt body text without looking pasted in.
    """
    from PIL import Image
    with Image.open(png) as im:
        return min(im.size[0] / DPI, max_in)
