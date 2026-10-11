#!/usr/bin/env python3
"""Build the LecTeX pipeline diagram for the paper's Method section.

Design rules, so edits stay consistent:
  * Okabe-Ito colours, the same colour-blind-safe family as the statistics figure. Blue is
    the audio channel, orange the visual channel, reddish purple where they meet, bluish
    green the deliverable. Pale fills with saturated edges, so it survives a greyscale print.
  * NO contextual ASR and NO bias lists. Both are parked (specs/parked-components.md,
    2026-10-01) and removed from the paper, so they must not reappear here.
  * ONE real frame, figures/lecture-frame.jpg, sits in the "Lecture video" box, added
    2026-10-10 at the author's request. It is one frame of the lecture in Figure 1, cited as an
    example rather than redistributed: specs/dataset-schema.md forbids shipping M3AV media
    AS PART OF THE RELEASED DATASET, which is a different thing from one attributed frame
    in a figure. The released dataset still carries no media. Do not add more frames.
  * LAYOUT, settled 2026-10-10 after three variants were compared. Fusion is a HORIZONTAL
    bar with model BESIDE code, which frees the whole right block for the output box and
    the worked example inside it. A tall fusion box on the right left the example cramped.
  * The fusion split is the paper's central claim: the model returns which formulas AND the
    words that discuss them, and deterministic code turns that quotation into a position.
    The older "model decides which, code decides where" is a DIFFERENT protocol, reported
    only as a comparison row.
  * Arrows leave the Lecture box through its TOP and BOTTOM, so the two channels read as a
    split rather than as two lines from one edge.
  * Gaps between boxes are at least 0.34 data units. An arrowhead is about 0.19 wide, so a
    narrower gap swallows it and the arrow looks missing. This happened once.
  * NO evaluation dots and no key for them: removed 2026-10-10. The Limitations say in
    prose which stages carry a number.
  * Every icon is drawn from matplotlib primitives, so there are no asset files to lose.
  * Box text is laid out by MEASURING the rendered string, and a label that does not fit
    fails the build. Never go back to guessing character widths.
  * Plain text only in labels: this is rendered by matplotlib, not LaTeX, so a \\LaTeX{}
    macro would print verbatim. Mathematics goes in $...$ mathtext.

Usage: python3 tools/make_pipeline_figure.py
Writes: overleaf/assets/figures/pipeline.pdf
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon, Rectangle

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "overleaf/assets/figures/pipeline.pdf"

BLUE, ORANGE, PURPLE, GREEN, GREY = "#0072B2", "#E69F00", "#CC79A7", "#009E73", "#5A5A5A"
TINT = {BLUE: "#DCEBF5", ORANGE: "#FBEDD4", PURPLE: "#F7E3EE", GREEN: "#D9F0E6",
        GREY: "#EDEDED"}
INK = "#1F1F1F"
TITLE, SUB, TINY = 7.4, 6.1, 5.7

fig, ax = plt.subplots(figsize=(7.1, 3.15))
ax.set_xlim(0, 15.0)
ax.set_ylim(0.18, 4.55)
ax.axis("off")
# Fill the canvas explicitly. Text is measured below, and tight_layout would resize the
# axes afterwards and invalidate every measurement.
ax.set_position([0, 0, 1, 1])
plt.rcParams["font.family"] = "serif"


def width_of(artist):
    """Rendered width of a text artist, in x data units."""
    fig.canvas.draw()
    bb = artist.get_window_extent(fig.canvas.get_renderer())
    (x0, _), (x1, _) = ax.transData.inverted().transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
    return x1 - x0


def centred(x, y, text, size, colour=INK, weight="normal", limit=None, what=""):
    t = ax.text(x, y, text, ha="center", va="center", fontsize=size, color=colour,
                fontweight=weight, zorder=5)
    if limit is not None and width_of(t) > limit:
        raise SystemExit("%r overflows its box: %.2f wide, %.2f available. Shorten it or "
                         "widen the box." % (what or text, width_of(t), limit))
    return t


# ---------------------------------------------------------------- icons
FRAME = ROOT / "overleaf/assets/figures/lecture-frame.jpg"


def ic_video(x, y, c):
    """One real frame of the Figure 1 lecture, with a play badge so it reads as video."""
    w = 1.52
    h = w * 9 / 16 * (16.0 / 15.0) * (7.1 / 3.30) / (7.1 / 3.30)
    img = mpimg.imread(str(FRAME))
    ax.imshow(img, extent=(x - w / 2, x + w / 2, y - 0.43, y + 0.43), aspect="auto",
              zorder=4, interpolation="bilinear")
    ax.add_patch(Rectangle((x - w / 2, y - 0.43), w, 0.86, linewidth=0.8, edgecolor=c,
                           facecolor="none", zorder=5))
    ax.add_patch(Circle((x, y), 0.145, facecolor="white", alpha=0.82, edgecolor="none",
                        zorder=6))
    ax.add_patch(Polygon([[x - 0.05, y - 0.075], [x - 0.05, y + 0.075], [x + 0.085, y]],
                         closed=True, facecolor="#2A2A2A", edgecolor="none", zorder=7))


def ic_wave(x, y, c):
    for i, h in enumerate((0.10, 0.22, 0.32, 0.18, 0.28, 0.12)):
        ax.plot([x - 0.33 + i * 0.13] * 2, [y - h, y + h], color=c, linewidth=1.5,
                solid_capstyle="round", zorder=5)


def ic_lines(x, y, c, n=4, w=0.78):
    for i in range(n):
        ww = w if i % 2 == 0 else w * 0.62
        ax.plot([x - w / 2, x - w / 2 + ww], [y + 0.21 - i * 0.14] * 2, color=c,
                linewidth=1.4, solid_capstyle="round", zorder=5)


def ic_film(x, y, c):
    ax.add_patch(Rectangle((x - 0.40, y - 0.25), 0.80, 0.50, linewidth=0.9, edgecolor=c,
                           facecolor="white", zorder=4))
    for i in range(4):
        for yy in (y - 0.22, y + 0.15):
            ax.add_patch(Rectangle((x - 0.35 + i * 0.19, yy), 0.11, 0.07, linewidth=0,
                                   facecolor=c, zorder=5))


def ic_slide_lens(x, y, c):
    ax.add_patch(Rectangle((x - 0.42, y - 0.26), 0.74, 0.52, linewidth=0.9, edgecolor=c,
                           facecolor="white", zorder=4))
    for i in range(3):
        ax.plot([x - 0.35, x - 0.35 + (0.52 if i != 1 else 0.34)],
                [y + 0.14 - i * 0.15] * 2, color=c, linewidth=1.1, zorder=5)
    ax.add_patch(Circle((x + 0.26, y - 0.14), 0.16, linewidth=1.3, edgecolor=c,
                        facecolor="white", zorder=6))
    ax.plot([x + 0.37, x + 0.48], [y - 0.25, y - 0.33], color=c, linewidth=1.5,
            solid_capstyle="round", zorder=6)


def ic_timeline(x, y, c):
    ax.plot([x - 0.45, x + 0.45], [y - 0.14] * 2, color=c, linewidth=1.2, zorder=5)
    for i, w in enumerate((0.26, 0.20, 0.30)):
        left = x - 0.45 + sum((0.26, 0.20, 0.30)[:i]) + i * 0.05
        ax.add_patch(Rectangle((left, y - 0.06), w, 0.26, linewidth=0.9, edgecolor=c,
                               facecolor="white", zorder=5))
    for t in (x - 0.45, x - 0.14, x + 0.11, x + 0.45):
        ax.plot([t, t], [y - 0.20, y - 0.08], color=c, linewidth=1.0, zorder=5)


def ic_formulas(x, y, c):
    ax.add_patch(Rectangle((x - 0.46, y - 0.27), 0.92, 0.54, linewidth=0.9, edgecolor=c,
                           facecolor="white", zorder=4))
    ax.text(x, y + 0.11, r"$\sum_{i} a_i$", ha="center", va="center", fontsize=TINY,
            color=INK, zorder=5)
    ax.text(x, y - 0.13, r"$\frac{y(x+h)}{h}$", ha="center", va="center", fontsize=TINY,
            color=INK, zorder=5)


def ic_doc_formula(x, y, c):
    ax.add_patch(Rectangle((x - 0.38, y - 0.28), 0.76, 0.56, linewidth=0.9, edgecolor=c,
                           facecolor="white", zorder=4))
    for i in (0, 1):
        ax.plot([x - 0.30, x + 0.30], [y + 0.17 - i * 0.13] * 2, color=c, linewidth=1.1,
                zorder=5)
    ax.add_patch(Rectangle((x - 0.24, y - 0.22), 0.48, 0.22, linewidth=0.9,
                           edgecolor=PURPLE, facecolor="#F7E3EE", zorder=5))
    ax.text(x, y - 0.11, r"$x^2$", ha="center", va="center", fontsize=TINY, color=INK,
            zorder=6)


def ic_llm(x, y, c):
    r = 0.26
    pts = [(x + r * 1.10 * __import__("math").cos(a), y + r * __import__("math").sin(a))
           for a in [__import__("math").radians(d) for d in range(0, 360, 60)]]
    ax.add_patch(Polygon(pts, closed=True, linewidth=1.1, edgecolor=c, facecolor="white",
                         zorder=4))
    ax.text(x, y, "LLM", ha="center", va="center", fontsize=TINY - 0.4, color=INK,
            zorder=5)


def ic_code(x, y, c):
    ax.text(x, y, "{ }", ha="center", va="center", fontsize=TITLE + 2.5, color=c,
            zorder=5, fontfamily="monospace")


# ---------------------------------------------------------------- boxes
def stage(x, y, w, title, sub, colour, icon, h=1.26):
    """One pipeline box: icon on top, a one or two line title, then a subtitle.

    `title` may contain a newline. Two short lines beat one long one, because the width
    of this figure is fixed at the text block and eight single-line titles do not fit.
    """
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.03,rounding_size=0.10",
                                linewidth=1.1, edgecolor=colour, facecolor=TINT[colour],
                                zorder=3))
    icon(x, y + (0.44 if h > 1.4 else 0.33), colour)
    pad = w - 0.16
    lines = title.split("\n")
    top = (y - 0.10 if len(lines) == 2 else y - 0.18) - (0.26 if h > 1.4 else 0)
    for i, line in enumerate(lines):
        centred(x, top - i * 0.17, line, TITLE, weight="bold", limit=pad, what=line)
    centred(x, top - len(lines) * 0.17 - 0.05, sub, SUB, colour="#3A3A3A", limit=pad,
            what=sub)
    return x - w / 2, x + w / 2


yA, yV, yM = 3.62, 1.52, 2.57

ax.add_patch(FancyBboxPatch((2.14, 2.88), 3.86, 1.56,
                            boxstyle="round,pad=0.04,rounding_size=0.12",
                            linewidth=0, facecolor="#F1F7FC", zorder=1))
ax.add_patch(FancyBboxPatch((2.14, 0.70), 7.56, 1.56,
                            boxstyle="round,pad=0.04,rounding_size=0.12",
                            linewidth=0, facecolor="#FDF7EC", zorder=1))
ax.text(2.24, 4.40, "audio channel: what was said, and when", fontsize=SUB, color=BLUE,
        va="center", zorder=4)
ax.text(2.24, 2.40, "visual channel: what was written, and never said", fontsize=SUB,
        color="#A86E00", va="center", zorder=4)

_, src_r = stage(1.00, yM, 1.78, "Lecture\nvideo", "one recording", GREY, ic_video,
                 h=1.74)
aud_l, aud_r = stage(3.08, yA, 1.56, "Audio\ntrack", "16 kHz mono", BLUE, ic_wave)
asr_l, asr_r = stage(5.03, yA, 1.66, "Speech\nrecognition", "words, timed", BLUE,
                     ic_lines)
frm_l, frm_r = stage(3.08, yV, 1.56, "Video\nframes", "1 per second", ORANGE, ic_film)
ocr_l, ocr_r = stage(5.05, yV, 1.70, "Slide OCR", "text, formulas", ORANGE,
                     ic_slide_lens)
win_l, win_r = stage(7.03, yV, 1.60, "Slide\nwindows", "frames merged", ORANGE,
                     ic_timeline)
fml_l, fml_r = stage(8.86, yV, 1.38, "Extracted\nformulas", "candidates", ORANGE,
                     ic_formulas)

# FUSION as a horizontal bar across the top of the right block, model beside code.
RL, RR = 10.05, 14.94
fb_b, fb_t = 2.70, 4.22
ax.add_patch(FancyBboxPatch((RL, fb_b), RR - RL, fb_t - fb_b,
                            boxstyle="round,pad=0.03,rounding_size=0.10", linewidth=1.2,
                            edgecolor=PURPLE, facecolor=TINT[PURPLE], zorder=3))
fcy = (fb_b + fb_t) / 2
centred(RL + 0.64, fcy + 0.09, "Formula", TITLE, weight="bold", limit=1.14,
        what="Formula")
centred(RL + 0.64, fcy - 0.09, "fusion", TITLE, weight="bold", limit=1.14,
        what="fusion")
ax.plot([RL + 1.28] * 2, [fb_b + 0.12, fb_t - 0.12], color=PURPLE, linewidth=0.7,
        zorder=4)
HALF = (RR - (RL + 1.28)) / 2
mx, cx2 = RL + 1.28 + HALF / 2, RL + 1.28 + 1.5 * HALF
LIMH = HALF - 0.14
ic_llm(mx, fcy + 0.42, PURPLE)
centred(mx, fcy + 0.06, "model", SUB, weight="bold", limit=LIMH, what="model")
centred(mx, fcy - 0.12, "picks formulas,", TINY, colour="#3A3A3A", limit=LIMH, what="pf")
centred(mx, fcy - 0.28, "quotes the speech", TINY, colour="#3A3A3A", limit=LIMH,
        what="qw")
centred(mx, fcy - 0.44, "that discuss them", TINY, colour="#3A3A3A", limit=LIMH,
        what="td")
ax.plot([RL + 1.28 + HALF] * 2, [fb_b + 0.12, fb_t - 0.12], color=PURPLE, linewidth=0.7,
        linestyle=(0, (2.5, 2)), zorder=4)
ic_code(cx2, fcy + 0.42, PURPLE)
centred(cx2, fcy + 0.06, "code", SUB, weight="bold", limit=LIMH, what="code")
centred(cx2, fcy - 0.12, "resolves the quote", TINY, colour="#3A3A3A", limit=LIMH,
        what="rq")
centred(cx2, fcy - 0.28, "to a word index,", TINY, colour="#3A3A3A", limit=LIMH,
        what="wi")
centred(cx2, fcy - 0.44, "then splices there", TINY, colour="#3A3A3A", limit=LIMH,
        what="sp")

# ---------------------------------------------------------------- wiring
def straight(p0, p1, colour):
    ax.add_patch(FancyArrowPatch(p0, p1, color=colour, linewidth=1.1, arrowstyle="-|>",
                                 mutation_scale=9, zorder=2))


def elbow(p0, p1, colour, mid):
    x0, y0 = p0
    x1, y1 = p1
    ax.plot([x0, mid], [y0, y0], color=colour, linewidth=1.1, solid_capstyle="round",
            zorder=2)
    ax.plot([mid, mid], [y0, y1], color=colour, linewidth=1.1, solid_capstyle="round",
            zorder=2)
    straight((mid, y1), p1, colour)


# Out of the TOP and the BOTTOM of the Lecture box, not its right edge: the two channels
# then read as a split rather than as two lines leaving one point.
LX, LTOP, LBOT = 1.00, yM + 0.87, yM - 0.87
ax.plot([LX, LX], [LTOP, yA], color=BLUE, linewidth=1.1, solid_capstyle="round", zorder=2)
straight((LX, yA), (aud_l, yA), BLUE)
ax.plot([LX, LX], [LBOT, yV], color=ORANGE, linewidth=1.1, solid_capstyle="round",
        zorder=2)
straight((LX, yV), (frm_l, yV), ORANGE)
straight((aud_r, yA), (asr_l, yA), BLUE)
straight((frm_r, yV), (ocr_l, yV), ORANGE)
straight((ocr_r, yV), (win_l, yV), ORANGE)
straight((win_r, yV), (fml_l, yV), ORANGE)
elbow((asr_r, yA), (RL, fcy + 0.34), BLUE, mid=9.80)
elbow((fml_r, yV), (RL, fcy - 0.38), ORANGE, mid=9.80)

ax.text((asr_r + 9.80) / 2, yA + 0.22, "transcript with word-level timestamps", fontsize=SUB,
        color=BLUE, ha="center", va="bottom", zorder=4)

# Evaluation dots and their key were removed at the author's request, 2026-10-10. The
# Limitations say in prose which stages carry a number.

# OUTPUT: the whole right block below fusion, with the real example inside it.
ob_b, ob_t = 0.42, 2.30
ax.add_patch(FancyBboxPatch((RL, ob_b), RR - RL, ob_t - ob_b,
                            boxstyle="round,pad=0.03,rounding_size=0.10", linewidth=1.2,
                            edgecolor=GREEN, facecolor=TINT[GREEN], zorder=3))
straight(((RL + RR) / 2, fb_b), ((RL + RR) / 2, ob_t), PURPLE)
centred((RL + RR) / 2, ob_t - 0.30, "Enriched transcript", TITLE, weight="bold",
        limit=RR - RL - 0.3, what="Enriched transcript")
centred((RL + RR) / 2, ob_t - 0.52, "formulas spliced into the transcript", SUB,
        colour="#3A3A3A", limit=3.6, what="outsub")
ax.plot([RL + 0.16, RR - 0.16], [ob_t - 0.78] * 2, color=GREEN, linewidth=0.7, zorder=4)
EXF, MATHF = 6.3, 7.4
centred((RL + RR) / 2, ob_t - 0.88, "example", SUB, colour="#1C6B50", weight="bold",
        limit=RR - RL - 0.3, what="head")
mid = (RL + RR) / 2
centred(mid, ob_t - 1.12, "\u2026you have an approximation to the first", EXF,
        limit=RR - RL - 0.3, what="l1")
centred(mid, ob_t - 1.30, "derivative of this function y", EXF, limit=RR - RL - 0.3, what="l2")
t = ax.text(mid, ob_t - 1.56,
            r"$\left[\,y^{\prime}(x)\approx\frac{y(x+h)-y(x)}{h}\,\right]$",
            fontsize=MATHF, ha="center", va="center", color=INK, zorder=5)
if width_of(t) > RR - RL - 0.3:
    raise SystemExit("formula too wide")
centred(mid, ob_t - 1.80, "by this expression here\u2026", EXF, limit=RR - RL - 0.3,
        what="l3")

fig.savefig(OUT)
print("wrote", OUT)
