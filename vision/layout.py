"""Rebuilding readable text from OCR bounding boxes.

Layout matters as much as characters here: the point of OCR'ing a screenshot is
to paste something shaped like what was on screen. Both OCR backends reduce
their output to :class:`TextBox` and hand it to :func:`reconstruct_from_boxes`,
so line breaks, columns and paragraph gaps are recovered the same way whichever
engine produced the text.

Everything in this module is pure — no torch, no WinRT — so it is cheap to test.
"""

from __future__ import annotations

import logging
import statistics

logger = logging.getLogger(__name__)

# All spacing decisions are expressed as multiples of the median box height, so
# they hold at any screenshot resolution or font size.
# Measured on rendered text, adjacent words sit only 0.03–0.25 box-heights apart
# and sometimes *overlap*, while a column gutter is 13h+. So gap size cannot tell
# a split word from a word boundary, and we never try: separate boxes always get
# at least a space. A stray space inside one long word is a far smaller harm than
# merging every word on the line.
_WORD_GAP = 2.0  # below this, an ordinary space; above it, a column gutter
_LINE_GAP = 1.2  # vertical gap above this is a paragraph break
_SAME_LINE_CENTER = 0.6  # y-center drift tolerated within one line
_SAME_LINE_OVERLAP = 0.4  # vertical overlap fraction that keeps boxes on a line
_GUTTER = "    "  # what a column/table gap becomes in the pasted text

# Leading indent is the one measurement that is *not* in box-heights: an indent
# is written in characters, so characters are the honest unit, and the median
# character width is readable straight off the boxes we already have.
# The dead zone is what protects prose. A left margin is only reproduced once a
# line sits at least this many characters right of the block's own leftmost
# line, so ragged edges and the odd bearing difference round to no indent at
# all and ordinary paragraphs come out exactly as they did before.
_INDENT_MIN_CHARS = 2.0
# One stray box far to the right shouldn't be able to emit a wall of spaces.
_INDENT_MAX_CHARS = 40

# Gluing two boxes with no separator is only safe when the boxes are precise.
# With Windows OCR's word boxes the two populations are cleanly separated:
# the pieces of one token (``my`` ``_`` ``list``) sit at -0.02..+0.07 box-heights
# while genuine word gaps never fall below +0.29. easyocr's boxes have no such
# gap — real word boundaries there measure as low as -0.20 — so that backend
# passes ``glue_gap=None`` and never glues.
WORD_BOX_GLUE_GAP = 0.15


class TextBox:
    """One recognized run of text, reduced to an axis-aligned rectangle."""

    __slots__ = ("x0", "y0", "x1", "y1", "text")

    def __init__(self, x0: float, y0: float, x1: float, y1: float, text: str) -> None:
        self.x0, self.y0, self.x1, self.y1, self.text = x0, y0, x1, y1, text

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def ycenter(self) -> float:
        return (self.y0 + self.y1) / 2

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"TextBox({self.text!r} @ {self.x0:.0f},{self.y0:.0f})"


def _group_lines(boxes: list[TextBox]) -> list[list[TextBox]]:
    """Cluster boxes into visual lines, top to bottom.

    Vertical *overlap* is the primary signal rather than y-center distance
    alone: a heading next to body text has a wildly different center but still
    belongs on its own line, while a subscript shares a line despite the drift.
    """
    lines: list[list[TextBox]] = []
    for box in sorted(boxes, key=lambda b: b.ycenter):
        if lines:
            line = lines[-1]
            top = min(b.y0 for b in line)
            bottom = max(b.y1 for b in line)
            overlap = min(bottom, box.y1) - max(top, box.y0)
            reference = min(bottom - top, box.height) or 1.0
            center = (top + bottom) / 2
            same_line = overlap / reference >= _SAME_LINE_OVERLAP or abs(
                box.ycenter - center
            ) <= _SAME_LINE_CENTER * (box.height or reference)
            if same_line:
                line.append(box)
                continue
        lines.append([box])
    return lines


def _char_width(boxes: list[TextBox]) -> float:
    """Median width of one character, measured across the boxes themselves.

    Robust to a heading or a one-character detection for the same reason the
    height unit is: the median ignores them. Falls back to 1.0 so a degenerate
    set can only produce no indent, never a division error.
    """
    widths = [
        (b.x1 - b.x0) / len(b.text) for b in boxes if b.text and b.x1 > b.x0
    ]
    return statistics.median(widths) if widths else 1.0


def _indent(offset: float, char_width: float) -> str:
    """Leading spaces reproducing a line's left margin, or "" below the dead zone."""
    if char_width <= 0 or offset < _INDENT_MIN_CHARS * char_width:
        return ""
    return " " * min(_INDENT_MAX_CHARS, round(offset / char_width))


def _join_line(line: list[TextBox], unit: float, glue_gap: float | None) -> str:
    """Join one line's boxes, inferring spaces from the gaps between them."""
    ordered = sorted(line, key=lambda b: b.x0)
    out = ordered[0].text
    for previous, box in zip(ordered, ordered[1:]):
        gap = box.x0 - previous.x1
        if glue_gap is not None and gap < glue_gap * unit:
            separator = ""  # pieces of one token, e.g. my_list
        elif gap < _WORD_GAP * unit:
            separator = " "
        else:
            separator = _GUTTER  # column or table gutter; don't collapse it
        out += separator + box.text
    return out


def reconstruct_from_boxes(
    boxes: list[TextBox], glue_gap: float | None = None
) -> str:
    """Rebuild readable text from normalized boxes ("" if there are none).

    ``glue_gap`` enables joining adjacent boxes with no separator when they are
    closer than that many box-heights. Pass it only for a backend whose boxes
    are precise enough to make the distinction (see ``WORD_BOX_GLUE_GAP``);
    the default of ``None`` never glues, which is the safe behaviour.
    """
    if not boxes:
        return ""

    lines = _group_lines(boxes)
    # One unit of "text height" drives every threshold. The median is robust to
    # the odd giant heading or stray one-character detection.
    unit = statistics.median([b.height for b in boxes if b.height > 0] or [1.0])

    # Indentation is relative to the block's own leftmost line, not to the image
    # edge, so a screenshot cropped tight and one with margin produce the same
    # text and the least-indented line always lands flush left.
    char_width = _char_width(boxes)
    margin = min(min(b.x0 for b in ln) for ln in lines)

    out: list[str] = []
    previous_bottom: float | None = None
    for line in sorted(lines, key=lambda ln: min(b.y0 for b in ln)):
        top = min(b.y0 for b in line)
        indent = _indent(min(b.x0 for b in line) - margin, char_width)
        text = indent + _join_line(line, unit, glue_gap)
        if previous_bottom is not None:
            if top - previous_bottom > _LINE_GAP * unit:
                out.append("")  # blank line: paragraph break
            # A hyphen at a line end is soft-wrapping, not punctuation. The
            # continuation's own indent goes with it — it was wrapped, not
            # written there.
            elif out and out[-1].endswith("-") and text.lstrip()[:1].islower():
                out[-1] = out[-1][:-1] + text.lstrip()
                previous_bottom = max(b.y1 for b in line)
                continue
        out.append(text)
        previous_bottom = max(b.y1 for b in line)
    return _trim(out)


def _trim(lines: list[str]) -> str:
    """Join lines, dropping blank ones at either end.

    Deliberately not ``"\\n".join(lines).strip()``: that also strips the *first*
    line's leading spaces, so a block whose first line is indented relative to a
    later one would lose its indent while every other line kept theirs.
    """
    trimmed = [line.rstrip() for line in lines]
    while trimmed and not trimmed[0]:
        trimmed.pop(0)
    while trimmed and not trimmed[-1]:
        trimmed.pop()
    return "\n".join(trimmed)
