"""Read a CSV the way people write them: any separator, 1,234.5 or 1.234,5, currency signs, percent signs and gaps."""
import codecs
import csv
import io
import math
import re

from stop import Stop

SIGNS = "$€£¥₹₩₽₺₨"
EMPTY = {"", "-", "–", "—", "..", "n/a", "na", "nan", "null", "none", "#n/a"}
NUMBER = re.compile(rf"^(?P<open>\()?(?P<minus>[-+−])?\s*(?P<before>[{SIGNS}])?\s*(?P<digits>\d[\d.,'\s\u00a0\u202f]*|[.,]\d+)"
                    rf"(?P<power>[eE][-+]?\d+)?\s*(?P<after>[%{SIGNS}])?(?P<close>\))?$")


def rows_of(path):
    """(rows of the same width, separator). A list with one name on each line is a table with one column."""
    with open(path, "rb") as f:
        data = f.read()
    if data.startswith(b"PK"):
        raise Stop("table.not-csv", "this is an office file and not a CSV", "save the sheet as CSV first, or use document.convert.office-format")
    try:
        text = data.decode("utf-16" if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig")
    except UnicodeDecodeError as exc:
        raise Stop("table.encoding", "the table is not in UTF-8", "save it as CSV UTF-8 and try again") from exc
    best = None
    for separator in ",;\t|":
        rows = [[cell.strip() for cell in row] for row in csv.reader(io.StringIO(text), delimiter=separator)]
        rows = [row for row in rows if any(row)]
        if not rows:
            raise Stop("table.empty", "the table is empty", "write a name of a country and a number on each line, such as: France,68")
        widths = [len(row) for row in rows]
        usual = max(set(widths), key=widths.count)
        score = usual > 1, widths.count(usual) / len(rows), usual
        if best is None or score > best[0]:
            best = score, rows, separator
    width = max(len(row) for row in best[1])
    return [row + [""] * (width - len(row)) for row in best[1]], best[2]


def comma_is_decimal(cells, separator):
    """Whether 1,5 means one and a half in this table. 1,234 alone could be both; the separator tells which is usual."""
    digits = [match["digits"] for match in map(NUMBER.match, cells) if match]
    if any(re.search(r",\d{3}\.\d", d) or d.count(",") > 1 for d in digits):
        return False
    if any(re.search(r"\.\d{3},\d", d) or d.count(".") > 1 or re.search(r",(\d{1,2}|\d{4,})$", d) for d in digits):
        return True
    return separator == ";" and not any(re.search(r"\.(\d{1,2}|\d{4,})$", d) for d in digits)


def number(cell, comma=False):
    """The number in a cell, None for an empty one, or ValueError."""
    if cell.lower() in EMPTY:
        return None
    match = NUMBER.match(cell)
    if not match or bool(match["open"]) != bool(match["close"]):
        raise ValueError(cell)
    digits = re.sub(r"['\s\u00a0\u202f]", "", match["digits"])
    digits = digits.replace(".", "").replace(",", ".") if comma else digits.replace(",", "")
    value = float(digits + (match["power"] or ""))
    if not math.isfinite(value):
        raise ValueError(cell)
    return -value if match["open"] or match["minus"] in ("-", "−") else value


def sign_of(cells):
    """The $ or % that every number in the column has."""
    signs = {match["before"] or match["after"] or "" for match in map(NUMBER.match, cells) if match}
    return signs.pop() if len(signs) == 1 else ""
