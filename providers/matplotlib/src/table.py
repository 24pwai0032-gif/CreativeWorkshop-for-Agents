"""Read a CSV the way people write them: any separator, 1,234.5 or 1.234,5, currency signs, percent signs and gaps."""
import codecs
import csv
import datetime
import io
import math
import re

SIGNS = "$€£¥₹₩₽₺₨"
EMPTY = {"", "-", "–", "—", "n/a", "na", "nan", "null", "none", "#n/a"}
NUMBER = re.compile(rf"^(?P<open>\()?(?P<minus>[-+−])?\s*(?P<before>[{SIGNS}])?\s*(?P<minus2>[-−])?(?P<digits>\d[\d.,'\s\u00a0\u202f]*|[.,]\d+)"
                    rf"(?P<power>[eE][-+]?\d+)?\s*(?P<after>[%{SIGNS}])?(?P<close>\))?$")
DATES = ("%Y-%m-%d", "%Y/%m/%d", "%Y-%m", "%b %Y", "%B %Y")


class Stop(Exception):
    """The table is fine but cannot be drawn like this; says why and what to do instead."""

    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix


def _text(path):
    with open(path, "rb") as f:
        data = f.read()
    if data.startswith(b"PK"):
        raise Stop("table.not-csv", "this is an office file and not a CSV", "save the sheet as CSV first, or use document.convert.office-format")
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise Stop("table.encoding", "the table is not in UTF-8", "save it as CSV UTF-8 and try again") from None


def _rows(text):
    """(rows, separator). The right separator cuts the rows into the most cells of the same number."""
    best = None
    for separator in ",;\t|":
        rows = [[cell.strip() for cell in row] for row in csv.reader(io.StringIO(text), delimiter=separator)]
        rows = [row for row in rows if any(row)]
        if not rows:
            continue
        widths = [len(row) for row in rows]
        usual = max(set(widths), key=widths.count)
        score = (usual > 1, widths.count(usual) / len(rows), usual)
        if best is None or score > best[0]:
            best = score, rows, separator
    if best is None or len(best[1]) < 1 or not best[0][0]:
        raise Stop("table.one-column", "the table needs a column with names and at least one column with numbers",
                   "use a CSV such as: month,visitors")
    rows = best[1]
    width = max(len(row) for row in rows)
    return [row + [""] * (width - len(row)) for row in rows], best[2]


def _comma_is_decimal(cells, separator):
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
    return -value if match["open"] or match["minus"] in ("-", "−") or match["minus2"] else value


def _date(cell):
    for form in DATES:
        try:
            return datetime.datetime.strptime(cell, form)
        except ValueError:
            pass
    raise ValueError(cell)


def _all(convert, cells):
    """The converted cells, or None when one of them is something else."""
    try:
        return [convert(cell) for cell in cells]
    except ValueError:
        return None


class Table:
    """names: the first column. axis: the same as dates or numbers, or None. series: {heading: numbers}."""

    def __init__(self, path, columns=""):
        rows, separator = _rows(_text(path))
        comma = _comma_is_decimal([cell for row in rows for cell in row], separator)

        def convert(cell):
            return number(cell, comma)

        first = _all(convert, rows[0][1:])
        years = first and all(v is not None and v == int(v) and 1900 <= v <= 2100 for v in first)
        headed = not first or not any(rows[0][1:]) or not rows[0][0] or years and len(rows[0]) > 2
        head, body = (rows[0], rows[1:]) if headed else ([""] * len(rows[0]), rows)
        if not body:
            raise Stop("table.empty", "the table has headings and no rows", "add at least one row with numbers")
        self.heading, self.names = head[0], [row[0] for row in body]
        self.axis = _all(_date, self.names) if all(self.names) else None
        self.dates = self.axis is not None
        if not self.dates:
            values = _all(convert, self.names)
            self.axis = values if values and None not in values else None

        wanted = [name.strip().casefold() for name in columns.split(",") if name.strip()]
        self.series, self.skipped, units = {}, [], set()
        for at in range(1, len(head)):
            cells = [row[at] for row in body]
            name = head[at] or (f"Column {at + 1}" if len(head) > 2 else "")
            if wanted and name.casefold() not in wanted or not any(cells):
                continue
            values = _all(convert, cells)
            if values is None or all(value is None for value in values):
                if wanted:
                    wrong = next((c for c in cells if _all(convert, [c]) is None), "")
                    raise Stop("table.not-numbers", f"column {name} holds {wrong!r}, which is not a number", "correct the cell or choose other columns")
                self.skipped.append(name)
                continue
            while name in self.series:
                name += " "
            self.series[name] = values
            for match in map(NUMBER.match, cells):
                if match:
                    units.add(match["before"] or match["after"] or "")
        missing = [name for name in wanted if name not in {n.strip().casefold() for n in self.series}]
        if missing:
            raise Stop("setting.invalid", f"there is no column {missing[0]!r}", "columns in this table: " + ", ".join(filter(None, head[1:])))
        if not self.series:
            cell = next((c for row in body for c in row[1:] if c and _all(convert, [c]) is None), "")
            raise Stop("table.no-numbers", f"no column holds only numbers; {cell!r} is not one", "remove words from the number columns")
        self.unit = units.pop() if len(units) == 1 else ""
