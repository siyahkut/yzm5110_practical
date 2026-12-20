"""In-memory reports with localized headers and stable machine codes."""

import csv
import json
from io import StringIO


def export(report, t):
    def dump(value):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)

    stream = StringIO(newline="")
    writer = csv.writer(stream)
    common = {k: v for k, v in report.items() if k != "rows"}
    records = []
    for row in report["rows"]:
        records.append({**common, **row, "status": t(row["decision"])})
    headings = {k: t(k) for k in records[0]}
    writer.writerow(headings.values())
    for record in records:
        cells = []
        for k in headings:
            v = record.get(k)
            cell = v if isinstance(v, str) else dump(v)
            cells.append("'" + cell if cell.lstrip().startswith(("=", "+", "-", "@")) else cell)
        writer.writerow(cells)
    return dump(dict(headings=headings, audit=report)), stream.getvalue().encode("utf-8-sig")
