"""
Every table in the paper, as CSV files, from the same code that builds the write-up (build_report3.py).

    python paper_tables.py   -> ../outputs/tables/paper/<Table>.csv and ../outputs/paper_tables.pkl

build_report3.py lays out each table as rows of text; this script runs it, keeps those rows, and pairs each with
its caption. Write-up Table C1 is the paper's Table 3; write-up Tables C2-C4 are not in the paper.
The 6+ rows use the paper's label, 'Elevated or very elevated'.
"""
import pickle
import re

import pandas as pd

import build_report as B
import build_report3 as B3
from run_all import OUT

RENAME = {"Table C1": "Table 3"}   # write-up label -> paper label
DEST = OUT / "tables" / "paper"


def flatten(items):
    for it in items:
        if isinstance(it, list):
            yield from flatten(it)
        elif it is not None:
            yield it


def clean(c):
    c = re.sub(r"<[^>]+>", "", str(c)).replace("Elevated or higher", "Elevated or very elevated").replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    return c.replace("&nbsp;", " ").strip()


def main():
    captured = {}
    real = B.render_docx

    def capture(story, path):
        captured["story"] = list(flatten(story))
        real(story, path)

    B.render_docx = capture
    B3.main()
    B.render_docx = real
    DEST.mkdir(parents=True, exist_ok=True)
    tables, caption = {}, None
    for it in captured["story"]:
        if it[0] == "p" and it[1].startswith("<b>Table"):
            caption = clean(it[1])
        elif it[0] == "table" and caption:
            label = re.match(r"(Table [A-Z]?\d+)", caption).group(1)
            label = RENAME.get(label, label)
            rows, nh = it[1], it[2]
            body = [[clean(c) for c in r] for r in rows]
            width = max(len(r) for r in body)
            body = [r + [""] * (width - len(r)) for r in body]
            if nh == 1:
                cols = body[0]
            else:  # join multi-row headers, carrying group names across their spanned columns
                heads, cols = body[:nh], []
                for j in range(width):
                    parts = []
                    for h in heads:
                        v = h[j]
                        if not v:
                            k = j
                            while k > 0 and not h[k] and h is heads[0]:
                                k -= 1
                            v = h[k] if h is heads[0] and k > 0 else ""
                        if v:
                            parts.append(v)
                    cols.append(" | ".join(parts))
            cols = [c or "Variable" for c in cols]
            seen, uniq = {}, []
            for c in cols:
                seen[c] = seen.get(c, 0) + 1
                uniq.append(c if seen[c] == 1 else f"{c} ({seen[c]})")
            df = pd.DataFrame(body[nh:], columns=uniq)
            tables[label] = (caption, df)
            df.to_csv(DEST / f"{label.replace(' ', '_')}.csv", index=False)
            caption = None
    pickle.dump(tables, open(OUT / "paper_tables.pkl", "wb"))
    print("Tables:", ", ".join(tables))


if __name__ == "__main__":
    main()
