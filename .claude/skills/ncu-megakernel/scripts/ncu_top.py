"""The hot SASS instructions of one ncu report, read from its CSV source page.

    ncu --import <report>.ncu-repz --page source --print-source sass --csv > r.csv
    python3 -I ncu_top.py r.csv [N]
With a report from a -lineinfo build and `--print-source cuda,sass` the CSV starts with
"File Path" and the script ranks source lines and files instead (see by_line).

Prints the N instructions with the most warp-stall samples (or the most executions, when the
report has no samples: the basic set does not sample), the stall share by opcode, and the global
memory instructions grouped by opcode, address space and access size (in bits) with the sectors
they request and the sectors the rule calls excessive. Reads a file only; no GPU.
"""
import csv
import sys
from collections import defaultdict


def num(s):
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return 0.0


def opcode(src):
    return [t for t in src.split() if not t.startswith("@")][0]


def by_line(rows, top_n):
    """Source lines of a `--print-source cuda,sass --csv` page: one block per file, one row per
    line (its first cell is the line number) followed by that line's SASS rows (first cell
    empty). Samples go to the innermost inlined line, so a header line is shared by all its
    callers; the CLI has no per-call-site split."""
    lines, files, path = [], defaultdict(float), None
    for r in rows:
        if len(r) > 1 and r[0] == "File Path":
            path = r[1]
        elif len(r) > 7 and r[0].isdigit():
            n = num(r[4])
            lines.append((n, path, r[0], r[1].strip(), num(r[7])))
            files[path] += n
    total = sum(n for n, *_ in lines) or 1.0
    print(f"{len(lines)} source lines in {len(files)} files; {total:,.0f} stall samples")
    for n, path, ln, text, ex in sorted(lines, reverse=True)[:top_n]:
        print(f"{100 * n / total:5.1f}%  {path.split('/src/')[-1]}:{ln}  {text[:70]}")
    print("by file:", ", ".join(f"{p.split('/src/')[-1]} {100 * v / total:.0f}%" for p, v in
                                sorted(files.items(), key=lambda kv: -kv[1])[:6]))


def main():
    rows = list(csv.reader(open(sys.argv[1])))
    top_n = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    if rows and rows[0] and rows[0][0] == "File Path":
        return by_line(rows, top_n)
    start = next(i for i, r in enumerate(rows) if r and r[0] == "Address")
    ix = {h: j for j, h in enumerate(rows[start])}
    data = rows[start + 1:]
    col = "Warp Stall Sampling (All Samples)"
    if col not in ix or sum(num(r[ix[col]]) for r in data) == 0:
        col = "Instructions Executed"
    total = sum(num(r[ix[col]]) for r in data) or 1.0
    print(f"{len(data)} instructions; ranked by '{col}' (total {total:,.0f})")
    for r in sorted(data, key=lambda r: -num(r[ix[col]]))[:top_n]:
        print(f"{100 * num(r[ix[col]]) / total:5.1f}%  {r[ix['Address']][-6:]}  {r[ix['Source']]}")
    share = defaultdict(float)
    for r in data:
        share[opcode(r[ix["Source"]]).split(".")[0]] += num(r[ix[col]])
    print("share by opcode:", ", ".join(f"{k} {100 * v / total:.1f}%" for k, v in
                                        sorted(share.items(), key=lambda kv: -kv[1])[:8]))
    if "Access Size" not in ix:
        return
    mem = defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    for r in data:
        size = r[ix["Access Size"]]
        if size in ("-", ""):
            continue
        k = (opcode(r[ix["Source"]]).split(".")[0], r[ix["Address Space"]], size + " bit")
        mem[k][0] += 1
        mem[k][1] += num(r[ix["Instructions Executed"]])
        mem[k][2] += num(r[ix["L2 Theoretical Sectors Global"]])
        mem[k][3] += num(r[ix["L2 Theoretical Sectors Global Excessive"]])
    print("memory instructions: opcode, space, width: static, executed, sectors, excessive sectors")
    for k, v in sorted(mem.items(), key=lambda kv: -kv[1][2])[:10]:
        print(" ", *k, f"{v[0]}  {v[1]:,.0f}  {v[2]:,.0f}  {v[3]:,.0f}")


main()
