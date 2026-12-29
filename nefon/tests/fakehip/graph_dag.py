#!/usr/bin/env python3
"""graph_dag.py dump.tsv...: how many barriers a captured kernel graph really needs.

Reads a census dump (one line per kernel with its read and written regions). A const pointer counts as read, any other as
read and written, and a whole arena allocation counts as one region, so the result is on the safe side."""
import collections, re, sys


def load(path):
    nodes = []
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        if int(f[0]) not in (0, 2, 3, 4, 6) or f[2] != "1":  # kernels, copies and memsets inside the graph
            continue
        rd, wr = set(), set()
        for a in f[5:]:
            m = re.match(r"([RW])(\S+?)\|(HOST)?(.*)$", a)
            if m:
                reg = m.group(4)
                (wr if m.group(1) == "W" else rd).add(reg.rsplit("+", 1)[0] if "+" in reg else (reg or m.group(2)))
        nodes.append((f[1], rd, wr))
    return nodes


def groups(nodes):  # order kept: a node joins the running group if it conflicts with none of its members
    n, rd, wr = 0, set(), set()
    for _, r, w in nodes:
        if n == 0 or w & (rd | wr) or r & wr:
            n, rd, wr = n + 1, set(), set()
        rd |= r
        wr |= w
    return n


def levels(nodes):  # reordering allowed: longest dependency chain
    last_w, last_r, out = {}, {}, []
    for _, r, w in nodes:
        lv = 1 + max([last_w.get(x, 0) for x in r | w] + [last_r.get(x, 0) for x in w], default=0)
        out.append(lv)
        for x in r:
            last_r[x] = max(last_r.get(x, 0), lv)
        for x in w:
            last_w[x] = lv
    return out


for p in sys.argv[1:]:
    nodes = load(p)
    lv = levels(nodes)
    width = collections.Counter(collections.Counter(lv).values())
    print(f"{p}: {len(nodes)} nodes, {groups(nodes)} barriers in today's order, {max(lv)} levels with reordering, level widths {dict(sorted(width.items()))}")
