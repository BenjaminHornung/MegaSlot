#!/usr/bin/env python3
"""Checks a sorted graph against the launch order it was made from. usage: ordercheck.py dump.tsv [more dumps]

census writes dump.tsv (what runs) and dump.tsv.orig (the first capture, NEFON_GRAPH_LEVEL_ORDER=1). This script knows nothing about
how the graph pass decides. It finds out where every kernel of the first capture went, as a kernel or as the tail of one, and then
goes through all pairs that share a buffer:
  - every kernel and copy of the first capture runs exactly once, a fused one with the same buffers
  - a kernel that depends on an earlier one starts behind a barrier behind it. The only exceptions are the counted arrivals:
    projection and LoRA stage 1 -> stage 2, and all of these -> residual update
  - LoRA stage 2 starts for one column block while the projection still works on others. So what it writes must not overlap, byte for
    byte, what the projection still reads or writes there
  - if the pass has moved the partial sums of a projection, nothing that a later kernel still reads may lie in the new place
  - the buffer for the result of a LoRA stage 1 belongs to one target at a time
"""
import collections, re, sys

COPY = (2, 3, 4, 5, 6)


class Op:
    __slots__ = ("kind", "name", "free", "seq", "rd", "wr", "grid", "bank", "tail", "tr", "tw", "lora", "lr", "lw", "idx", "group")

    def __init__(s, line, idx):
        f = line.rstrip("\n").split("\t")
        s.kind, s.name, s.idx, s.group = int(f[0]), f[1].lstrip("~"), idx, -1
        s.free, s.grid, s.seq, s.bank, s.tail, s.lora = f[1].startswith("~"), int(f[3]), None, None, None, None
        s.rd, s.wr, s.tr, s.tw, s.lr, s.lw = [], [], [], [], [], []
        for a in f[5:]:
            m = re.match(r"([RWrwqu])(0x[0-9a-f]+|\(nil\))\|(HOST)?(.*)$", a)
            if m:
                if m[2] == "(nil)":
                    continue
                reg = m[4].rsplit("+", 1)[0] if "+" in m[4] else m[4]
                {"R": s.rd, "W": s.wr, "r": s.tr, "w": s.tw, "q": s.lr, "u": s.lw}[m[1]].append((int(m[2], 16), reg))
            elif re.fullmatch(r"B\d+", a):
                s.bank = int(a[1:])
            elif re.fullmatch(r"T0x\w+:\d+", a):
                c, t = a[1:].split(":")
                s.tail = (c, int(t))
            elif re.match(r"L0x\w+:", a):
                v = a[1:].split(":")
                s.lora = dict(counter=v[0], stage1=v[1] == "1", slot=int(v[2]), kind=int(v[3]), M=int(v[4]), i=int(v[5]), o=int(v[6]),
                              stride=int(v[7]), groups=int(v[8]), part=0 if v[9] == "(nil)" else int(v[9], 16), bytes=int(v[10]))
            elif a.startswith("#"):
                s.seq = int(a[1:])


def graphs(path, only_graph):
    out = []
    for i, l in enumerate(open(path)):
        o = Op(l, i)
        if o.kind == 1:
            out.append([])
        elif out and (not only_graph or l.split("\t", 3)[2] == "1"):
            out[-1].append(o)
    return out


def check(path):
    bad, info = [], collections.Counter()
    new, old = graphs(path, True), graphs(path + ".orig", False)
    if len(new) != len(old):
        return ["%d graphs, %d originals" % (len(new), len(old))], info
    for N, O in zip(new, old):
        if O:
            one(N, O, bad, info)
    return bad, info


def one(N, O, bad, info):
    info["graphs"] += 1
    fence = lambda o: "any_order_fence" in o.name
    s1name = lambda o: "runtime_lora_" in o.name and "stage1" in o.name
    s2name = lambda o: "runtime_lora_" in o.name and "stage2" in o.name
    O = [o for o in O if not fence(o)]
    for i, o in enumerate(O):
        o.idx = i
    by_seq = {o.seq: o for o in O if o.kind == 0}
    g = 0
    for i, o in enumerate(N):
        o.idx = i
        if o.kind in COPY:
            g += 2
            o.group = g - 1
        else:
            g += 0 if o.free else 1
            o.group = g
    # LoRA pairs of the first capture: stage 2 and the last stage 1 that wrote the buffer it reads
    pair_of, h_of = {}, {}
    for j in O:
        if j.kind != 0 or not s2name(j):
            continue
        reads = {p for p, _ in j.rd}
        for i in reversed(O[:j.idx]):
            if i.kind == 0 and s1name(i) and i.wr and i.wr[0][0] in reads:
                pair_of[j.idx] = i.idx
                h_of[j.idx] = h_of[i.idx] = i.wr[0][0]
                break
        else:
            bad.append("stage 2 without stage 1: %s #%s" % (j.name, j.seq))
    place = {}  # original index -> (group, "own" or "tail", host)

    def put(i, *where):
        if i in place:
            bad.append("runs twice: %s #%s" % (O[i].name, O[i].seq))
        place[i] = where

    copies = [o for o in O if o.kind in COPY]
    ran = [o for o in N if o.kind in COPY]
    if [(o.kind, o.rd, o.wr) for o in copies] != [(o.kind, o.rd, o.wr) for o in ran]:
        bad.append("copies differ")
    for a, b in zip(copies, ran):
        put(a.idx, b.group, "own", b)
    chain = set()  # (i, j): j is counted behind i, no barrier needed
    done_by = {}  # original projection -> original stage 2 that runs as its tail
    windows = collections.defaultdict(list)
    fused1 = {}
    for o in N:  # fused stage-1 kernels wait for their projection
        if o.kind == 0 and o.lora and o.lora["stage1"]:
            if o.lora["counter"] in fused1:
                bad.append("two open stage-1 kernels with the same counters")
            fused1[o.lora["counter"]] = o
        elif o.kind == 0 and o.lora:
            s1, p, L = fused1.pop(o.lora["counter"], None), by_seq.get(o.seq), o.lora
            if s1 is None or p is None: # it may stand in an earlier level, if this one is too wide
                bad.append("projection %s without its stage 1" % o.seq)
                continue
            if {k: v for k, v in s1.lora.items() if k not in ("stage1", "part", "bytes")} != {k: v for k, v in L.items() if k not in ("stage1", "part", "bytes")}:
                bad.append("stage 1 and projection disagree: #%s" % o.seq)
            if s1.grid != L["groups"] or s1.lr != o.lr or s1.lw != o.lw:
                bad.append("stage 1 starts %d groups, counts %d: #%s" % (s1.grid, L["groups"], o.seq))
            y = L and o.lw[0][0]
            j = next((q for q in O[p.idx + 1:] if q.kind == 0 and s2name(q) and q.wr and q.wr[0][0] == y), None)
            if j is None or j.idx not in pair_of:
                bad.append("no original stage 2 for projection #%s" % o.seq)
                continue
            i = O[pair_of[j.idx]]
            h = h_of[j.idx]
            win = s1.wr[0][0]
            if set(s1.rd) != set(i.rd) or [w for w in j.wr] != o.lw or {r for r in j.rd if r[0] != h} != {r for r in o.lr if r[0] != win}:
                bad.append("fused LoRA has other buffers than the original: #%s" % j.seq)
            put(i.idx, s1.group, "own", s1)
            put(j.idx, o.group, "tail", o)
            chain |= {(p.idx, j.idx), (i.idx, j.idx)}
            done_by[p.idx] = j.idx
            windows[win].append((s1.group, o.group, j.seq))
            info["fused LoRA"] += 1
            # stage 1 runs beside the projection, stage 2 beside the rest of it: exact byte ranges
            M, n, out = L["M"], L["i"], L["o"]
            row = lambda q, b: (q, q + b)
            ywr = [row(o.lw[0][0], M * out * 4)] + ([row(o.lw[1][0], M * out * 2)] if len(o.lw) > 1 else [])
            hw = row(win, 3 * M * L["stride"] * 4)
            partial = row(L["part"], L["bytes"]) if L["bytes"] else (0, 0)
            pread = [row(a, M * n * 2) for a, _ in o.rd[:1]]  # rotated input. Weights and signs are never written
            for what, a in (("rotated output", ywr[1:]), ("result", ywr[:1])):
                for b, name in [(partial, "partial sums"), (hw, "stage-1 result")] + [(q, "input of the projection") for q in pread]:
                    if any(x[0] < b[1] and b[0] < x[1] for x in a):
                        bad.append("%s overlaps the %s: #%s" % (what, name, o.seq))
            if len(ywr) > 1 and ywr[0][0] < ywr[1][1] and ywr[1][0] < ywr[0][1]:
                bad.append("rotated output overlaps the result: #%s" % o.seq)
            if L["bytes"] and o.wr[0][0] != L["part"]:
                bad.append("partial sums are not where the projection writes: #%s" % o.seq)
            if L["bytes"] and any(partial[0] < q[1] and q[0] < partial[1] for q in pread + ywr[:1]):
                bad.append("partial sums overlap input or result: #%s" % o.seq)
            if L["bytes"] and p.wr[0][0] != L["part"]:
                info["moved partial sums"] += 1
                for q in O[p.idx + 1:]:
                    for a, reg in q.rd:
                        if reg == p.wr[0][1] and a < partial[1] and all((a, reg) not in x.wr for x in O[p.idx:q.idx]):
                            bad.append("moved partial sums of #%s may hit data that %s #%s reads" % (o.seq, q.name, q.seq))
    for c in fused1:
        bad.append("stage 1 without projection, counters " + c)
    crews = collections.defaultdict(list)
    for o in N:
        if o.kind != 0 or fence(o) or (o.lora and o.lora["stage1"] and not o.tail):
            continue
        if not (o.lora and o.lora["stage1"]):
            if o.seq not in by_seq:
                bad.append("unknown kernel %s #%s" % (o.name, o.seq))
                continue
            p = by_seq[o.seq]
            own_h = h_of.get(p.idx) if (s1name(p) or s2name(p)) else None
            part = p.wr[0][0] if o.lora and p.wr else None  # the pass may move the partial sums of a projection with a LoRA tail
            same = lambda a, b: len(a) == len(b) and all(x == y or x[0] in (own_h, part) for x, y in zip(a, b))
            if p.name != o.name or not same(p.rd, o.rd) or not same(p.wr, o.wr):
                bad.append("kernel changed its arguments: %s #%s" % (o.name, o.seq))
            put(p.idx, o.group, "own", o)
        if o.tail:
            crews[o.tail[0]].append(o)
            hosts = [x for x in crews[o.tail[0]] if not (x.lora and x.lora["stage1"])]
            helpers = [x for x in crews[o.tail[0]] if x.lora and x.lora["stage1"]]
            if len(hosts) * 24 == o.tail[1] and o is hosts[-1]:
                if {x.lora["counter"] for x in helpers} != {x.lora["counter"] for x in hosts if x.lora}:
                    bad.append("a stage 1 does not know the residual update behind its projection: #%s" % o.seq)
                ps = [by_seq[x.seq].idx for x in hosts]
                want = (sorted(o.tr), sorted(o.tw))
                u = next((q for q in O[max(ps) + 1:] if q.kind == 0 and "wide_res_write_and_dual_read" in q.name and (sorted(q.rd), sorted(q.wr)) == want), None)
                if u is None:
                    bad.append("no original residual update for #%s" % o.seq)
                else:
                    put(u.idx, o.group, "tail", o)
                    for p in ps:
                        chain.add((p, u.idx))
                        if p in done_by:
                            chain |= {(done_by[p], u.idx), (pair_of[done_by[p]], u.idx)}
                    info["fused updates"] += 1
                del crews[o.tail[0]]
    for c in crews:
        bad.append("residual update never runs, counter " + c)
    for o in O:
        if o.idx not in place:
            bad.append("never runs: %s #%s" % (o.name, o.seq))
    for j, i in pair_of.items():  # pairs that stay kernels: both use the same new buffer
        if i in place and j in place and place[j][1] == "own" and place[i][1] == "own":
            a, b = place[i][2], place[j][2]
            if a.wr[0][0] not in {p for p, _ in b.rd}:
                bad.append("stage 1 and stage 2 use different buffers: #%s" % O[j].seq)
            windows[a.wr[0][0]].append((a.group, b.group, O[j].seq))
            info["LoRA pairs left"] += 1
    for w, use in windows.items():
        use.sort()
        for a, b in zip(use, use[1:]):
            if b[0] <= a[1]:
                bad.append("two targets use one stage-1 buffer at the same time: #%s #%s" % (a[2], b[2]))
    # every pair with a shared buffer keeps its order
    touch = collections.defaultdict(list)
    for o in O:
        for t, l in (("R", o.rd), ("W", o.wr)):
            for p, reg in l:
                if h_of.get(o.idx) == p:
                    reg = "result of stage 1 for #%d" % (o.idx if s1name(o) else pair_of[o.idx])
                touch[reg].append((o.idx, t))
    pairs = 0
    for reg, l in touch.items():
        for b in range(len(l)):
            j, tj = l[b]
            for a in range(b):
                i, ti = l[a]
                if i == j or (ti == "R" and tj == "R") or i not in place or j not in place:
                    continue
                pairs += 1
                if place[i][0] < place[j][0] or (i, j) in chain:
                    continue
                bad.append("%s #%s must run before %s #%s (%s)" % (O[i].name, O[i].seq, O[j].name, O[j].seq, reg))
    info["dependent pairs"] += pairs
    info["kernels"] += sum(o.kind == 0 for o in N)
    info["levels"] += len({o.group for o in N if o.kind == 0})


if __name__ == "__main__":
    fail = 0
    for p in sys.argv[1:]:
        b, info = check(p)
        fail += len(b)
        print(p.split("/")[-1], ", ".join("%s %d" % (k, info[k]) for k in ("graphs", "kernels", "levels", "fused LoRA", "LoRA pairs left", "moved partial sums", "fused updates", "dependent pairs")),
              "errors", len(b))
        for x in b[:8]:
            print("   ", x)
    sys.exit(1 if fail else 0)
