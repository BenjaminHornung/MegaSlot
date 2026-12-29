#!/usr/bin/env python3
"""Independent check of a dump written with NEFON_GRAPH_ANY_ORDER=1 or NEFON_GRAPH_LEVEL_ORDER=1.
usage: racecheck.py dump.tsv [more dumps]      or      racecheck.py --ref plain.tsv dump.tsv [more dumps]

'~' marks launches without barrier bit, '#n' is the position of the kernel in the original launch order.
'Bn' is the counter bank of a split-K projection kernel (g_exl3_splitk_done[n]).
'T<counter>:<total>' and the lower-case buffers behind it are a residual update that runs as the tail of the kernel, after all
kernels with the same counter have finished (NEFON_GRAPH_TAIL_FUSION=1).

Reported as a race: two kernels that may overlap and share a written buffer or a counter bank, a copy or the end of the graph
right behind a kernel without barrier, and two dependent kernels that changed places. With --ref (a dump of the same run without
fusion) every residual update must also show up exactly once, as a kernel or as a tail, with the same buffers."""
import collections, re, sys

BLOCKS = 24  # column blocks per projection to the model width, 3072 / 128


def accesses(fields, kinds="RW"):
    r = []
    for a in fields:
        m = re.match(r"([RWrw])(\S+?)\|(HOST)?(.*)$", a)
        if m and m.group(1) in kinds:
            reg = m.group(4)
            r.append((m.group(1).upper(), reg.rsplit("+", 1)[0] if "+" in reg else (reg or m.group(2))))
    return r


def clash(a, b):
    for t1, r1 in a:
        for t2, r2 in b:
            if r1 == r2 and "W" in (t1, t2):
                return r1
    return None


def update_id(fields, kinds):  # buffers of a residual update, independent of where it runs and of the address space layout
    out = []
    for a in fields:
        m = re.match(r"([RWrw])(\S+?)\|(?:HOST)?(.*)$", a)
        if m and m.group(1) in kinds:
            reg = m.group(3)
            out.append(m.group(1).upper() + (reg[reg.rfind("+"):] if reg.startswith("@") else reg))
    return tuple(sorted(out))


def check(path, ref=None, verbose=True):
    rows = [l.rstrip("\n").split("\t") for l in open(path)]
    if any(re.match(r"L0x", a) for f in rows for a in f[5:]):
        return [("this graph has LoRA tails", "", "use ordercheck.py")]
    bad, sizes, n, elided, fences, open_ = [], collections.Counter(), 0, 0, 0, False
    grp, last_w, last_any, moved, top, crews, tails, updates = [], {}, {}, 0, 0, {}, 0, collections.Counter()

    def in_order(name, acc, seq):  # dependent kernels keep their order
        for t, r in acc:
            before = last_any if t == "W" else last_w
            if r in before and before[r][0] > seq:
                bad.append(("changed places", before[r][1], name, r))
        for t, r in acc:
            for d in ([last_w, last_any] if t == "W" else [last_any]):
                if r not in d or d[r][0] < seq:
                    d[r] = (seq, name)

    for f in rows:
        k = int(f[0])
        if f[2] != "1":
            continue
        if k == 0:
            n += 1
            free, own, tail, crew = f[1].startswith("~"), accesses(f[5:]), [], None
            fences += "any_order_fence" in f[1]
            seq = int(f[-1][1:]) if f[-1].startswith("#") else 0
            moved += seq < top
            top = max(top, seq)
            bank = [a for a in f[5:] if re.fullmatch(r"B\d+", a)]
            if "wide_res_write_and_dual_read" in f[1]:
                updates[update_id(f[5:], "RW")] += 1
            in_order(f[1], own, seq)
            t = [a for a in f[5:] if re.match(r"T0x\w+:\d+$", a)]
            if t:
                counter, total = t[0][1:].split(":")
                c = crews.setdefault(counter, dict(count=0, seqs=[], id=len(crews) + n * 1000))
                c["count"] += BLOCKS
                c["seqs"].append(seq)
                crew = c["id"]
                if c["count"] == int(total):  # nobody arrives after this kernel: the update runs here or in an overlapping partner
                    tail = accesses(f[5:], "rw")
                    tails += 1
                    updates[update_id(f[5:], "rw")] += 1
                    del crews[counter]
                elif c["count"] > int(total):
                    bad.append(("too many arrivals", f[1], counter))
            if free:
                elided += 1
            else:
                if grp:
                    sizes[len(grp)] += 1
                grp = []
            for g in grp:
                if bank and bank == g["bank"]:
                    bad.append(("same counter bank", g["name"], f[1]))
                partner = crew is not None and crew == g["crew"]
                for a, b in ((own, g["own"]), (own, g["tail"]), (tail, g["own"]), (tail, g["tail"])):
                    r = clash(a, b)
                    if r and not (partner and (a is tail or b is g["tail"])):
                        bad.append((g["name"], f[1], r))
            grp.append(dict(name=f[1], own=own, tail=tail, bank=bank, crew=crew))
            if tail:
                in_order("tail of " + f[1], tail, max(c["seqs"]) + 0.5)
            open_ = free
        elif k in (2, 3, 4, 5, 6):
            if open_:
                bad.append(("command after a kernel without barrier", f[1], ""))
            grp, open_ = [], False
    if open_:
        bad.append(("graph ends on a kernel without barrier", "", ""))
    if crews:
        bad.append(("a tail waits for arrivals that never come", "", str(len(crews))))
    if grp:
        sizes[len(grp)] += 1
    if ref is not None:
        want = collections.Counter(update_id(l.rstrip("\n").split("\t")[5:], "RW") for l in open(ref)
                                   if "wide_res_write_and_dual_read" in l and l.split("\t")[2] == "1")
        if want != updates:
            bad.append(("residual updates differ from the reference", str(sum((want - updates).values())) + " missing",
                        str(sum((updates - want).values())) + " extra"))
    if verbose:
        print(path.split("/")[-1], "kernels", n, "barriers", n - elided, "without barrier", elided, "fences", fences, "moved", moved,
              "fused updates", tails, "races", len(bad), "group sizes", dict(sorted(sizes.items())))
    return bad


if __name__ == "__main__":
    a, ref, b = sys.argv[1:], None, []
    if a and a[0] == "--ref":
        ref, a = a[1], a[2:]
    for p in a:
        b += check(p, ref)
    for x in b[:10]:
        print("  RACE", x)
    sys.exit(1 if b else 0)
