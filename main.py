import os
import sys
from glob import glob
from itertools import repeat
from operator import and_

bc = int.bit_count


def solve_one(U, masks):
    full = (1 << U) - 1
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    base = 0
    masks = sorted(set(masks) - {0}, key=bc, reverse=True)
    # Root reductions: essential sets, redundant elements, dominated sets.
    while True:
        if not full:
            return base
        if masks and masks[0] & full == full:
            return base + 1
        cov = [0] * U
        freq = [0] * U
        for i, m in enumerate(masks):
            x = m & full
            while x:
                b = x & -x
                e = b.bit_length() - 1
                cov[e] |= 1 << i
                freq[e] += 1
                x ^= b
        ess = None
        x = full
        while x:
            b = x & -x
            e = b.bit_length() - 1
            if freq[e] == 1:
                ess = (cov[e] & -cov[e]).bit_length() - 1
                break
            x ^= b
        if ess is not None:
            base += 1
            full &= ~masks[ess]
            masks = sorted(set(m & full for m in masks) - {0},
                           key=bc, reverse=True)
            continue
        elems = [e for e in range(U) if full >> e & 1]
        red = 0
        se = sorted(elems, key=lambda e: bc(cov[e]))
        for e in elems:
            ce = cov[e]
            for f in se:
                if f == e:
                    continue
                if bc(cov[f]) > bc(ce):
                    break
                if cov[f] | ce == ce and (cov[f] != ce or f < e):
                    red |= 1 << e
                    break
        if red:
            full &= ~red
            masks = sorted(set(m & full for m in masks) - {0},
                           key=bc, reverse=True)
            continue
        cover = [[] for _ in range(U)]
        for i, m in enumerate(masks):
            x = m
            while x:
                b = x & -x
                cover[b.bit_length() - 1].append(i)
                x ^= b
        keep = []
        for i, m in enumerate(masks):
            x = m
            be = 0
            bf = 999
            while x:
                b = x & -x
                ee = b.bit_length() - 1
                if freq[ee] < bf:
                    bf = freq[ee]
                    be = ee
                x ^= b
            dom = False
            for j in cover[be]:
                if j != i and bc(masks[j]) >= bc(m) and m & masks[j] == m:
                    if masks[j] != m or j < i:
                        dom = True
                        break
            if not dom:
                keep.append(m)
        masks = tuple(keep)
        break
    # Per element, rarest first: (bit, conflict mask, covering-set bitmask).
    cov = [0] * U
    conflict = [0] * U
    for i, m in enumerate(masks):
        x = m
        while x:
            b = x & -x
            e = b.bit_length() - 1
            cov[e] |= 1 << i
            conflict[e] |= m
            x ^= b
    elems = [e for e in range(U) if full >> e & 1]
    data = tuple(sorted(((1 << e, conflict[e], cov[e]) for e in elems),
                        key=lambda t: bc(t[2])))
    maxsz = bc(masks[0])
    # Greedy upper bound.
    unc = full
    ub = 0
    while unc:
        gains = list(map(bc, map(and_, masks, repeat(unc))))
        unc &= ~masks[gains.index(max(gains))]
        ub += 1
    # Packing lower bound.
    cnt = 0
    t = full
    for bit, conf, _ in data:
        if t & bit:
            cnt += 1
            t &= ~conf
    lb = max(cnt, -(-bc(full) // maxsz))
    if lb >= ub:
        return base + ub
    failed = {}
    sys.setrecursionlimit(10000)

    def dfs(unc, k, banned):
        if not unc:
            return True
        key = (unc, banned)
        if failed.get(key, -1) >= k:
            return False
        # One scan: packing bound + rarest available branch element.
        cnt = 0
        t = unc
        best_cov = 0
        best_av = 999
        nb = ~banned
        for bit, conf, covm in data:
            if unc & bit:
                av = bc(covm & nb)
                if av < best_av:
                    best_av = av
                    best_cov = covm
                    if av <= 1:
                        break
            if t & bit:
                cnt += 1
                if cnt > k:
                    failed[key] = k
                    return False
                t &= ~conf
        if best_av == 0:
            failed[key] = k
            return False
        need = bc(unc)
        # Gain bound: k largest set gains must reach the uncovered count.
        gains = list(map(bc, map(and_, masks, repeat(unc))))
        gains.sort(reverse=True)
        if sum(gains[:k]) < need:
            failed[key] = k
            return False
        if k == 1:
            if gains[0] >= need:
                return True
            failed[key] = k
            return False
        cand_bits = best_cov & nb
        cands = []
        while cand_bits:
            b = cand_bits & -cand_bits
            i = b.bit_length() - 1
            cands.append((bc(masks[i] & unc), i))
            cand_bits ^= b
        cands.sort(reverse=True)
        ban = banned
        seen = []
        for _, i in cands:
            nu = unc & ~masks[i]
            if nu not in seen:
                seen.append(nu)
                if dfs(nu, k - 1, ban):
                    return True
            ban |= 1 << i
        if k > failed.get(key, -1):
            failed[key] = k
        return False

    ans = ub
    for k in range(lb, ub):
        if dfs(full, k, 0):
            ans = k
            break
    return base + ans


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    files = glob(os.path.join(in_dir, "*.in"))
    if files:
        path = files[0]
        with open(path, "rb") as fh:
            data = fh.read()
    else:
        path = None
        data = sys.stdin.buffer.read()
    it = iter(map(int, data.split()))
    try:
        T = next(it)
    except StopIteration:
        return
    out = []
    for _ in range(T):
        U = next(it)
        M = next(it)
        masks = []
        for _ in range(M):
            k = next(it)
            m = 0
            for _ in range(k):
                m |= 1 << next(it)
            masks.append(m)
        out.append(str(solve_one(U, masks)))
    text = "\n".join(out) + "\n"
    if path is not None:
        name = os.path.basename(path)[:-3] + ".out"
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, name), "w") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
