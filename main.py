#!/usr/bin/env python3
"""Exact 0/1 knapsack solver.

Input:  T, then per case: N W, then N lines "weight value".
Output: maximum total value per case, one per line.

Strategy is chosen per case by size:
  - DP over capacity when N*W is small,
  - DP over value when N*total_value is small,
  - meet-in-the-middle for N <= 42 with large capacity,
  - Pareto-frontier (sparse) DP otherwise, with a branch-and-bound
    fallback if the frontier grows too large.
"""
import sys
from bisect import bisect_right

sys.setrecursionlimit(1000000)


def dp_capacity(items, cap):
    dp = [0] * (cap + 1)
    for w, v in items:
        # dp[x] = max(dp[x], dp[x-w] + v) for x >= w, using previous row
        prev = dp
        dp = prev[:w] + [a if a >= b + v else b + v
                          for a, b in zip(prev[w:], prev)]
    return dp[cap]


def dp_value(items, cap, total_v):
    inf = cap + 1
    dp = [inf] * (total_v + 1)
    dp[0] = 0
    cur_max = 0
    for w, v in items:
        prev = dp
        hi = cur_max + v
        seg = [a if a <= b + w else b + w
               for a, b in zip(prev[v:hi + 1], prev)]
        dp = prev[:v] + seg + prev[hi + 1:]
        cur_max = hi
    ans = 0
    for val in range(total_v, -1, -1):
        if dp[val] <= cap:
            ans = val
            break
    return ans


def meet_in_middle(items, cap):
    n = len(items)
    half = n // 2
    left, right = items[:half], items[half:]

    def subsets(part):
        states = [(0, 0)]
        for w, v in part:
            states += [(sw + w, sv + v) for sw, sv in states
                       if sw + w <= cap]
        return states

    r_states = subsets(right)
    r_states.sort(key=lambda x: (x[0], -x[1]))
    rw, rv = [], []
    best = -1
    for w, v in r_states:
        if v > best:
            rw.append(w)
            rv.append(v)
            best = v
    ans = 0
    for w, v in subsets(left):
        i = bisect_right(rw, cap - w) - 1
        tot = v + (rv[i] if i >= 0 else 0)
        if tot > ans:
            ans = tot
    return ans


def pareto(items, cap, limit=250000, work_limit=8_000_000):
    """Sparse DP over non-dominated (weight, value) states.

    Returns None if the frontier exceeds `limit` (caller falls back).
    """
    fw = [0]
    fv = [0]
    work = 0
    for w, v in items:
        work += len(fw)
        if work_limit is not None and work > work_limit:
            return None
        # candidate states: frontier shifted by (w, v), weight <= cap
        # merge fw/fv with shifted copy, pruning dominated states
        nw = []
        nv = []
        i = j = 0
        nf = len(fw)
        best_v = -1
        # shifted index j is valid while fw[j] + w <= cap
        jmax = bisect_right(fw, cap - w)
        while i < nf or j < jmax:
            if j >= jmax or (i < nf and fw[i] <= fw[j] + w):
                cw, cv = fw[i], fv[i]
                i += 1
            else:
                cw, cv = fw[j] + w, fv[j] + v
                j += 1
            if cv > best_v:
                if nw and nw[-1] == cw:
                    nv[-1] = cv
                else:
                    nw.append(cw)
                    nv.append(cv)
                best_v = cv
        fw, fv = nw, nv
        if len(fw) > limit:
            return None
    return fv[-1]


def branch_and_bound(items, cap, node_limit=None):
    """DFS by value density with fractional-knapsack upper bound."""
    items = sorted(items, key=lambda x: x[1] / x[0], reverse=True)
    n = len(items)
    ws = [w for w, _ in items]
    vs = [v for _, v in items]
    # prefix sums for bound computation
    pw = [0] * (n + 1)
    pv = [0] * (n + 1)
    for i in range(n):
        pw[i + 1] = pw[i] + ws[i]
        pv[i + 1] = pv[i] + vs[i]

    # greedy lower bound
    best = 0
    room = cap
    for i in range(n):
        if ws[i] <= room:
            room -= ws[i]
            best += vs[i]

    # iterative DFS: (index, weight, value, stage)
    stack = [(0, 0, 0)]
    nodes = 0
    while stack:
        nodes += 1
        if node_limit is not None and nodes > node_limit:
            return None
        i, w, v = stack.pop()
        if v > best:
            best = v
        if i >= n:
            continue
        # fractional bound from i with remaining capacity
        room = cap - w
        # how many whole items from i fit
        j = bisect_right(pw, pw[i] + room, i + 1, n + 1) - 1
        bound = v + (pv[j] - pv[i])
        if j < n:
            rem = room - (pw[j] - pw[i])
            if rem > 0:
                bound += vs[j] * rem / ws[j]
        if bound <= best:
            continue
        # branch: skip item i, take item i (take first via stack order)
        stack.append((i + 1, w, v))
        if w + ws[i] <= cap:
            stack.append((i + 1, w + ws[i], v + vs[i]))
    return best


def solve_case(items, cap):
    base = 0
    usable = []
    for w, v in items:
        if v <= 0:
            continue
        if w <= 0:
            base += v
        elif w <= cap:
            usable.append((w, v))
    if not usable or cap <= 0:
        return base
    n = len(usable)
    total_v = sum(v for _, v in usable)
    total_w = sum(w for w, _ in usable)
    if total_w <= cap:
        return base + total_v
    if n * (cap + 1) <= 300_000:
        return base + dp_capacity(usable, cap)
    if n * (total_v + 1) <= 300_000:
        return base + dp_value(usable, cap, total_v)
    if n <= 42:
        return base + meet_in_middle(usable, cap)
    ans = branch_and_bound(usable, cap, node_limit=150_000)
    if ans is not None:
        return base + ans
    ans = pareto(usable, cap)
    if ans is not None:
        return base + ans
    # exactness over speed: cheapest remaining exact method
    if n * (cap + 1) <= n * (total_v + 1) and cap <= 5_000_000:
        return base + dp_capacity(usable, cap)
    if total_v <= 5_000_000:
        return base + dp_value(usable, cap, total_v)
    ans = pareto(usable, cap, limit=10**9, work_limit=None)
    if ans is None:
        ans = branch_and_bound(usable, cap)
    return base + ans


def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    t = data[0]
    pos = 1
    out = []
    for _ in range(t):
        if pos + 1 >= len(data):
            break
        n, cap = data[pos], data[pos + 1]
        pos += 2
        items = []
        for _ in range(n):
            if pos + 1 >= len(data):
                break
            items.append((data[pos], data[pos + 1]))
            pos += 2
        out.append(str(solve_case(items, cap)))
    sys.stdout.write("\n".join(out) + ("\n" if out else ""))


if __name__ == "__main__":
    main()
