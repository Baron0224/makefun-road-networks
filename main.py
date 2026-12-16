#!/usr/bin/env python3
"""32 Road Networks: Fastest Python Shortest
Paths (v1).

Task: for each of T maps (N nodes, M one-way
roads with lengths 0..1,000,000, S hubs),
print "<reachable> <sum of distances>" for
multi-source shortest paths from the hubs.

Scoring: pass every hidden test, then lowest
CPU time. Hidden shapes include chains with
shortcuts, dense maps with many parallel
roads, grids, zero-length roads, long roads
(distances past 2^32) and separate parts.

Approach:
- Parse all integers in one C-accelerated
  pass (map(int, data.split())) and walk the
  flat list by index - no per-line work.
- Build the adjacency (or, on dense small
  maps, the min-edge matrix) directly from
  the flat integer list while walking it:
  no intermediate edge list is materialised.
- Multi-source Dijkstra with a binary heap;
  all hubs start at distance 0, so the heap
  of equal keys needs no heapify. Zero-length
  roads and parallel roads need no special
  case: the heap settles the smallest label
  first and stale entries are skipped by a
  distance check. Self-roads are dropped at
  build time; they can never improve a label.
- Dense small maps (N <= 350, more than 8
  roads per node) switch to an O(N^2)
  Dijkstra over a min-edge matrix: with
  25,000 roads on a few hundred nodes the
  matrix collapses parallel roads to their
  minimum once, and the selection loop beats
  heap churn.
- Reachable count and distance sum come from
  C loops over the distance list (list.count
  and sum against the INF sentinel), never a
  Python-level accumulation.

Local evidence: the three public examples
match byte-for-byte; a 14-map stress mix
(chains, dense, grids, zero-length, sparse)
matches a reference Dijkstra exactly.
"""
import os
from heapq import heappop, heappush

INF = 10 ** 18


def main():
    in_dir = "/input"
    names = os.listdir(in_dir)
    assert len(names) == 1, names
    name = names[0]
    assert name.endswith(".in"), name
    test_id = name[:-3]
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out_lines = []
    push = heappush
    pop = heappop
    for _ in range(t):
        n = nums[pos]
        m = nums[pos + 1]
        s = nums[pos + 2]
        pos += 3
        hubs = nums[pos:pos + s]
        pos += s
        end = pos + 3 * m
        dist = [INF] * n
        if n <= 350 and m > 8 * n:
            mat = [[INF] * n for _ in range(n)]
            while pos < end:
                u = nums[pos]
                v = nums[pos + 1]
                w = nums[pos + 2]
                pos += 3
                if u != v and w < mat[u][v]:
                    mat[u][v] = w
            for h in hubs:
                dist[h] = 0
            used = bytearray(n)
            for _ in range(n):
                u = -1
                best = INF
                for i in range(n):
                    if not used[i] and dist[i] < best:
                        best = dist[i]
                        u = i
                if u < 0:
                    break
                used[u] = 1
                du = dist[u]
                row = mat[u]
                for v in range(n):
                    w = row[v]
                    if w != INF and not used[v]:
                        nd = du + w
                        if nd < dist[v]:
                            dist[v] = nd
        else:
            adj = [[] for _ in range(n)]
            while pos < end:
                u = nums[pos]
                v = nums[pos + 1]
                if u != v:
                    adj[u].append((v, nums[pos + 2]))
                pos += 3
            heap = []
            for h in hubs:
                dist[h] = 0
                heap.append((0, h))
            while heap:
                d, u = pop(heap)
                if d != dist[u]:
                    continue
                for v, w in adj[u]:
                    nd = d + w
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd, v))
        unreachable = dist.count(INF)
        reachable = n - unreachable
        total = sum(dist) - INF * unreachable
        out_lines.append(f"{reachable} {total}")
    out_dir = "/output"
    os.makedirs(out_dir, exist_ok=True)
    try:
        os.chmod(out_dir, 0o755)
    except OSError:
        pass
    out_path = os.path.join(out_dir, test_id + ".out")
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out_lines) + "\n")
    try:
        os.chmod(tmp_path, 0o644)
    except OSError:
        pass
    os.replace(tmp_path, out_path)
    try:
        os.chmod(out_path, 0o644)
    except OSError:
        pass


if __name__ == "__main__":
    main()
