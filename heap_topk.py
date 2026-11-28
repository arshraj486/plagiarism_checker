"""Bounded min-heap that keeps the K most similar pairs without sorting all pairs."""
import heapq
import itertools


class TopK:
    """Keep the k largest items seen so far. push() is O(log k)."""

    def __init__(self, k: int):
        self.k = k
        self._heap = []                      # min-heap: smallest kept score at the root
        self._tie = itertools.count()        # tie-breaker so payloads are never compared

    def push(self, score: float, payload):
        entry = (score, next(self._tie), payload)
        if len(self._heap) < self.k:
            heapq.heappush(self._heap, entry)
        elif score > self._heap[0][0]:
            heapq.heapreplace(self._heap, entry)

    def sorted_desc(self):
        return [(s, p) for s, _, p in sorted(self._heap, key=lambda e: (-e[0], e[1]))]


def top_pairs(S, threshold: float, k: int = 200):
    """Upper-triangle pairs (i, j, score) with score >= threshold, best first (at most k).

    Returns (pairs, total_flagged) where total_flagged counts every pair above the threshold.
    """
    n = len(S)
    heap = TopK(k)
    flagged = 0
    for i in range(n):
        row = S[i]
        for j in range(i + 1, n):
            s = float(row[j])
            if s >= threshold:
                flagged += 1
                heap.push(s, (i, j))
    return [(i, j, s) for s, (i, j) in heap.sorted_desc()], flagged
