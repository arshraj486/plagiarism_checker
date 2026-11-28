"""Trie used as the vocabulary: maps a term to a stable dimension index."""


class _Node:
    __slots__ = ("children", "index", "count")

    def __init__(self):
        self.children = {}
        self.index = -1      # dimension number if a term ends here
        self.count = 0       # how many times the term was inserted (corpus frequency)


class Trie:
    def __init__(self):
        self.root = _Node()
        self.size = 0

    def insert(self, term: str) -> int:
        """Insert `term` (or bump its count) and return its dimension index. O(len(term))."""
        node = self.root
        for ch in term:
            nxt = node.children.get(ch)
            if nxt is None:
                nxt = node.children[ch] = _Node()
            node = nxt
        if node.index < 0:
            node.index = self.size
            self.size += 1
        node.count += 1
        return node.index

    def get(self, term: str):
        """Return the index of `term`, or None if it is not in the vocabulary."""
        node = self._walk(term)
        return node.index if node is not None and node.index >= 0 else None

    def _walk(self, prefix: str):
        node = self.root
        for ch in prefix:
            node = node.children.get(ch)
            if node is None:
                return None
        return node

    def with_prefix(self, prefix: str, limit: int = 20):
        """Return up to `limit` (term, index, count) triples that start with `prefix`."""
        start = self._walk(prefix)
        results = []
        stack = [(start, prefix)] if start is not None else []
        while stack and len(results) < limit:
            node, text = stack.pop()
            if node.index >= 0:
                results.append((text, node.index, node.count))
            for ch in sorted(node.children, reverse=True):
                stack.append((node.children[ch], text + ch))
        return results

    def items(self):
        """All (term, index, count) triples ordered by index."""
        triples = []
        stack = [(self.root, "")]
        while stack:
            node, text = stack.pop()
            if node.index >= 0:
                triples.append((text, node.index, node.count))
            for ch, child in node.children.items():
                stack.append((child, text + ch))
        triples.sort(key=lambda p: p[1])
        return triples

    def __len__(self):
        return self.size
