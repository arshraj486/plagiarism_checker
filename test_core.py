import io
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import db
import pipeline
from app import create_app
from core.heap_topk import TopK, top_pairs
from core.matrix import similarity_matrix, similarity_matrix_pure, term_document_matrix
from core.shingling import hash_word, shared_sentences, shingle_hashes
from core.textproc import clean_tokens, split_sentences, stem
from core.trie import Trie
from core.vectors import (angle_degrees, cosine_similarity, dot, is_orthogonal, norm,
                          nearly_orthogonal, term_frequency)


class VectorTests(unittest.TestCase):
    def test_dot_and_norm(self):
        u, v = {0: 1, 1: 2, 2: 3}, {1: 4, 2: 5, 3: 6}
        self.assertEqual(dot(u, v), 2 * 4 + 3 * 5)
        self.assertAlmostEqual(norm({0: 3, 1: 4}), 5.0)

    def test_cosine_identical_and_scaled(self):
        u = {0: 1, 1: 2}
        self.assertAlmostEqual(cosine_similarity(u, u), 1.0)
        self.assertAlmostEqual(cosine_similarity(u, {0: 10, 1: 20}), 1.0)   # same direction

    def test_orthogonal(self):
        u, v = {0: 3, 1: 1}, {2: 5, 3: 2}
        self.assertTrue(is_orthogonal(u, v))
        self.assertEqual(cosine_similarity(u, v), 0.0)
        self.assertAlmostEqual(angle_degrees(0.0), 90.0)
        self.assertTrue(nearly_orthogonal(u, v))
        self.assertFalse(is_orthogonal(u, {0: 1}))

    def test_zero_vector(self):
        self.assertEqual(cosine_similarity({}, {0: 1}), 0.0)

    def test_angle_known_value(self):
        self.assertAlmostEqual(angle_degrees(cosine_similarity({0: 1}, {0: 1, 1: 1})), 45.0)


class TextTests(unittest.TestCase):
    def test_clean_removes_stopwords_and_stems(self):
        self.assertEqual(clean_tokens("The planets are orbiting THE Sun!"), ["planet", "orbit", "sun"])

    def test_stem_keeps_short_and_ss(self):
        self.assertEqual(stem("class"), "class")
        self.assertEqual(stem("stars"), "star")
        self.assertEqual(stem("studies"), "study")

    def test_sentences(self):
        text = "One two three four five. Short one. This is a second sentence here!"
        self.assertEqual(len(split_sentences(text)), 2)


class TrieTests(unittest.TestCase):
    def test_insert_get_prefix(self):
        t = Trie()
        a, b = t.insert("star"), t.insert("start")
        self.assertEqual(t.insert("star"), a)
        self.assertEqual((t.get("star"), t.get("start"), t.get("sta")), (a, b, None))
        self.assertEqual({x[0] for x in t.with_prefix("sta")}, {"star", "start"})
        self.assertEqual(len(t), 2)
        self.assertEqual(dict((x[0], x[2]) for x in t.items())["star"], 2)


class HeapTests(unittest.TestCase):
    def test_topk(self):
        h = TopK(3)
        for s in [0.1, 0.9, 0.5, 0.7, 0.2, 0.8]:
            h.push(s, s)
        self.assertEqual([s for s, _ in h.sorted_desc()], [0.9, 0.8, 0.7])

    def test_top_pairs_threshold(self):
        S = [[1, .9, .1], [.9, 1, .5], [.1, .5, 1]]
        pairs, total = top_pairs(S, 0.5)
        self.assertEqual(total, 2)
        self.assertEqual([(i, j) for i, j, _ in pairs], [(0, 1), (1, 2)])


class ShingleTests(unittest.TestCase):
    def test_rolling_hash_matches_direct(self):
        toks = "a b c d e".split()
        self.assertEqual(len(shingle_hashes(toks, 3)), 3)
        direct = 0
        for w in toks[1:4]:
            direct = (direct * 1_000_003 + hash_word(w)) & ((1 << 64) - 1)
        self.assertIn(direct, shingle_hashes(toks, 3))

    def test_shared_sentences(self):
        a = "The quick brown fox jumps over the lazy dog today. Completely unrelated words appear in this line."
        b = "Intro sentence about nothing in particular here. The quick brown fox jumps over the lazy dog today."
        r = shared_sentences(a, b)
        self.assertEqual(len(r["matches"]), 1)
        self.assertEqual(r["matches"][0]["kind"], "exact")


class MatrixTests(unittest.TestCase):
    def test_gram_matrix_equals_pairwise(self):
        vocab = Trie()
        docs = ["star planet galaxy star", "planet orbit sun", "cake flour butter", "star star star galaxy"]
        tf = []
        for d in docs:
            toks = d.split()
            for t in toks:
                vocab.insert(t)
            tf.append(term_frequency(toks, vocab))
        S = similarity_matrix(term_document_matrix(tf, len(vocab)))
        P = similarity_matrix_pure(tf)
        self.assertLess(np.abs(S - np.array(P)).max(), 1e-12)
        self.assertTrue(np.allclose(S, S.T))
        self.assertAlmostEqual(S[0, 2], 0.0)


class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.app = create_app(os.path.join(self.dir, "t.db"))
        self.client = self.app.test_client()

    def _files(self, n):
        topics = ["star planet galaxy orbit telescope", "flour butter sugar oven bake", "goal match referee pitch striker"]
        return [(io.BytesIO((f"{topics[i % 3]} " * 6).encode()), f"d{i:02d}.txt") for i in range(n)]

    def test_rejects_fewer_than_30(self):
        r = self.client.post("/api/analyze", data={"files": self._files(29)})
        self.assertEqual(r.status_code, 400)
        self.assertIn("30", r.get_json()["error"])

    def test_30_files_stored_and_queryable(self):
        r = self.client.post("/api/analyze", data={"files": self._files(30)})
        self.assertEqual(r.status_code, 200)
        rid = r.get_json()["run_id"]
        conn = db.connect(os.path.join(self.dir, "t.db"))
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM similarity_scores").fetchone()[0], 30 * 29 // 2)
        self.assertGreater(conn.execute("SELECT COUNT(*) FROM terms").fetchone()[0], 0)
        self.assertGreater(conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0], 0)
        d = self.client.get(f"/api/runs/{rid}").get_json()
        self.assertEqual(len(d["matrix"]), 30)
        p = self.client.get(f"/api/runs/{rid}/pairs?threshold=0.9").get_json()
        self.assertTrue(all(x["cosine"] >= 0.9 for x in p["pairs"]))
        low = self.client.get(f"/api/runs/{rid}/pairs?threshold=0").get_json()
        self.assertGreaterEqual(low["flagged"], p["flagged"])
        o = self.client.get(f"/api/runs/{rid}/orthogonality").get_json()
        self.assertGreater(o["pairs_exactly_orthogonal"], 0)
        self.assertLess(d["run"]["matrix_error"], 1e-9)

    def test_rejects_non_txt(self):
        files = self._files(30)
        files[0] = (io.BytesIO(b"x"), "bad.pdf")
        self.assertEqual(self.client.post("/api/analyze", data={"files": files}).status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
