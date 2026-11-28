# Plagiarism and Similarity Checker

Upload at least 30 plain-text submissions. The app cleans the text, builds a vocabulary, turns every
document into a term-frequency vector, and computes the cosine similarity of **every pair** with one
matrix product. It shows a heat map, a ranked list of the most similar pairs, the shared sentences for
any pair, and a threshold slider that decides which pairs are flagged. Every score is stored in SQLite.

## Run it

```bash
pip install -r requirements.txt
python app.py                      # open http://127.0.0.1:5000
```

Click **Use the 32 sample essays** to try it immediately, or choose your own `.txt` files (minimum 30).

Without the browser, generate the written outputs:

```bash
python demo_report.py                       # uses sample_data/, writes outputs/ and data/plagiarism.db
python demo_report.py my_folder --threshold 0.4
python -m unittest discover -s tests        # 17 tests
```

## Required outputs (already generated in `outputs/`)

| Requirement | File / screen |
|---|---|
| Similarity matrix for at least 30 documents | `outputs/similarity_matrix.csv`, `outputs/similarity_heatmap.png`, "Similarity matrix" panel (32 docs) |
| Threshold-based flagging report | `outputs/flagged_pairs_report.txt` (threshold 0.30), slider + "Most similar pairs" panel, CSV export |
| Unrelated documents are nearly orthogonal | `outputs/orthogonality_demo.txt`, "Are unrelated documents orthogonal?" panel |

Results on the sample set (32 documents, 496 pairs, 1,018 dimensions):

* 88.5% of pairs have cosine < 0.1; 141 pairs have a dot product of exactly 0 (no shared word, exactly 90 degrees).
  Median cosine is 0.018.
* A threshold of 0.30 flags exactly the 8 pairs that come from the 7 planted copies (see `sample_data/GROUND_TRUTH.md`);
  the highest unplanted pair scores 0.26.
* Exact copy and reordered copy score 1.000 (0 degrees), a 60% copy 0.667, a patchwork 0.55, a synonym-swapped paraphrase 0.33 to 0.50.

## Linear algebra in the code

| Concept | Where |
|---|---|
| Vector space, one dimension per word | `core/vectors.py: term_frequency` (sparse vector `{dimension: count}`), `core/trie.py` assigns dimensions |
| Inner product and norm (from scratch) | `core/vectors.py: dot`, `norm` |
| Cosine similarity and angle | `cosine_similarity` = `<u,v> / (‖u‖‖v‖)`, `angle_degrees` |
| Orthogonality test | `is_orthogonal` (dot product exactly 0), `nearly_orthogonal` (cosine below a tolerance) |
| Matrix product `AᵀA` | `core/matrix.py`: build `A` (words x documents), normalise columns, `S = Â.T @ Â` |
| Self-check | `similarity_matrix_pure` recomputes every pair with the from-scratch functions; the maximum difference (about 1e-15) is stored in `runs.matrix_error` and shown in the UI |

## Data structures

| Structure | Use | File |
|---|---|---|
| Trie | Vocabulary: term to dimension index, corpus counts, prefix search (`/api/runs/<id>/vocab?prefix=`) | `core/trie.py` |
| Hashing | 64-bit FNV-1a word hashes and a rolling polynomial hash of 3-word shingles; sentences compared as hash sets (Jaccard) through an inverted index | `core/shingling.py` |
| Heap | Bounded min-heap keeps the top-K flagged pairs in O(P log K) without sorting all pairs | `core/heap_topk.py` |

## Database (`data/plagiarism.db`)

* `runs(id, created_at, n_documents, vocab_size, matrix_error)`
* `documents(id, run_id, position, name, text, n_words, norm)`
* `terms(id, run_id, idx, term, doc_freq, total_tf)`
* `vectors(run_id, doc_id, term_idx, tf)` sparse TF vectors
* `similarity_scores(run_id, doc_a, doc_b, dot, cosine, angle_deg)` one row per pair

Each upload creates a new run, so earlier results stay available under **Saved runs** for later review.

## How it works

1. **Clean**: lower-case, strip accents, keep words, drop stop words, light suffix stemming (`planets` and `planet` share a dimension).
2. **Vocabulary**: every distinct cleaned word is inserted into a trie and gets a dimension number.
3. **Vectors**: `tf[doc][dimension] = count`.
4. **Similarity**: `A` is words x documents; normalise columns; `S = ÂᵀÂ`; `S[i][j] = cos θ`.
5. **Flagging**: pairs with `S[i][j] >= threshold`, ranked with the heap.
6. **Evidence**: for a chosen pair, sentences are matched as *exact* or *near* copies (shingle hashes, Jaccard >= 0.5)
   or as *paraphrases* (sentence-level cosine >= 0.4).

## Project layout

```
app.py              Flask routes (upload, runs, pairs, shared sentences, orthogonality, CSV export)
pipeline.py         clean -> trie -> TF vectors -> AᵀA -> database; orthogonality report
db.py               SQLite schema and queries
core/               textproc, trie, vectors, matrix, heap_topk, shingling
templates/, static/ single-page UI (canvas heat map, no external libraries or CDNs)
demo_report.py      command-line generation of the required outputs
tools/generate_sample_data.py   rebuilds sample_data/ (32 essays, 7 planted copies)
tests/test_core.py  unit and end-to-end tests
```

## Limits worth knowing

* Cosine on word counts ignores word order and meaning. A copy with heavy synonym replacement scores low
  (the paraphrase in the sample scores 0.33), so choose the threshold with that in mind and always read
  the shared sentences before accusing anyone.
* Documents about the same topic share vocabulary and score 0.1 to 0.3 without any copying. Raw term
  frequency is used as specified; weighting by inverse document frequency would lower those scores.
* Only `.txt` files are accepted.
