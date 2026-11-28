"""Produce the three required outputs without the web UI.

    python demo_report.py [folder_with_txt_files] [--threshold 0.30]

Writes to outputs/:
  similarity_matrix.csv        full N x N cosine matrix
  similarity_heatmap.png       heat map (needs matplotlib)
  flagged_pairs_report.txt     threshold-based flagging report with shared sentences
  orthogonality_demo.txt       evidence that unrelated documents are nearly orthogonal
Scores are also stored in data/plagiarism.db (tables: documents, terms, vectors, similarity_scores).
"""
import argparse
import csv
import glob
import os

import db
import pipeline
from core.heap_topk import top_pairs
from core.shingling import shared_sentences

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")


def grouped_order(S):
    n = len(S)
    totals = [sum(r) for r in S]
    cur = totals.index(max(totals))
    seen, order = {cur}, [cur]
    while len(order) < n:
        nxt = max((j for j in range(n) if j not in seen), key=lambda j: S[cur][j])
        seen.add(nxt); order.append(nxt); cur = nxt
    return order


def save_heatmap(docs, S, threshold, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not installed - skipping PNG heat map")
        return
    order = grouped_order(S)
    M = np.array([[S[i][j] for j in order] for i in order])
    names = [docs[i]["name"].replace(".txt", "") for i in order]
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    for r in range(len(order)):
        for c in range(len(order)):
            if r != c and M[r, c] >= threshold:
                ax.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, fill=False, ec="#e0482b", lw=1.6))
    ax.set_title(f"Cosine similarity of {len(order)} documents (red outline = at or above {threshold:.2f})")
    fig.colorbar(im, ax=ax, fraction=0.035, label="cosine similarity")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default=os.path.join(BASE, "sample_data"))
    ap.add_argument("--threshold", type=float, default=0.30)
    ap.add_argument("--eps", type=float, default=0.10)
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.folder, "*.txt")))
    documents = [(os.path.basename(p), open(p, encoding="utf-8", errors="replace").read()) for p in paths]
    os.makedirs(OUT, exist_ok=True)
    conn = db.connect()
    run_id = pipeline.analyze(conn, documents)
    docs, S = db.get_matrix(conn, run_id)
    run = db.get_run(conn, run_id)
    n = len(docs)
    print(f"Run {run_id}: {n} documents, {run['vocab_size']} dimensions, matrix self-check error {run['matrix_error']:.1e}")

    with open(os.path.join(OUT, "similarity_matrix.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([""] + [d["name"] for d in docs])
        for d, row in zip(docs, S):
            w.writerow([d["name"]] + [f"{x:.4f}" for x in row])
    save_heatmap(docs, S, args.threshold, os.path.join(OUT, "similarity_heatmap.png"))

    pairs, total = top_pairs(S, args.threshold, k=1000)
    angle = {(a, b): ang for a, b, _, _, ang in db.get_pair_scores(conn, run_id)}
    lines = [f"FLAGGING REPORT  (run {run_id}, {n} documents, threshold {args.threshold:.2f})",
             f"{total} of {n * (n - 1) // 2} pairs are at or above the threshold.", ""]
    for rank, (i, j, s) in enumerate(pairs, 1):
        lines.append(f"#{rank}  {docs[i]['name']}  <->  {docs[j]['name']}   cosine {s:.3f}   angle {angle[(i, j)]:.1f} deg")
        ta, tb = db.get_document_text(conn, run_id, i), db.get_document_text(conn, run_id, j)
        sh = shared_sentences(ta["text"], tb["text"])
        lines.append(f"     shared sentences: {len(sh['matches'])}  "
                     f"({sh['coverage_a']:.0%} of {ta['name']}, {sh['coverage_b']:.0%} of {tb['name']})")
        for m in sh["matches"]:
            lines.append(f"       [{m['kind']} {m['similarity']:.2f}] A: {m['a']}")
            if m["kind"] != "exact":
                lines.append(f"                    B: {m['b']}")
        lines.append("")
    with open(os.path.join(OUT, "flagged_pairs_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    o = pipeline.orthogonality_report(conn, run_id, args.eps)
    ex = o["example"]
    ol = [f"ORTHOGONALITY DEMONSTRATION  (run {run_id}, {o['pairs_total']} document pairs)", "",
          f"Pairs with cosine < {args.eps}:        {o['pairs_nearly_orthogonal']}  ({o['share_nearly_orthogonal']:.1%})",
          f"Pairs with dot product exactly 0: {o['pairs_exactly_orthogonal']}  (no shared vocabulary -> exactly 90 degrees)",
          f"Smallest / median / mean cosine:  {o['min_cosine']:.3f} / {o['median_cosine']:.3f} / {o['mean_cosine']:.3f}", "",
          "Angle histogram (degrees -> number of pairs):"]
    for k, c in enumerate(o["angle_histogram"]):
        ol.append(f"  {k * 10:2d}-{(k + 1) * 10:2d}  {c:4d}  {'#' * round(60 * c / max(o['angle_histogram']))}")
    ol += ["", f"Worked example: {ex['a']} and {ex['b']}",
           f"  non-zero entries: {ex['terms_a']} and {ex['terms_b']}; shared words: {ex['shared_terms'] or 'none'}",
           f"  <u,v> = {ex['dot']:.0f}   cos(theta) = {ex['cosine']:.3f}   theta = {ex['angle_deg']:.1f} degrees", "",
           "Ten most orthogonal pairs:"]
    ol += [f"  {m['a']:<20} {m['b']:<20} dot={m['dot']:.0f}  cos={m['cosine']:.3f}  angle={m['angle_deg']:.1f}" for m in o["most_orthogonal"]]
    with open(os.path.join(OUT, "orthogonality_demo.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(ol) + "\n")
    print("\n".join(ol[:6]))
    print(f"Wrote reports to {OUT}")


if __name__ == "__main__":
    main()
