"""Flask web app: upload >= 30 text files, see the similarity heat map, flagged pairs and shared sentences."""
import csv
import glob
import io
import os

from flask import Flask, Response, jsonify, render_template, request

import db
import pipeline
from core.heap_topk import top_pairs
from core.shingling import shared_sentences
from core.trie import Trie

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(BASE_DIR, "sample_data")
DEFAULT_THRESHOLD = 0.30


def create_app(db_path: str = None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024
    app.config["DB_PATH"] = db_path or db.DEFAULT_DB

    def conn():
        return db.connect(app.config["DB_PATH"])

    def error(message, status=400):
        return jsonify({"error": message}), status

    def threshold_arg():
        try:
            return max(0.0, min(1.0, float(request.args.get("threshold", DEFAULT_THRESHOLD))))
        except ValueError:
            return DEFAULT_THRESHOLD

    @app.get("/")
    def index():
        return render_template("index.html", default_threshold=DEFAULT_THRESHOLD,
                               min_docs=pipeline.MIN_DOCUMENTS)

    # ---- create runs -------------------------------------------------------------------
    @app.post("/api/analyze")
    def analyze():
        files = request.files.getlist("files")
        documents = []
        for f in files:
            if not f.filename:
                continue
            if not f.filename.lower().endswith(".txt"):
                return error(f"'{f.filename}' is not a .txt file.")
            documents.append((os.path.basename(f.filename), f.read().decode("utf-8", errors="replace")))
        try:
            c = conn()
            run_id = pipeline.analyze(c, documents)
        except pipeline.AnalysisError as exc:
            return error(str(exc))
        return jsonify({"run_id": run_id})

    @app.post("/api/sample")
    def sample():
        paths = sorted(glob.glob(os.path.join(SAMPLE_DIR, "*.txt")))
        if not paths:
            return error("sample_data/ is empty. Run: python tools/generate_sample_data.py", 404)
        documents = []
        for p in paths:
            with open(p, encoding="utf-8") as fh:
                documents.append((os.path.basename(p), fh.read()))
        run_id = pipeline.analyze(conn(), documents)
        return jsonify({"run_id": run_id})

    # ---- read runs ---------------------------------------------------------------------
    @app.get("/api/runs")
    def runs():
        return jsonify(db.list_runs(conn()))

    @app.delete("/api/runs/<int:run_id>")
    def delete_run(run_id):
        db.delete_run(conn(), run_id)
        return jsonify({"deleted": run_id})

    @app.get("/api/runs/<int:run_id>")
    def run_detail(run_id):
        c = conn()
        run = db.get_run(c, run_id)
        if not run:
            return error("Run not found.", 404)
        docs, S = db.get_matrix(c, run_id)
        return jsonify({"run": run, "documents": docs,
                        "matrix": [[round(x, 4) for x in row] for row in S]})

    @app.get("/api/runs/<int:run_id>/pairs")
    def pairs(run_id):
        c = conn()
        if not db.get_run(c, run_id):
            return error("Run not found.", 404)
        docs, S = db.get_matrix(c, run_id)
        angle = {(a, b): ang for a, b, _, _, ang in db.get_pair_scores(c, run_id)}
        top, total = top_pairs(S, threshold_arg(), k=200)
        return jsonify({
            "threshold": threshold_arg(), "flagged": total, "total_pairs": len(docs) * (len(docs) - 1) // 2,
            "pairs": [{"rank": r + 1, "a": i, "b": j, "name_a": docs[i]["name"], "name_b": docs[j]["name"],
                       "cosine": round(s, 4), "angle_deg": round(angle[(i, j)], 2)}
                      for r, (i, j, s) in enumerate(top)],
        })

    @app.get("/api/runs/<int:run_id>/shared")
    def shared(run_id):
        c = conn()
        try:
            a, b = int(request.args["a"]), int(request.args["b"])
        except (KeyError, ValueError):
            return error("Query parameters a and b (document positions) are required.")
        da, dbb = db.get_document_text(c, run_id, a), db.get_document_text(c, run_id, b)
        if not da or not dbb:
            return error("Document not found.", 404)
        result = shared_sentences(da["text"], dbb["text"])
        result.update({"name_a": da["name"], "name_b": dbb["name"]})
        return jsonify(result)

    @app.get("/api/runs/<int:run_id>/orthogonality")
    def orthogonality(run_id):
        c = conn()
        if not db.get_run(c, run_id):
            return error("Run not found.", 404)
        try:
            eps = max(0.001, min(1.0, float(request.args.get("eps", 0.1))))
        except ValueError:
            eps = 0.1
        return jsonify(pipeline.orthogonality_report(c, run_id, eps))

    @app.get("/api/runs/<int:run_id>/vocab")
    def vocab(run_id):
        """Prefix search over the stored vocabulary (rebuilt into a trie)."""
        c = conn()
        rows = c.execute("SELECT term, idx, total_tf FROM terms WHERE run_id = ? ORDER BY idx", (run_id,)).fetchall()
        trie = Trie()
        for r in rows:
            for _ in range(r["total_tf"]):
                trie.insert(r["term"])
        prefix = request.args.get("prefix", "").lower()
        hits = trie.with_prefix(prefix, 25)
        return jsonify({"prefix": prefix, "size": len(trie),
                        "terms": [{"term": t, "index": i, "count": n} for t, i, n in hits]})

    # ---- exports -----------------------------------------------------------------------
    @app.get("/api/runs/<int:run_id>/matrix.csv")
    def matrix_csv(run_id):
        docs, S = db.get_matrix(conn(), run_id)
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow([""] + [d["name"] for d in docs])
        for d, row in zip(docs, S):
            w.writerow([d["name"]] + [f"{x:.4f}" for x in row])
        return Response(out.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": f"attachment; filename=similarity_matrix_run{run_id}.csv"})

    @app.get("/api/runs/<int:run_id>/report.csv")
    def report_csv(run_id):
        c = conn()
        docs, S = db.get_matrix(c, run_id)
        angle = {(a, b): ang for a, b, _, _, ang in db.get_pair_scores(c, run_id)}
        th = threshold_arg()
        top, _ = top_pairs(S, th, k=10_000)
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(["rank", "document_a", "document_b", "cosine_similarity", "angle_degrees", "threshold"])
        for r, (i, j, s) in enumerate(top, 1):
            w.writerow([r, docs[i]["name"], docs[j]["name"], f"{s:.4f}", f"{angle[(i, j)]:.2f}", th])
        return Response(out.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": f"attachment; filename=flag_report_run{run_id}.csv"})

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
