"""Reproduce every number in the README section "What this benchmark does not prove".

The published table in the README is accurate for what it measures; this script
measures what it does *not* measure, using the same corpus and the same
`scratch_search` classes that `eval.run_eval` uses.

    py -m eval.limitations                 # all four checks
    py -m eval.limitations --checks leak,scale

Requires internet on first run (`load_eval_corpus` fetches the Enron / DocLayNet
slices into `.cache/`). It also needs `torch` installed by hand, because
`scratch_search/__init__.py` imports `models_biencoder` at package scope and
`torch` is not declared in `pyproject.toml`.
"""
from __future__ import annotations

import argparse
import random
import re
import statistics
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

from eval.corpus_builder import load_eval_corpus, load_eval_queries
from scratch_search.chunker import (
    ChunkingConfig,
    DocumentChunk,
    SanitizedDocument,
)
from scratch_search.index_sqlite import BM25SIndex, FTS_STOPWORDS, HybridSQLiteIndex
from scratch_search.models_svd import SvdLsaConfig, SvdLsaEmbedder

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = REPO_ROOT / "contracts"
CACHE_DIR = REPO_ROOT / ".cache"
WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-']{2,}")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
REPS = 200


def _configs() -> tuple[ChunkingConfig, SvdLsaConfig]:
    return (
        ChunkingConfig.from_json(CONTRACTS / "rrf_config.json"),
        SvdLsaConfig.from_json(CONTRACTS / "rrf_config.json"),
    )


def _unique_doc_order(doc_ids: list[str], limit: int = 10) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for did in doc_ids:
        if did not in seen:
            seen.add(did)
            out.append(did)
            if len(out) >= limit:
                break
    return out


def _percentile(values: list[float], pct: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(len(s) * pct))]


def _load() -> tuple[list[SanitizedDocument], list[DocumentChunk], list]:
    chunk_cfg, _ = _configs()
    docs, chunks = load_eval_corpus(chunk_cfg)
    queries = load_eval_queries(CONTRACTS / "eval_queries.jsonl")
    return docs, chunks, queries


# --------------------------------------------------------------- leak check
def check_leak(console: Console) -> None:
    """Are the 'vague_semantic' queries actually semantic, or do they quote the answer?"""
    docs, _chunks, queries = _load()
    by_id = {d.doc_id: d for d in docs}

    console.rule("[bold]1. Lexical leak in the published query set")
    for qtype in ("vague_semantic", "hybrid_intent", "exact_lexical"):
        subset = [q for q in queries if q.query_type == qtype]
        overlaps: list[float] = []
        keywords: list[int] = []
        sole_match = 0
        for q in subset:
            toks = {
                w.lower()
                for w in WORD_RE.findall(q.query)
                if w.lower() not in FTS_STOPWORDS
            }
            if not toks:
                continue
            target = " ".join(
                by_id[d].cleaned_text for d in q.relevant_doc_ids
            ).lower()
            overlaps.append(sum(1 for t in toks if t in target) / len(toks))
            keywords.append(len(toks))
            if sum(1 for d in by_id.values() if all(t in d.cleaned_text.lower() for t in toks)) == 1:
                sole_match += 1
        console.print(
            f"  {qtype:<15} verbatim keyword overlap with the answer doc = "
            f"{statistics.mean(overlaps):.0%} (avg {statistics.mean(keywords):.1f} keywords) | "
            f"strict AND-word filter pins exactly 1 doc for {sole_match}/{len(subset)}"
        )
    text_kb = sum(len(d.cleaned_text) for d in docs) / 1024.0
    console.print(
        f"  whole corpus = {text_kb:.0f} KB of text across {len(docs)} documents; "
        f"query set is 20 vague / 20 exact / 20 hybrid_intent, and `run_eval.py:136-137` "
        f"only reports the first two"
    )


# ------------------------------------------------------- recall-at-scale check
def _sentence_pool(base_docs: list[SanitizedDocument]) -> list[str]:
    """Sentences long enough to re-mix into decoy documents."""
    pool: list[str] = []
    for d in base_docs:
        pool.extend(s.strip() for s in SENTENCE_RE.split(d.cleaned_text) if len(s.strip()) > 40)
    return pool


def check_scale(console: Console, scales: tuple[int, ...]) -> None:
    """Same queries, same index, growing haystack."""
    docs, chunks, queries = _load()
    per_doc = max(1, len(chunks) // len(docs))
    pool = _sentence_pool(docs)

    tbl = Table(title="Keyword-only (BM25S) accuracy vs corpus size")
    for col in ("files", "chunks", "R@1", "R@5", "MRR@10", "vague R@5", "exact R@5", "hybrid R@5", "p50 ms"):
        tbl.add_column(col, justify="right")
    console.rule("[bold]2. Recall collapses on the vague queries as the haystack grows")
    for mult in scales:
        ds = list(docs)
        cs = list(chunks)
        rng = random.Random(7)
        for k in range(mult):
            for j in range(len(docs)):
                did = f"dist_{k}_{j}"
                text = " ".join(rng.choices(pool, k=rng.randint(6, 14)))
                ds.append(
                    SanitizedDocument(
                        doc_id=did,
                        source_path=f"dist/{did}.txt",
                        source_type="email",
                        title=f"Scanned memo {k}-{j}",
                        raw_bytes=len(text),
                        clean_bytes=len(text),
                        cleaned_text=text,
                    )
                )
                for ci in range(per_doc):
                    cs.append(
                        DocumentChunk(
                            doc_id=did,
                            chunk_index=ci,
                            title=f"Scanned memo {k}-{j}",
                            heading_path="",
                            text=text,
                            char_count=len(text),
                            token_count=len(text.split()),
                        )
                    )

        bm = BM25SIndex(method="lucene")
        bm.index_chunks(cs)
        r1: list[float] = []
        r5: list[float] = []
        mrr: list[float] = []
        by_type: dict[str, list[float]] = {}
        lat: list[float] = []
        for q in queries:
            t0 = time.perf_counter()
            hits = bm.search(q.query, top_k=30)
            lat.append((time.perf_counter() - t0) * 1000.0)
            order = _unique_doc_order([h.doc_id for h in hits])
            rel = set(q.relevant_doc_ids)
            r1.append(1.0 if order and order[0] in rel else 0.0)
            score = len(rel & set(order[:5])) / min(len(rel), 5)
            r5.append(score)
            by_type.setdefault(q.query_type, []).append(score)
            rr = 0.0
            for rank, did in enumerate(order[:10], start=1):
                if did in rel:
                    rr = 1.0 / rank
                    break
            mrr.append(rr)
        tbl.add_row(
            f"{len(ds):,}",
            f"{len(cs):,}",
            f"{statistics.mean(r1):.1%}",
            f"{statistics.mean(r5):.1%}",
            f"{statistics.mean(mrr):.3f}",
            f"{statistics.mean(by_type['vague_semantic']):.1%}",
            f"{statistics.mean(by_type['exact_lexical']):.1%}",
            f"{statistics.mean(by_type['hybrid_intent']):.1%}",
            f"{_percentile(lat, 0.50):.2f}",
        )
    console.print(tbl)
    console.print(
        "  decoys reuse the eval corpus vocabulary on purpose, so this is a harsher "
        "distractor set than a typical personal file store"
    )


# ------------------------------------------------------ latency / size at scale
def _copies(docs: list[SanitizedDocument], chunks: list[DocumentChunk], mult: int):
    if mult <= 1:
        return list(docs), list(chunks)
    ds, cs = list(docs), list(chunks)
    for k in range(1, mult):
        for d in docs:
            ds.append(
                SanitizedDocument(
                    doc_id=f"{d.doc_id}__c{k}",
                    source_path=f"{d.source_path}.copy{k}",
                    source_type=d.source_type,
                    title=f"{d.title} copy{k}",
                    raw_bytes=d.raw_bytes,
                    clean_bytes=d.clean_bytes,
                    cleaned_text=f"{d.cleaned_text}\nfiller-{k}",
                    content_hash=f"{d.content_hash}-{k}",
                    updated_at=d.updated_at,
                )
            )
        for c in chunks:
            cs.append(
                DocumentChunk(
                    doc_id=f"{c.doc_id}__c{k}",
                    chunk_index=c.chunk_index,
                    title=c.title,
                    heading_path=c.heading_path,
                    text=f"{c.text}\nfiller-{k}",
                    char_count=c.char_count,
                    token_count=c.token_count,
                )
            )
    return ds, cs


PROBE_QUERIES = (
    "short term bank credit line vendor payments",
    "Zarin Imam EES 713-853-7107",
    "goodwill assembled workforce intangible amortization",
    "San Juan gas index outlier physical swaps",
    "invoice.pdf",
)


def check_speed(console: Console, scales: tuple[int, ...]) -> None:
    docs, chunks, _queries = _load()
    _chunk_cfg, svd_cfg = _configs()

    tbl = Table(title="Latency and footprint as the index grows (same machine)")
    for col in ("chunks", "BM25S build", "BM25S p50", "FTS5 build", "FTS5 p50", "FTS5 p95", "dense p50", "DB MB"):
        tbl.add_column(col, justify="right")
    console.rule("[bold]3. Sub-millisecond survives in RAM, not in SQLite")
    for mult in scales:
        ds, cs = _copies(docs, chunks, mult)

        t0 = time.perf_counter()
        bm = BM25SIndex(method="lucene")
        bm.index_chunks(cs)
        bm_build = time.perf_counter() - t0
        for probe in PROBE_QUERIES:
            bm.search(probe, top_k=30)
        bm_lat: list[float] = []
        for i in range(REPS):
            probe = PROBE_QUERIES[i % len(PROBE_QUERIES)]
            t1 = time.perf_counter()
            bm.search(probe, top_k=30)
            bm_lat.append((time.perf_counter() - t1) * 1000.0)

        svd = SvdLsaEmbedder(config=svd_cfg, vector_type="float32").fit([c.text for c in cs])
        db = CACHE_DIR / f"limitations_{len(cs)}.db"
        if db.exists():
            db.unlink()
        idx = HybridSQLiteIndex(db, dim=svd.dim, vector_type="float32", model_id="limitations")
        t2 = time.perf_counter()
        idx.add_documents_and_chunks(ds, cs, svd)
        sql_build = time.perf_counter() - t2
        idx.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        idx.conn.commit()
        fts_lat: list[float] = []
        for i in range(REPS):
            probe = PROBE_QUERIES[i % len(PROBE_QUERIES)]
            t3 = time.perf_counter()
            idx.search_fts(probe, top_k=30)
            fts_lat.append((time.perf_counter() - t3) * 1000.0)
        qv = svd.encode_queries([PROBE_QUERIES[0]])[0]
        dense_lat: list[float] = []
        for _ in range(50):
            t4 = time.perf_counter()
            idx.search_dense(qv, top_k=30)
            dense_lat.append((time.perf_counter() - t4) * 1000.0)
        db_mb = sum(p.stat().st_size for p in db.parent.glob(db.name + "*")) / 1e6
        idx.close()

        tbl.add_row(
            f"{len(cs):,}",
            f"{bm_build:.2f}s",
            f"{_percentile(bm_lat, 0.50):.2f}",
            f"{sql_build:.2f}s",
            f"{_percentile(fts_lat, 0.50):.2f}",
            f"{_percentile(fts_lat, 0.95):.2f}",
            f"{_percentile(dense_lat, 0.50):.2f}",
            f"{db_mb:.1f}",
        )
    console.print(tbl)


# ------------------------------------------------------------ DB split check
def check_dbsize(console: Console) -> None:
    """Is the published '824 KB' actually a keyword-only index?"""
    docs, chunks, _queries = _load()
    _chunk_cfg, svd_cfg = _configs()
    svd = SvdLsaEmbedder(config=svd_cfg, vector_type="float32").fit([c.text for c in chunks])

    db = CACHE_DIR / "limitations_split.db"
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{db}{suffix}")
        if p.exists():
            p.unlink()

    def size_kb() -> float:
        return sum(p.stat().st_size for p in db.parent.glob(db.name + "*")) / 1024.0

    idx = HybridSQLiteIndex(db, dim=svd.dim, vector_type="float32", model_id="split")
    idx.add_documents_and_chunks(docs, chunks, svd)
    idx.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    idx.conn.commit()
    with_vec = size_kb()
    vec = idx.conn.execute(
        "SELECT count(*) AS c, coalesce(sum(length(embedding)), 0) AS b FROM chunks_vec"
    ).fetchone()
    idx.conn.execute("DELETE FROM chunks_vec")
    idx.conn.commit()
    idx.conn.execute("VACUUM")
    idx.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    idx.conn.commit()
    without_vec = size_kb()
    idx.close()

    console.rule("[bold]4. The published 824 KB contains the float32 vectors")
    console.print(f"  FTS5 + {svd.dim}d float32 vectors : {with_vec:.0f} KB  <- README 'SQLite Keyword Search' row")
    console.print(f"  FTS5 only (true keyword index)  : {without_vec:.0f} KB")
    console.print(
        f"  {vec['c']} vectors = {vec['b'] / 1024:.0f} KB of raw floats occupy "
        f"{with_vec - without_vec:.0f} KB of pages (sqlite-vec pads to 4 KB blocks)"
    )


CHECKS = {
    "leak": lambda c, ns: check_leak(c),
    "scale": lambda c, ns: check_scale(c, tuple(0 if x == 0 else x for x in ns.scale)),
    "speed": lambda c, ns: check_speed(c, tuple(1 if x == 0 else x for x in ns.speed)),
    "dbsize": lambda c, ns: check_dbsize(c),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark limitations probe")
    parser.add_argument(
        "--checks",
        default="leak,scale,speed,dbsize",
        help="comma list of: leak, scale, speed, dbsize",
    )
    parser.add_argument(
        "--scale",
        default="0,60,200",
        help="decoy multiples for the recall-at-scale table (0 = the published 52 files)",
    )
    parser.add_argument(
        "--speed",
        default="1,200",
        help="replication factors for the latency table",
    )
    args = parser.parse_args()
    args.scale = tuple(int(x) for x in args.scale.split(","))
    args.speed = tuple(int(x) for x in args.speed.split(","))

    console = Console()
    for name in args.checks.split(","):
        key = name.strip()
        if key not in CHECKS:
            raise SystemExit(f"unknown check {key!r}; choose from {sorted(CHECKS)}")
        CHECKS[key](console, args)


if __name__ == "__main__":
    main()
