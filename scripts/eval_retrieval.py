"""Measure retrieval quality on a real document across search configurations.

Runs the same ingestion the live Quarry server uses (extraction tier +
DoclingChunker with consolidation, falling back to the hierarchy chunker),
indexes the chunks once per embedding model, then scores every configuration
against a page-anchored golden question set (see
``chonk.testing.metrics``). Vectors are cached beside the chunk cache so
repeated runs only pay for extraction and embedding once.

Example::

    python scripts/eval_retrieval.py --pdf "MIL-STD-40051-2D Change 1.pdf" \\
        --golden quarry/eval/milstd_golden.json \\
        --modes dense hybrid hybrid+rerank --top-k 5

Modes: ``dense`` (cosine only), ``hybrid`` (BM25 + dense with RRF),
``hybrid+rerank`` / ``dense+rerank`` (adds the cross-encoder reranker).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chonk.core.document import ChonkDocument  # noqa: E402
from chonk.testing.metrics import (  # noqa: E402
    GoldenSet,
    RetrievalReport,
    evaluate_retrieval,
    format_comparison,
)
from chonk.testing.searcher import RetrievalTester  # noqa: E402

logger = logging.getLogger("eval_retrieval")

DEFAULT_MODES = ("dense", "hybrid", "hybrid+rerank")


def parse_mode(mode: str) -> tuple[str, bool]:
    """Split a mode label into ``(search_mode, rerank)``.

    Args:
        mode: ``"dense"``, ``"hybrid"``, optionally suffixed with ``"+rerank"``.

    Returns:
        The search mode and whether reranking is enabled.

    Raises:
        ValueError: For an unrecognized label.
    """
    base, _, suffix = mode.partition("+")
    if base not in ("dense", "hybrid") or suffix not in ("", "rerank"):
        raise ValueError(f"unknown mode {mode!r}; use dense|hybrid[+rerank]")
    return base, suffix == "rerank"


def cache_paths(pdf: Path, cache_dir: Path, tier: str, embed_model: str) -> tuple[Path, Path]:
    """Chunk-cache and vector-cache paths for a document/tier/model combination."""
    stem = pdf.stem.replace(" ", "_")
    chunks = cache_dir / f"{stem}.{tier}.chunks.json"
    model_tag = embed_model.replace("/", "_")
    vectors = cache_dir / f"{stem}.{tier}.{model_tag}.index.npz"
    return chunks, vectors


def ingest(pdf: Path, tier: str, embed_model: str) -> ChonkDocument:
    """Extract and chunk ``pdf`` the way the live server does.

    Args:
        pdf: Source PDF.
        tier: Extraction tier name (``fast``, ``enhanced``, ``ai``).
        embed_model: Embedding model id (drives the HybridChunker tokenizer).

    Returns:
        A chunked ``ChonkDocument``.
    """
    from chonk.chunkers import ChunkerConfig, ChunkerRegistry
    from chonk.extraction.strategy import ExtractionTier, get_extractor

    started = time.perf_counter()
    result = get_extractor(ExtractionTier(tier)).extract(pdf)
    document = ChonkDocument(
        id=ChonkDocument.generate_id(),
        source_path=pdf,
        source_type="pdf",
        blocks=result.blocks,
        chunks=[],
        metadata=result.metadata,
        loader_used=f"extraction:{result.tier_used.value}",
    )
    logger.info(
        "extracted %d blocks via %s in %.1fs",
        len(result.blocks),
        result.tier_used.value,
        time.perf_counter() - started,
    )

    docling_doc = getattr(result, "docling_document", None)
    if docling_doc is not None:
        from chonk.chunkers.docling_chunker import DoclingChunker

        started = time.perf_counter()
        document.chunks = DoclingChunker(embed_model=embed_model).chunk_docling_document(
            docling_doc
        )
        document.chunker_used = "docling"
        logger.info(
            "docling chunking -> %d chunks in %.1fs",
            len(document.chunks),
            time.perf_counter() - started,
        )
    else:
        ChunkerRegistry.chunk_document(document, "hierarchy", ChunkerConfig())
        logger.info("hierarchy chunking -> %d chunks", len(document.chunks))
    return document


def load_or_ingest(pdf: Path, tier: str, embed_model: str, chunk_cache: Path) -> ChonkDocument:
    """Reuse cached chunks when present, otherwise ingest and cache."""
    if chunk_cache.exists():
        data = json.loads(chunk_cache.read_text(encoding="utf-8"))
        document = ChonkDocument.from_dict(data)
        logger.info("loaded %d cached chunks from %s", len(document.chunks), chunk_cache)
        return document
    document = ingest(pdf, tier, embed_model)
    chunk_cache.parent.mkdir(parents=True, exist_ok=True)
    chunk_cache.write_text(json.dumps(document.to_dict()), encoding="utf-8")
    return document


def run_modes(
    document: ChonkDocument,
    golden: GoldenSet,
    modes: list[str],
    top_k: int,
    embed_model: str,
    rerank_model: str | None,
    vector_cache: Path,
) -> list[RetrievalReport]:
    """Index once per mode (sharing cached vectors) and evaluate each."""
    reports: list[RetrievalReport] = []
    for mode in modes:
        search_mode, rerank = parse_mode(mode)
        kwargs: dict[str, object] = {"search_mode": search_mode, "rerank": rerank}
        if rerank and rerank_model:
            kwargs["rerank_model"] = rerank_model
        tester = RetrievalTester(model_name=embed_model, **kwargs)  # type: ignore[arg-type]
        reused = tester.load_index(vector_cache)
        started = time.perf_counter()
        tester.index_documents([document])
        logger.info(
            "[%s] indexed %d chunks in %.1fs (%d vectors reused)",
            mode,
            tester.chunk_count,
            time.perf_counter() - started,
            reused,
        )
        tester.save_index(vector_cache)
        report = evaluate_retrieval(tester, golden, top_k=top_k, label=mode)
        reports.append(report)
        logger.info("[%s] %s", mode, report.summary())
    return reports


def write_results(
    out_dir: Path,
    pdf: Path,
    golden: GoldenSet,
    document: ChonkDocument,
    reports: list[RetrievalReport],
    args: argparse.Namespace,
) -> Path:
    """Persist a JSON report with per-question outcomes for every mode."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"retrieval-{pdf.stem.replace(' ', '_')}-{stamp}.json"
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "pdf": pdf.name,
        "golden": {"document": golden.document, "n_queries": len(golden.queries)},
        "config": {
            "tier": args.tier,
            "embed_model": args.embed_model,
            "rerank_model": args.rerank_model,
            "top_k": args.top_k,
            "chunks": len(document.chunks),
            "chunker": document.chunker_used,
        },
        "summary": [r.summary() for r in reports],
        "reports": [r.to_dict() for r in reports],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    """CLI definition."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--pdf", required=True, type=Path, help="Source PDF to ingest")
    parser.add_argument(
        "--golden",
        type=Path,
        default=REPO_ROOT / "quarry" / "eval" / "milstd_golden.json",
        help="Golden question set JSON",
    )
    parser.add_argument(
        "--modes", nargs="+", default=list(DEFAULT_MODES), help="Configurations to compare"
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--tier", default="enhanced", choices=["fast", "enhanced", "ai"])
    parser.add_argument("--embed-model", default="all-MiniLM-L6-v2")
    parser.add_argument(
        "--rerank-model", default=None, help="Override the default reranker model id"
    )
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "quarry" / "eval" / ".cache")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "quarry" / "eval" / "results")
    parser.add_argument("--show-misses", type=int, default=5, help="Misses to print per mode")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    for mode in args.modes:
        parse_mode(mode)  # fail fast on typos

    golden = GoldenSet.load(args.golden)
    if golden.document and golden.document != args.pdf.name:
        logger.warning(
            "golden set was authored for %r but evaluating %r", golden.document, args.pdf.name
        )

    chunk_cache, vector_cache = cache_paths(args.pdf, args.cache_dir, args.tier, args.embed_model)
    document = load_or_ingest(args.pdf, args.tier, args.embed_model, chunk_cache)
    reports = run_modes(
        document, golden, args.modes, args.top_k, args.embed_model, args.rerank_model, vector_cache
    )

    print()
    print(
        f"{args.pdf.name}: {len(document.chunks)} chunks ({document.chunker_used}), "
        f"{len(golden.queries)} questions, top_k={args.top_k}"
    )
    print(format_comparison(reports))
    for report in reports:
        misses = report.misses()
        if misses and args.show_misses:
            shown = min(len(misses), args.show_misses)
            print(f"\n[{report.label}] {len(misses)} misses, first {shown}:")
            for outcome in misses[: args.show_misses]:
                got = [r["pages"] for r in outcome.retrieved]
                print(f"  {outcome.query_id} expected p{outcome.expected_pages} got {got}")

    path = write_results(args.out, args.pdf, golden, document, reports, args)
    print(f"\nreport: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
