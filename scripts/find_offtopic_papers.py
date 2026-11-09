"""List library papers that match none of the library's topics. Read-only: nothing is deleted.

Each paper's title + abstract is scored against every topic with the local reranker; papers
whose best score is under the relevance cutoff are listed for a person to review.
Run: python -m scripts.find_offtopic_papers [--topic "Computer vision" ...] [--json report.json]
"""
import argparse
import json
import os
import sys
from contextlib import contextmanager

from rag_system.relevance import get_relevance_threshold
from rag_system.utils import setup_windows_encoding

METADATA_PATH = os.path.join("data", "papers_metadata.json")
# Title plus the start of the abstract carries the topic and scores about 6x faster than the whole abstract.
TEXT_CHARS = 300


def library_topics():
    """The search topics the library was built from (scripts/batch_ingestion.py)."""
    from scripts.batch_ingestion import QUERIES
    return list(QUERIES)


@contextmanager
def without_cohere():
    """Score with a local model only, so a large library never becomes thousands of paid calls."""
    saved = os.environ.pop("COHERE_API_KEY", None)
    try:
        yield
    finally:
        if saved is not None:
            os.environ["COHERE_API_KEY"] = saved


def load_papers(path=METADATA_PATH):
    with open(path, "r", encoding="utf-8") as f:
        papers = json.load(f)
    return [p for p in papers if p.get("paper_id") or p.get("paperId")]


def paper_text(paper, limit=TEXT_CHARS):
    return f"{paper.get('title', '')}. {paper.get('summary', '')}"[:limit]


def score_papers(papers, topics, reranker, threshold):
    """Best topic score per paper. A paper stops being scored once one topic clears the cutoff,
    so only doubtful papers are checked against every topic."""
    best = [(0.0, None)] * len(papers)
    pending = list(range(len(papers)))
    for number, topic in enumerate(topics, 1):
        if not pending:
            break
        passages = [{"id": i, "text": paper_text(papers[i]), "metadata": {}} for i in pending]
        for scored in reranker.rerank(topic, passages):
            value = scored.get("relevance_score") or 0.0
            if value > best[scored["id"]][0]:
                best[scored["id"]] = (value, topic)
        pending = [i for i in pending if best[i][0] < threshold]
        print(f"  topic {number}/{len(topics)}: {len(pending)} paper(s) still unmatched", file=sys.stderr, flush=True)
    return best


def build_report(papers, topics, reranker, threshold=None):
    threshold = threshold if threshold is not None else get_relevance_threshold(reranker.provider)
    rows = []
    for paper, (score, topic) in zip(papers, score_papers(papers, topics, reranker, threshold)):
        rows.append({
            "paper_id": paper.get("paper_id") or paper.get("paperId"),
            "title": paper.get("title", ""),
            "categories": paper.get("categories") or [],
            "best_topic_score": round(score, 3),
            "closest_topic": topic,
            "off_topic": score < threshold,
        })
    rows.sort(key=lambda r: r["best_topic_score"])
    return {"threshold": threshold, "reranker": reranker.provider, "topics": topics,
            "papers_checked": len(rows), "off_topic_count": sum(r["off_topic"] for r in rows), "papers": rows}


def print_report(report, show_all=False):
    flagged = [r for r in report["papers"] if r["off_topic"]]
    print(f"\nChecked {report['papers_checked']} papers against {len(report['topics'])} library topics "
          f"({report['reranker']}, cutoff {report['threshold']:.2f}).")
    print(f"{len(flagged)} paper(s) match no library topic and are worth reviewing:\n")
    for row in (report["papers"] if show_all else flagged):
        mark = "OFF-TOPIC" if row["off_topic"] else "ok"
        cats = ",".join(row["categories"][:3]) or "-"
        print(f"  {mark:9} {row['best_topic_score']:.3f}  {row['paper_id']:<16} [{cats}] {row['title'][:80]}")
        print(f"            closest topic: {row['closest_topic']}")
    if not flagged:
        print("  None. Every paper matches at least one library topic.")
    print("\nThis report changes nothing. Review the list before removing any paper.")


def main(argv=None):
    setup_windows_encoding()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--topic", action="append", default=[],
                        help="Extra topic your library covers (repeatable), e.g. 'Computer vision'.")
    parser.add_argument("--threshold", type=float, help="Override the reranker's relevance cutoff (0-1).")
    parser.add_argument("--json", dest="json_path", help="Also write the full report to this JSON file.")
    parser.add_argument("--all", action="store_true", help="List every paper, not only the flagged ones.")
    args = parser.parse_args(argv)
    if args.threshold is not None and not 0.0 < args.threshold <= 1.0:
        parser.error("--threshold must be greater than 0 and at most 1.")
    if not os.path.exists(METADATA_PATH):
        print(f"❌ No library metadata at {METADATA_PATH}. Run this from the project root.")
        return 1

    from rag_system.query_rag import Reranker
    with without_cohere():
        reranker = Reranker()
    if not reranker.is_active:
        print("❌ No local reranker is available, so papers cannot be scored.")
        return 1

    topics = list(dict.fromkeys(library_topics() + [t.strip() for t in args.topic if t.strip()]))
    report = build_report(load_papers(), topics, reranker, threshold=args.threshold)
    print_report(report, show_all=args.all)
    if args.json_path:
        with open(args.json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"Full report written to {args.json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
