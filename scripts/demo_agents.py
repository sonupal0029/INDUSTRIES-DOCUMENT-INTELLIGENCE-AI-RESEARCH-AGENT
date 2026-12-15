"""Phase 9 demo: watch the agents work. Prints the answer, citations, caveats and which agents ran.

    python scripts/demo_agents.py
    python scripts/demo_agents.py --ask "What is the total on invoice INV-1001?"
    python scripts/demo_agents.py --engine langgraph      # needs: pip install langgraph
"""
import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import Settings, get_settings # noqa: E402
from app.core.errors import AppError  # noqa: E402
from app.embeddings.providers import HashingEmbedder  # noqa: E402
from app.services.container import build_services  # noqa: E402
from app.vectorstore.memory_store import InMemoryVectorStore  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ask", default=None)
ap.add_argument("--engine", choices=["builtin", "langgraph"], default="builtin")
ap.add_argument("--llm", action="store_true", help="use the LLM configured in .env")
args = ap.parse_args()
QUESTIONS = ["What is the total on invoice INV-1001?", "Who are the parties and what are the payment terms in vendor agreement 2025?",
             "How can vendor_agreement_2025 be cancelled?", "Which suppliers are paid within 90 days?",
             "What does the leave policy say about invoices?", "What is the capital of France?",
             "Summarize the vendor agreement 2026", "Compare the 2025 and 2026 agreements"]


async def main():
    settings = get_settings().model_copy(update={
        "ocr_enabled": False,
        "agent_engine": args.engine,
    })

    svc = build_services(
        settings,
        store=InMemoryVectorStore(),
        embedder=HashingEmbedder(1024),
        use_llm_from_settings=args.llm,
    )

    for p in sorted((ROOT / "data" / "sample_documents").glob("*")):
        if p.suffix.lower() in {".pdf", ".docx", ".txt"} and "scanned" not in p.name:
            svc.upload("demo", p.name, p.read_bytes())

    print(f"Engine: {args.engine} | answers: {'LLM' if svc.llm else 'extractive/extraction (no LLM)'}\n")

    for q in ([args.ask] if args.ask else QUESTIONS):
        r = await svc.run_agent("demo", q)
        print(f"Q: {q}\n   intent={r.intent} found={r.found} mode={r.mode} attempts={r.attempts}\n   A: {r.answer}")

        for c in r.citations:
            print(f"      [{c.label}] {c.document_name} p.{c.page}  {c.excerpt[:60]!r}")

        for note in r.caveats:
            print(f"   CAVEAT: {note}")

        for w in r.warnings:
            print(f"   warning: {w}")

        print("   agents: " + " -> ".join(f"{t['node']}({t['ms']}ms)" for t in r.trace) + "\n")
try:
    asyncio.run(main())
except AppError as exc:
    sys.exit(f"Error: {exc.message}")