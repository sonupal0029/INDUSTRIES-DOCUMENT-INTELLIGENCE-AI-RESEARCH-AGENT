"""Phase 17: the documentation must not lie. Paths it mentions exist, commands point at real scripts, and the interview bank is complete."""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = [ROOT / "README.md", ROOT / "docs" / "ARCHITECTURE.md", ROOT / "docs" / "VERIFICATION_STATUS.md", ROOT / "docs" / "PORTFOLIO_PITCH.md",
        ROOT / "docs" / "INTERVIEW_QUESTIONS.md", ROOT / "infrastructure" / "README.md", ROOT / "infrastructure" / "OPERATIONS.md"]


def text(p):
    return p.read_text(encoding="utf-8")


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_every_linked_or_referenced_file_exists(path):
    t = text(path)
    missing = []
    for m in re.finditer(r"\]\((?!https?:|#|mailto:)([^)\s]+)\)", t):          # markdown links
        target = (path.parent / m.group(1).split("#")[0]).resolve()
        if not target.exists():
            missing.append(m.group(1))
    for m in re.finditer(r"`((?:backend|frontend|infrastructure|scripts|docs|data)/[A-Za-z0-9_./-]+)`", t):        # `path/in/backticks`
        p = m.group(1).rstrip("/")
        if "*" in p or "<" in p:
            continue
        if p.startswith("data/sample_documents/"):
            continue
        if not (ROOT / p).exists():
            missing.append(p)
    assert not missing, f"{path.name} mentions files that do not exist: {sorted(set(missing))}"


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_commands_reference_real_scripts(path):
    for m in re.finditer(r"python (?:scripts[\\/]|e2e[\\/]|frontend[\\/]e2e[\\/])?([A-Za-z0-9_]+\.py)", text(path)):
        name = m.group(1)
        found = list(ROOT.rglob(name))
        assert any("node_modules" not in str(f) and ".venv" not in str(f) for f in found), f"{path.name}: {name} not found"


def test_interview_bank_has_at_least_50_numbered_questions_in_order():
    nums = [int(n) for n in re.findall(r"^### (\d+)\. ", text(ROOT / "docs" / "INTERVIEW_QUESTIONS.md"), re.M)]
    assert len(nums) >= 50 and nums == list(range(1, len(nums) + 1))


def test_every_question_has_an_answer():
    t = text(ROOT / "docs" / "INTERVIEW_QUESTIONS.md")
    parts = re.split(r"^### \d+\. .*$", t, flags=re.M)[1:]
    assert all(len(re.sub(r"^---.*$|^## .*$", "", p, flags=re.M).strip().split()) >= 20 for p in parts)


def test_documents_do_not_overclaim():
    banned = ["production-ready", "state-of-the-art", "enterprise-grade", "100% accurate", "guaranteed", "zero hallucination"]
    for p in DOCS:
        low = text(p).lower()
        for phrase in banned:
            assert phrase not in low, f"{p.name} uses the unverifiable phrase {phrase!r}"


def test_readme_does_not_present_synthetic_numbers_as_cuad_results():
    t = text(ROOT / "README.md")
    assert "synthetic" in t.lower() and "not yet measured" in t.lower()
    row = re.search(r"\| \*\*CUAD, 25 contracts\*\* \|(.*)\|", t).group(1)
    assert not re.search(r"\d+\.\d%", row), "a CUAD row with numbers needs real results: remove this test failure only after running scripts/eval_cuad.py"


def test_verification_status_marks_the_unrun_items():
    t = text(ROOT / "docs" / "VERIFICATION_STATUS.md")
    for item in ("Docker images build", "GitHub Actions workflow passes", "Results on real contracts (CUAD)"):
        line = next(l for l in t.splitlines() if item in l)
        assert "**—**" in line, f"{item!r} must be marked as not run unless you have run it"


def test_documented_version_matches_the_code():
    from app.version import __version__
    assert f"version {__version__}" in text(ROOT / "README.md")
    assert __version__ in text(ROOT / "docs" / "VERIFICATION_STATUS.md")
    assert json.loads((ROOT / "frontend" / "package.json").read_text())["version"] == __version__


def test_no_secrets_in_documents():
    for p in DOCS:
        assert not re.search(r"(sk-|gsk_|AIza|ghp_)[A-Za-z0-9_-]{10,}", text(p)), p.name
