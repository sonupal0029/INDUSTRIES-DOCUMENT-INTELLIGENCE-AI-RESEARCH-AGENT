"""Phase 15B: the CI workflow cannot be run here (it needs GitHub), so these tests check that everything it refers to really exists."""
import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WF = ROOT / ".github" / "workflows" / "ci.yml"


@pytest.fixture(scope="module")
def wf():
    return yaml.safe_load(WF.read_text(encoding="utf-8"))


def steps(wf):
    for name, job in wf["jobs"].items():
        for s in job["steps"]:
            yield name, job, s


def test_workflow_is_least_privilege_and_cancels_stale_runs(wf):
    assert wf["permissions"] == {"contents": "read"}
    assert wf["concurrency"]["cancel-in-progress"] is True
    assert set(wf[True]) == {"push", "pull_request"}                # YAML parses the key `on` as boolean True


def test_every_job_has_a_timeout(wf):
    assert all("timeout-minutes" in j for j in wf["jobs"].values())


def test_actions_are_pinned_to_a_major_version(wf):
    uses = [s["uses"] for _, _, s in steps(wf) if "uses" in s]
    assert uses and all(re.search(r"@v\d+$", u) for u in uses), uses


def test_no_secrets_or_tokens_are_written_in_the_workflow(wf):
    text = WF.read_text()
    assert not re.search(r"(sk-|gsk_|AIza|ghp_)[A-Za-z0-9_-]{10,}", text)
    assert "${{ secrets." not in text                              # this pipeline needs none; adding one should be a conscious decision


def test_every_script_and_file_the_workflow_runs_exists(wf):
    for _, job, s in steps(wf):
        run = s.get("run", "")
        for m in re.finditer(r"python (scripts/\S+\.py)", run):
            assert (ROOT / m.group(1)).exists(), m.group(1)
        for m in re.finditer(r"-f (infrastructure/\S+\.yml)", run):
            assert (ROOT / m.group(1)).exists(), m.group(1)
        wd = s.get("working-directory") or job.get("defaults", {}).get("run", {}).get("working-directory")
        if wd:
            assert (ROOT / wd).is_dir(), wd
    for key in ("cache-dependency-path",):
        for _, _, s in steps(wf):
            path = s.get("with", {}).get(key)
            if path:
                assert list(ROOT.glob(path)), path


def test_npm_scripts_used_by_ci_exist(wf):
    scripts = json.loads((ROOT / "frontend" / "package.json").read_text())["scripts"]
    for name, job, s in steps(wf):
        for m in re.finditer(r"npm (?:run )?(typecheck|test|build)\b", s.get("run", "")):
            assert m.group(1) in scripts, m.group(1)
    assert (ROOT / "frontend" / "package-lock.json").exists()      # `npm ci` refuses to run without it


def test_backend_job_runs_the_postgres_tests_against_a_test_named_database(wf):
    job = wf["jobs"]["backend"]
    url = job["env"]["TEST_DATABASE_URL"]
    assert url.rsplit("/", 1)[1] == job["services"]["postgres"]["env"]["POSTGRES_DB"] and "test" in url.rsplit("/", 1)[1]     # the tests refuse other names
    run = "\n".join(s.get("run", "") for s in job["steps"])
    assert "--cov-fail-under" in run and "eval_gate.py" in run
    assert (ROOT / "backend" / "requirements-dev.txt").exists()


def test_docker_job_builds_for_real_and_generates_its_secrets(wf):
    run = "\n".join(s.get("run", "") for s in wf["jobs"]["docker"]["steps"])
    assert "up --build --wait" in run and "openssl rand" in run and "down -v" in run
    assert "8080/metrics" in run and "404" in run                  # the smoke test proves /metrics is not public
    assert wf["jobs"]["docker"]["needs"] == ["backend", "frontend"]


def test_security_job_audits_both_ecosystems(wf):
    run = "\n".join(s.get("run", "") for s in wf["jobs"]["security"]["steps"])
    assert "pip-audit" in run and "npm audit" in run


def test_dependabot_covers_every_ecosystem_in_use():
    d = yaml.safe_load((ROOT / ".github" / "dependabot.yml").read_text())
    got = {(u["package-ecosystem"], u["directory"]) for u in d["updates"]}
    assert {("pip", "/backend"), ("npm", "/frontend"), ("docker", "/backend"), ("docker", "/frontend"), ("github-actions", "/")} <= got
