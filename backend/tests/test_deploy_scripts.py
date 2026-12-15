"""Phase 16: the server scripts, run for real with a fake `docker` command that records what it was asked to do."""
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "infrastructure" / "deploy"
SCRIPTS = sorted(DEPLOY.glob("*.sh"))
needs_bash = pytest.mark.skipif(not shutil.which("bash"), reason="bash not available")

FAKE_DOCKER = r"""#!/usr/bin/env bash
echo "docker $*" >> "$FAKE_LOG"
case "$*" in
  *"cp postgres:/tmp/edi.dump "*) dest="${@: -1}"; printf 'PGDMP-fake-dump' > "$dest" ;;
  *"cp "*" postgres:/tmp/check.dump"*) : ;;
  *"pg_restore --list"*) [ "${FAKE_RESTORE_FAILS:-0}" = "1" ] && exit 1 || exit 0 ;;
  *"ps --status running --services"*) [ "${FAKE_DB_RUNNING:-1}" = "1" ] && echo postgres; echo backend ;;
esac
exit 0
"""


@pytest.fixture
def env(tmp_path):
    """A throw-away copy of the project layout (scripts find the project from their own location) plus a fake docker on PATH."""
    proj = tmp_path / "proj"
    (proj / "infrastructure" / "deploy").mkdir(parents=True)
    (proj / "scripts").mkdir()
    for s in SCRIPTS:
        shutil.copy(s, proj / "infrastructure" / "deploy" / s.name)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    d = bindir / "docker"
    d.write_text(FAKE_DOCKER)
    d.chmod(d.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "docker.log"
    e = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "FAKE_LOG": str(log), "BACKUP_DIR": str(tmp_path / "backups"), "SKIP_PULL": "1"}
    return proj, e, log


def sh(script, e, cwd=None):
    return subprocess.run(["bash", str(script)], env=e, cwd=cwd, capture_output=True, text=True)


# ------------------------------------------------------------------ static
@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_every_script_is_strict_and_unix(path):
    t = path.read_bytes()
    assert t.startswith(b"#!/usr/bin/env bash\n") and b"\r\n" not in t
    assert b"set -euo pipefail" in t


@pytest.mark.skipif(not shutil.which("shellcheck"), reason="shellcheck not installed")
def test_shellcheck_is_clean():
    r = subprocess.run(["shellcheck", *map(str, SCRIPTS)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout


def test_backup_writes_inside_the_container_not_through_a_shell_redirect():
    t = (DEPLOY / "backup.sh").read_text()
    assert "pg_dump -U edi_user -d edi -Fc -f /tmp/edi.dump" in t
    assert not re.search(r"pg_dump[^\n]*>\s*\S", t)


# ------------------------------------------------------------------ backup.sh
@needs_bash
def test_backup_creates_a_named_dump_in_a_private_folder(env):
    proj, e, log = env
    r = sh(proj / "infrastructure/deploy/backup.sh", e)
    assert r.returncode == 0, r.stderr
    dumps = list(Path(e["BACKUP_DIR"]).glob("edi_*.dump"))
    assert len(dumps) == 1 and re.fullmatch(r"edi_\d{4}-\d\d-\d\d_\d{6}\.dump", dumps[0].name)
    if os.name != "nt":
        assert stat.S_IMODE(Path(e["BACKUP_DIR"]).stat().st_mode) == 0o700
    calls = log.read_text()
    assert "docker-compose.yml" in calls and "docker-compose.prod.yml" not in calls
    assert "backup ok" in r.stdout


@needs_bash
def test_backup_keeps_only_the_newest_n(env):
    proj, e, _ = env
    bd = Path(e["BACKUP_DIR"])
    bd.mkdir()
    for i in range(1, 6):
        (bd / f"edi_2020-01-0{i}_000000.dump").write_text("old")
    r = sh(proj / "infrastructure/deploy/backup.sh", {**e, "KEEP": "3"})
    assert r.returncode == 0, r.stderr
    names = sorted(p.name for p in bd.glob("edi_*.dump"))
    assert len(names) == 3
    assert names[:2] == ["edi_2020-01-04_000000.dump", "edi_2020-01-05_000000.dump"]      # the two newest old ones survive ...
    assert names[2].startswith("edi_2026") or names[2] > "edi_2020-01-05"                  # ... plus the dump just made


@needs_bash
def test_a_dump_that_fails_the_integrity_check_is_deleted_and_reported(env):
    proj, e, _ = env
    r = sh(proj / "infrastructure/deploy/backup.sh", {**e, "FAKE_RESTORE_FAILS": "1"})
    assert r.returncode == 1 and "INTEGRITY" in r.stderr
    assert list(Path(e["BACKUP_DIR"]).glob("edi_*.dump")) == []                           # a corrupt file must not sit there looking like a backup


@needs_bash
@pytest.mark.parametrize("bad", ["0", "abc", "-1", ""])
def test_invalid_keep_is_rejected_before_anything_is_touched(env, bad):
    proj, e, log = env
    r = sh(proj / "infrastructure/deploy/backup.sh", {**e, "KEEP": bad})
    if bad == "":
        return                                                                            # empty means "use the default"
    assert r.returncode == 2 and not log.exists()
