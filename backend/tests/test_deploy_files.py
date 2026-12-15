"""Phase 15: static checks of the deployment files. They cannot prove an image builds (that needs a Docker daemon) but they catch the mistakes
that actually bite: a typo'd setting name, a secret written into a file, a port opened to the world, a header silently dropped."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from app.core.config import Settings

ROOT = Path(__file__).resolve().parents[2]
COMPOSE = ROOT / "infrastructure" / "docker-compose.yml"
NGINX = ROOT / "frontend" / "nginx.conf"
BACK_DF = ROOT / "backend" / "Dockerfile"
FRONT_DF = ROOT / "frontend" / "Dockerfile"


@pytest.fixture(scope="module")
def compose():
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))


def test_every_image_is_pinned_to_a_version():
    texts = [COMPOSE.read_text(), BACK_DF.read_text(), FRONT_DF.read_text()]
    images = [m.group(1) for t in texts for m in re.finditer(r"(?:^|\s)(?:image:|FROM)\s+(\S+)", t, re.M) if m.group(1) not in ("builder", "build") and not m.group(1).startswith("$")]
    assert images
    for img in images:
        if img in ("builder", "build"):
            continue
        assert ":" in img and not img.endswith(":latest"), f"unpinned image {img}"


def test_database_and_backend_are_not_published_only_the_web_port_and_only_locally(compose):
    s = compose["services"]
    assert "ports" not in s["postgres"] and "ports" not in s["backend"]
    ports = s["frontend"]["ports"]
    assert len(ports) == 1 and ports[0].startswith("127.0.0.1:")


def test_secrets_are_interpolated_never_written_in_the_file(compose):
    env = {**compose["services"]["postgres"]["environment"], **compose["services"]["backend"]["environment"]}
    for name in ("POSTGRES_PASSWORD", "API_KEYS", "LLM_API_KEY"):
        assert str(env[name]).startswith("${"), f"{name} must come from the environment"
    assert "${POSTGRES_PASSWORD}" in env["DATABASE_URL"]
    assert env["POSTGRES_PASSWORD"].startswith("${POSTGRES_PASSWORD:?") and env["API_KEYS"].startswith("${API_KEYS:?")     # refuse to start without them


def test_every_backend_setting_name_is_a_real_setting(compose):
    """A typo such as DATABASE_URI would be silently ignored and the app would run without a database."""
    fields = {n.upper() for n in Settings.model_fields}
    unknown = [k for k in compose["services"]["backend"]["environment"] if k not in fields]
    assert unknown == []


def test_startup_order_and_hardening(compose):
    s = compose["services"]
    assert s["backend"]["depends_on"]["postgres"]["condition"] == "service_healthy"
    assert s["frontend"]["depends_on"]["backend"]["condition"] == "service_healthy"
    assert "healthcheck" in s["postgres"]
    for name in ("backend", "frontend"):
        assert s[name]["cap_drop"] == ["ALL"] and "no-new-privileges:true" in s[name]["security_opt"]
        assert s[name]["restart"] == "unless-stopped"
    assert "edi_pgdata" in compose["volumes"]


def test_the_frontend_is_built_for_the_same_origin(compose):
    assert compose["services"]["frontend"]["build"]["args"]["VITE_API_BASE_URL"] == ""


def test_env_example_has_only_placeholders_and_every_required_variable():
    ex = (ROOT / "infrastructure" / ".env.example").read_text()
    required = set(re.findall(r"\$\{(\w+):\?", COMPOSE.read_text()))
    assert required == {"POSTGRES_PASSWORD", "API_KEYS"}
    for name in required:
        assert re.search(rf"^{name}=change-me", ex, re.M), f"{name} needs an obvious placeholder"
    assert not re.search(r"(sk-|gsk_|AIza)[A-Za-z0-9_-]{10,}", ex)                       # no real provider keys


@pytest.mark.parametrize("path", [BACK_DF, FRONT_DF])
def test_dockerfiles_are_multistage_have_a_healthcheck_and_leak_nothing(path):
    t = path.read_text()
    assert len(re.findall(r"^FROM ", t, re.M)) == 2 and "HEALTHCHECK" in t
    assert not re.search(r"^\s*(ENV|ARG)\s+\w*(KEY|SECRET|PASSWORD|TOKEN)\w*\s*=", t, re.M | re.I)
    assert not re.search(r"COPY\s+.*\.env", t)


def test_backend_runs_as_a_numeric_non_root_user_and_uses_the_python_entrypoint():
    t = BACK_DF.read_text()
    user = re.findall(r"^USER\s+(\S+)", t, re.M)
    assert user and user[-1].split(":")[0].isdigit() and user[-1].split(":")[0] != "0"
    assert 'ENTRYPOINT ["python", "docker_entrypoint.py"]' in t
    assert "--workers" not in t


def test_the_entrypoint_and_dockerfile_have_unix_line_endings():
    for p in (ROOT / "backend" / "docker_entrypoint.py", BACK_DF, FRONT_DF, NGINX, COMPOSE):
        assert b"\r\n" not in p.read_bytes(), f"{p.name} has Windows line endings"
    assert "eol=lf" in (ROOT / ".gitattributes").read_text()


@pytest.mark.parametrize("folder", ["backend", "frontend"])
def test_dockerignore_keeps_env_files_out_of_the_build_context(folder):
    lines = (ROOT / folder / ".dockerignore").read_text().split()
    assert ".env" in lines and ".env.*" in lines


def test_gitignore_protects_env_files():
    g = (ROOT / ".gitignore").read_text().split()
    assert ".env" in g and "!.env.example" in g


# ------------------------------------------------------------------ nginx
@pytest.fixture(scope="module")
def nginx():
    return NGINX.read_text()


def locations(conf):
    """(location line, body) pairs - good enough for this file, which has no nested braces inside locations."""
    return re.findall(r"location\s+([^{]+)\{([^}]*)\}", conf)


def test_csp_is_strict(nginx):
    csp = re.search(r'Content-Security-Policy "([^"]+)"', nginx).group(1)
    assert "unsafe-inline" not in csp and "unsafe-eval" not in csp and "*" not in csp.replace("'self'", "")
    for must in ("default-src 'self'", "script-src 'self'", "object-src 'none'", "frame-ancestors 'none'", "base-uri 'self'", "connect-src 'self'"):
        assert must in csp


def test_headers_are_on_error_responses_too_and_never_added_inside_a_location(nginx):
    assert len(re.findall(r"add_header .* always;", nginx)) >= 5
    for loc, body in locations(nginx):
        assert "add_header" not in body, f"add_header in location {loc.strip()} would drop the server-level security headers"


def test_upload_limit_is_above_the_application_limit(nginx):
    limit = int(re.search(r"client_max_body_size\s+(\d+)m;", nginx).group(1))
    assert limit > Settings().max_upload_mb                  # so the friendly 422 from the application is what users see up to the limit


def test_proxy_rules(nginx):
    api = dict(locations(nginx))["/api/ "]
    assert "proxy_pass http://edi_backend" in api and "proxy_set_header X-Forwarded-For $remote_addr" in api
    assert "$proxy_add_x_forwarded_for" not in nginx                   # a client-supplied X-Forwarded-For must not reach the rate limiter
    assert "server backend:8000" in nginx
    assert dict(locations(nginx))["= /metrics "].strip() == "return 404;"          # metrics are not served to the outside
    assert "/docs" not in nginx and "/openapi" not in nginx           # the API documentation is not exposed to the outside
    assert re.search(r"location ~ /\\\.\s*\{\s*deny all;", nginx)
    assert "try_files $uri /index.html" in nginx


@pytest.mark.skipif(not shutil.which("nginx"), reason="nginx not installed")
def test_nginx_accepts_the_configuration(tmp_path):
    site = tmp_path / "site.conf"
    site.write_text(NGINX.read_text().replace("server backend:8000", "server 127.0.0.1:1"))
    (tmp_path / "tmp").mkdir()
    main = tmp_path / "nginx.conf"
    main.write_text(f"pid {tmp_path}/n.pid; error_log {tmp_path}/e.log; events {{}} http {{ include /etc/nginx/mime.types; access_log off; "
                    f"client_body_temp_path {tmp_path}/tmp; proxy_temp_path {tmp_path}/tmp; fastcgi_temp_path {tmp_path}/tmp; uwsgi_temp_path {tmp_path}/tmp; scgi_temp_path {tmp_path}/tmp; include {site}; }}")
    r = subprocess.run(["nginx", "-t", "-c", str(main)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.skipif(not shutil.which("docker"), reason="docker CLI not installed")
def test_compose_file_renders(monkeypatch):
    r = subprocess.run(["docker", "compose", "-f", str(COMPOSE), "config", "--format", "json"], capture_output=True, text=True,
                       env={**__import__("os").environ, "POSTGRES_PASSWORD": "pw123", "API_KEYS": "k" * 30 + ":acme"})
    if r.returncode != 0 and "compose" in r.stderr.lower() and "not a docker command" in r.stderr.lower():
        pytest.skip("docker compose plugin missing")
    assert r.returncode == 0, r.stderr
    import json
    cfg = json.loads(r.stdout)
    assert cfg["services"]["backend"]["environment"]["DATABASE_URL"] == "postgresql://edi_user:pw123@postgres:5432/edi"


def test_compose_refuses_to_render_without_secrets(tmp_path):
    if not shutil.which("docker"):
        pytest.skip("docker CLI not installed")

    empty_env = tmp_path / "empty.env"
    empty_env.write_text("")

    env = __import__("os").environ.copy()
    env.pop("POSTGRES_PASSWORD", None)
    env.pop("API_KEYS", None)

    r = subprocess.run(
        ["docker", "compose", "--env-file", str(empty_env),
         "-f", str(COMPOSE), "config", "-q"],
        capture_output=True, text=True, env=env
    )
    if "not a docker command" in r.stderr.lower():
        pytest.skip("docker compose plugin missing")

    assert r.returncode != 0 and "POSTGRES_PASSWORD" in r.stderr


def test_nginx_trusts_forwarded_addresses_only_from_private_networks(nginx):
    assert "real_ip_header X-Forwarded-For;" in nginx
    trusted = re.findall(r"set_real_ip_from\s+(\S+);", nginx)
    assert trusted and all(t.startswith(("127.", "10.", "172.16.", "192.168.")) for t in trusted)     # never 0.0.0.0/0: anyone could then forge their address
