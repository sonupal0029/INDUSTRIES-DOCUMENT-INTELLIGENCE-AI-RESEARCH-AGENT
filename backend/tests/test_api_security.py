import pytest

from app.api.security import Authenticator, RateLimiter, parse_api_keys
from app.core.errors import AuthenticationError, RateLimitExceeded

K1, K2 = "k1-0123456789abcdef", "k2-0123456789abcdef"


def test_parse_keys():
    assert parse_api_keys(f"{K1}:acme, {K2}:beta_2") == {K1: "acme", K2: "beta_2"}
    assert parse_api_keys("") == {}


@pytest.mark.parametrize("raw", ["nocolon", f"{K1}:", f"{K1}:bad workspace!", "short:acme", f"{K1}:../etc"])
def test_parse_rejects_bad_entries(raw):
    with pytest.raises(ValueError):
        parse_api_keys(raw)


def test_workspace_comes_from_the_key():
    a = Authenticator({K1: "acme", K2: "beta"})
    assert a.workspace_for(K1) == "acme" and a.workspace_for(K2) == "beta"


@pytest.mark.parametrize("key", [None, "", "wrong-key-0123456789", K1 + "x", K1[:-1]])
def test_bad_keys_rejected(key):
    with pytest.raises(AuthenticationError):
        Authenticator({K1: "acme"}).workspace_for(key)


def test_no_keys_configured_is_closed_unless_dev_mode():
    with pytest.raises(AuthenticationError, match="no API keys"):
        Authenticator({}).workspace_for("anything")
    assert Authenticator({}, allow_anonymous=True).workspace_for(None) == "dev"


def test_rate_limiter_sliding_window():
    now = [0.0]
    rl = RateLimiter(3, 60, clock=lambda: now[0])
    for _ in range(3):
        rl.check("a")
    with pytest.raises(RateLimitExceeded) as e:
        rl.check("a")
    assert 1 <= e.value.retry_after_s <= 61
    rl.check("b")                      # other keys are independent
    now[0] = 61.0
    rl.check("a")                      # the window slid


def test_rate_limit_zero_disables():
    rl = RateLimiter(0)
    for _ in range(1000):
        rl.check("a")
