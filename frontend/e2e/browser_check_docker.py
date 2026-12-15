"""Phase 15: the deployed shape, in a real browser. ONE address serves the dashboard and (through nginx) the API.
   python e2e/browser_check_docker.py --app http://localhost:8080 --key YOUR_KEY
Checks: no Content-Security-Policy violation, same-origin connect (no CORS), upload, streamed answer, delete. Uploads a tiny text file and deletes it again."""
import argparse, pathlib, sys, tempfile
from playwright.sync_api import sync_playwright, expect

ap = argparse.ArgumentParser()
ap.add_argument("--app", default="http://localhost:8080")
ap.add_argument("--key", required=True)
ap.add_argument("--shots", default="e2e/shots")
a = ap.parse_args()
pathlib.Path(a.shots).mkdir(parents=True, exist_ok=True)
doc = pathlib.Path(tempfile.mkdtemp()) / "deploy_check_agreement.txt"
doc.write_text("SERVICES AGREEMENT\n\n1. Payment Terms. Northwind shall pay each invoice within 45 days of receipt of the invoice.\n\n"
               "2. Governing Law. This Agreement is governed by the laws of the State of Delaware.\n", encoding="utf-8")
problems = []

def check(label, cond, detail=""):
    if not cond:
        problems.append(label)
    print(("PASS  " if cond else "FAIL  ") + label + (f"   {detail}" if detail and not cond else ""))

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1200, "height": 800})
    console, csp = [], []
    page.on("console", lambda m: (csp if "content security policy" in m.text.lower() else console).append((m.type, m.text)) if m.type in ("error", "warning") else None)
    page.on("pageerror", lambda e: console.append(("pageerror", str(e))))
    resp = page.goto(a.app)
    check("page loads", resp is not None and resp.status == 200)
    check("CSP header is sent with the page", "default-src 'self'" in (resp.headers.get("content-security-policy") or ""))
    check("framing is refused (X-Frame-Options)", resp.headers.get("x-frame-options") == "DENY")
    check("the address field is empty (same origin)", page.get_by_label("Backend address").input_value() == "")

    page.get_by_label("API key").fill(a.key)
    page.get_by_role("button", name="Connect").click()
    expect(page.get_by_text("Connected to")).to_be_visible()
    check("connected through nginx, no CORS involved", True)

    page.locator("input[type=file]").set_input_files(str(doc))
    expect(page.locator(".uploads li.done")).to_be_visible(timeout=60000)
    check("upload works through the proxy", True)

    page.get_by_role("tab", name="Ask").click()
    page.get_by_label("Your question").fill("How many days does Northwind have to pay an invoice?")
    page.get_by_role("button", name="Ask", exact=True).click()
    expect(page.get_by_role("list", name="Sources")).to_be_visible(timeout=30000)
    check("streamed answer mentions 45 days", "45 days" in page.locator(".answer").first.inner_text())
    page.screenshot(path=f"{a.shots}/docker_ask.png", full_page=True)

    page.get_by_role("tab", name="Documents").click()
    page.once("dialog", lambda d: d.accept())
    page.get_by_role("button", name=f"Delete {doc.name}").click()
    expect(page.get_by_role("cell", name=doc.name, exact=True)).to_have_count(0)
    check("delete works", True)

    check(f"no Content-Security-Policy violations ({len(csp)})", not csp, str(csp[:2]))
    check(f"no console errors or page errors ({len(console)})", not console, str(console[:2]))
    browser.close()

print(f"\n{'ALL PASSED' if not problems else str(len(problems)) + ' FAILED'}")
sys.exit(1 if problems else 0)
