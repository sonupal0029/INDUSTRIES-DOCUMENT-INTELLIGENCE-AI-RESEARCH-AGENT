"""Real-browser check of Phase 13 Part A (needs: backend running, `npm run dev` running, `pip install playwright` + `playwright install chromium`).
   python e2e/browser_check.py --api http://localhost:8000 --key YOUR_KEY --file ../data/sample_documents/vendor_agreement_2025.pdf
Uploads the file into your workspace and deletes it again at the end."""
import argparse, sys
from playwright.sync_api import sync_playwright, expect

ap = argparse.ArgumentParser()
ap.add_argument("--app", default="http://localhost:5173")
ap.add_argument("--api", default="http://localhost:8000")
ap.add_argument("--key", required=True)
ap.add_argument("--file", required=True)
ap.add_argument("--shots", default="e2e/shots")
a = ap.parse_args()
import os, pathlib
pathlib.Path(a.shots).mkdir(parents=True, exist_ok=True)
name = os.path.basename(a.file)
problems, ok = [], []

def check(label, cond):
    (ok if cond else problems).append(label)
    print(("PASS  " if cond else "FAIL  ") + label)

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1200, "height": 800})
    console = []
    page.on("console", lambda m: console.append((m.type, m.text)) if m.type in ("error", "warning") else None)
    page.on("pageerror", lambda e: console.append(("pageerror", str(e))))
    page.goto(a.app)
    page.screenshot(path=f"{a.shots}/1_welcome.png")
    check("welcome screen shows", page.get_by_text("Getting started").is_visible())

    page.get_by_label("Backend address").fill(a.api)
    page.get_by_label("API key").fill("wrong-key-wrong-key")
    page.get_by_role("button", name="Connect").click()
    expect(page.get_by_role("alert")).to_be_visible()
    check("wrong key -> readable error from the server", "API key" in page.get_by_role("alert").inner_text() or "Invalid" in page.get_by_role("alert").inner_text())
    check("wrong key is NOT remembered", page.evaluate("sessionStorage.getItem('edi.apiKey')") is None)

    page.get_by_label("API key").fill(a.key)
    page.get_by_role("button", name="Connect").click()
    expect(page.get_by_text("Connected to")).to_be_visible()
    check("connected (CORS preflight + status call worked in a real browser)", True)

    page.locator("input[type=file]").set_input_files(a.file)
    expect(page.locator(".uploads li.done")).to_be_visible(timeout=60000)
    check("browser multipart upload succeeded", True)
    expect(page.get_by_role("cell", name=name, exact=True)).to_be_visible()
    check("uploaded file appears in the table", True)
    page.screenshot(path=f"{a.shots}/2_documents.png")

    page.locator(".uploads").wait_for()
    page.reload()
    check("after a page reload the form is back and the key field is prefilled from this tab's session", page.get_by_label("API key").input_value() == a.key)
    page.get_by_role("button", name="Connect").click()
    expect(page.get_by_role("cell", name=name, exact=True)).to_be_visible()
    check("reconnect shows the stored document again", True)

    page.once("dialog", lambda d: d.accept())
    page.get_by_role("button", name=f"Delete {name}").click()
    expect(page.get_by_role("cell", name=name, exact=True)).to_have_count(0)
    check("delete (with browser confirm dialog) removes it", True)

    page.get_by_role("button", name="Disconnect").click()
    check("disconnect clears the key field", page.get_by_label("API key").input_value() == "")
    check("disconnect clears sessionStorage", page.evaluate("sessionStorage.getItem('edi.apiKey')") is None)
    page.screenshot(path=f"{a.shots}/3_disconnected.png")

    bad = [c for c in console if "401" not in c[1]]        # the deliberate wrong-key attempt logs one 401
    check(f"no unexpected console errors ({len(bad)})", not bad)
    for c in bad: print("   console:", c)
    browser.close()

print(f"\n{len(ok)} passed, {len(problems)} failed")
sys.exit(1 if problems else 0)
