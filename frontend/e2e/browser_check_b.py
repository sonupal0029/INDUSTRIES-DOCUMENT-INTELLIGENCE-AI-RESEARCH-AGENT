"""Real-browser check of Phase 13 Part B: ask (streaming), sources, agent, compare, reports (real downloads), history.
Needs the backend and `npm run dev` running. Uploads the two sample contracts into your workspace and deletes them at the end.
   python e2e/browser_check_b.py --api http://localhost:8000 --key YOUR_KEY --dir ..\\data\\sample_documents
"""
import argparse, os, pathlib, re, sys
from playwright.sync_api import sync_playwright, expect

ap = argparse.ArgumentParser()
ap.add_argument("--app", default="http://localhost:5173")
ap.add_argument("--api", default="http://localhost:8000")
ap.add_argument("--key", required=True)
ap.add_argument("--dir", required=True)
ap.add_argument("--shots", default="e2e/shots")
a = ap.parse_args()
pathlib.Path(a.shots).mkdir(parents=True, exist_ok=True)
F1, F2 = os.path.join(a.dir, "vendor_agreement_2025.pdf"), os.path.join(a.dir, "vendor_agreement_2026.docx")
ok, bad = [], []

def check(label, cond, extra=""):
    (ok if cond else bad).append(label)
    print(("PASS  " if cond else "FAIL  ") + label + (f"   [{extra}]" if extra and not cond else ""))

with sync_playwright() as p:
    browser = p.chromium.launch()
    ctx = browser.new_context(viewport={"width": 1200, "height": 900}, accept_downloads=True)
    page = ctx.new_page()
    console, failed_requests = [], []
    page.on("console", lambda m: console.append(m.text) if m.type in ("error", "warning") else None)
    page.on("pageerror", lambda e: console.append("pageerror: " + str(e)))
    page.on("requestfailed", lambda r: failed_requests.append(r.url))
    tab = lambda n: page.get_by_role("tab", name=n).click()

    page.goto(a.app)
    page.get_by_label("Backend address").fill(a.api)
    page.get_by_label("API key").fill(a.key)
    page.get_by_role("button", name="Connect").click()
    expect(page.get_by_text("Connected to")).to_be_visible()
    page.locator("input[type=file]").set_input_files([F1, F2])
    expect(page.locator(".uploads li.done")).to_have_count(2, timeout=90000)
    check("two real contracts uploaded through the browser", True)

    # ---- Ask (streaming)
    tab("Ask")
    page.get_by_label("Your question").fill("How many days does Northwind have to pay an invoice?")
    page.get_by_role("button", name="Ask", exact=True).click()
    sources = page.get_by_role("list", name="Sources")
    expect(sources).to_be_visible(timeout=30000)
    answer = page.locator(".answer").first.inner_text()
    check("answer mentions 45 days", "45 days" in answer, answer[:120])
    n_src = sources.locator("li").count()
    check(f"sources listed with page numbers ({n_src})", n_src >= 1 and "page" in sources.locator("li").first.inner_text())
    page.locator(".answer .cite").first.click()
    check("clicking [S1] highlights the source", sources.locator("li.hl").count() == 1)
    page.screenshot(path=f"{a.shots}/4_ask.png", full_page=True)

    page.get_by_label("Your question").fill("What is the meaning of life on Mars?")
    page.get_by_role("button", name="Ask", exact=True).click()
    expect(page.get_by_text("do not contain enough evidence")).to_be_visible(timeout=30000)
    check("unanswerable question says so and shows no sources", page.get_by_role("list", name="Sources").count() == 0)

    # ---- Agent
    page.get_by_role("radio", name="Agent").check()
    page.get_by_label("Your question").fill("Compare the two vendor agreements")
    page.get_by_role("button", name="Ask", exact=True).click()
    expect(page.get_by_text("Comparison details")).to_be_visible(timeout=30000)
    check("agent understood 'compare' and shows the comparison", page.locator("strong", has_text="compare").count() >= 1)
    check("agent trace available", page.get_by_text("How the agent got here").count() == 1)

    # ---- Compare tab
    tab("Compare")
    sel = page.locator("#cmp-h").locator("xpath=ancestor::section").get_by_role("combobox")
    sel.nth(0).select_option(label="vendor_agreement_2025.pdf")
    sel.nth(1).select_option(label="vendor_agreement_2026.docx")
    page.get_by_role("button", name="Compare", exact=True).click()
    cmp = page.locator("section[aria-labelledby=cmp-h]")          # all pages stay mounted: scope to this tab's section
    expect(cmp.get_by_label("Summary")).to_be_visible(timeout=30000)
    total = cmp.get_by_text(" shown").first.inner_text()
    cmp.get_by_label("Kind of change").select_option("removed")
    removed = cmp.get_by_text(" shown").first.inner_text()
    check(f"'only in A' filter narrows the list ('{total}' -> '{removed}')", total == "6 of 6 shown" and removed == "3 of 6 shown")
    cmp.get_by_label("Kind of change").select_option("all")
    cmp.get_by_label("High priority only").check()       # in this pair every change is high priority, so the list correctly stays whole
    check("high-priority filter keeps all-high list intact", cmp.get_by_text(" shown").first.inner_text() == total)
    cmp.get_by_label("High priority only").uncheck()
    check("key-term table present with effective date", cmp.get_by_label("Key term comparison").get_by_text("effective date").count() == 1)
    check("word-level change shown (<del>/<ins>)", cmp.locator(".change del").count() >= 1 and cmp.locator(".change ins").count() >= 1)
    page.screenshot(path=f"{a.shots}/5_compare.png", full_page=True)

    # ---- Reports tab (real file downloads)
    tab("Reports")
    page.get_by_role("radio", name="Comparison report").check()
    rs = page.locator("#rep-h").locator("xpath=ancestor::section").get_by_role("combobox")
    rs.nth(0).select_option(label="vendor_agreement_2025.pdf")
    rs.nth(1).select_option(label="vendor_agreement_2026.docx")
    page.get_by_label("Format").select_option("md")
    before = page.locator(".saved li").count()                    # the workspace may already hold saved reports
    with page.expect_download() as dl:
        page.get_by_role("button", name="Create report").click()
    d = dl.value
    path = d.path()
    text = pathlib.Path(path).read_text(encoding="utf-8")
    check(f"downloaded real file '{d.suggested_filename}' (.md)", d.suggested_filename.endswith(".md") and text.startswith("# Comparison report"))
    expect(page.get_by_role("status")).to_contain_text("saved it below")
    check("browser could read X-Report-Id (CORS expose works): saved copy offered", True)
    expect(page.locator(".saved li")).to_have_count(before + 1)
    newest = page.locator(".saved li").first                      # newest first
    check("newest saved report is the comparison we just made", "Comparison report" in newest.inner_text())
    with page.expect_download() as dl2:
        newest.get_by_role("button", name=re.compile(r" as PDF$")).click()
    b = pathlib.Path(dl2.value.path()).read_bytes()
    check("re-downloaded the saved report as a real PDF", b[:4] == b"%PDF", repr(b[:8]))
    page.screenshot(path=f"{a.shots}/6_reports.png", full_page=True)
    page.once("dialog", lambda dlg: dlg.accept())
    newest.get_by_role("button", name="Delete").click()
    expect(page.locator(".saved li")).to_have_count(before)
    check("saved report deleted", True)

    # ---- History tab
    tab("History")
    items = page.locator(".history > li")
    expect(items.first).to_be_visible()
    n = items.count()
    check(f"history lists the questions asked ({n})", n >= 3)
    check("newest first (agent compare question on top)", "Compare the two vendor agreements" in items.first.inner_text())
    check("unanswerable question flagged", page.get_by_text("no answer found").count() >= 1)
    mine = items.filter(has_text="How many days does Northwind have to pay an invoice?").first      # the question asked earlier in THIS run
    mine.locator("summary").click()
    mine.get_by_role("button", name="Ask again").click()
    check("Ask again switches tab and fills the question", page.get_by_label("Your question").input_value() == "How many days does Northwind have to pay an invoice?")
    page.screenshot(path=f"{a.shots}/7_history.png", full_page=True)

    # ---- cleanup
    tab("Documents")
    for name in ("vendor_agreement_2025.pdf", "vendor_agreement_2026.docx"):
        page.once("dialog", lambda dlg: dlg.accept())
        page.get_by_role("button", name=f"Delete {name}").click()
    expect(page.get_by_text("No documents yet.")).to_be_visible()
    unexpected = [c for c in console if "401" not in c]
    check(f"no console errors/warnings ({len(unexpected)})", not unexpected)
    for c in unexpected: print("   console:", c[:200])
    check(f"no failed network requests ({len(failed_requests)})", not failed_requests)
    for u in failed_requests: print("   failed:", u)
    browser.close()

print(f"\n{len(ok)} passed, {len(bad)} failed")
sys.exit(1 if bad else 0)
