import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import * as format from "../lib/format";
import { fakeBackend, GOOD_KEY, type FakeOptions } from "../test/fakeBackend";
import { fxJson } from "../test/fixtures";
import type { CompareResult } from "../api/types";
import { ComparisonView } from "./ComparisonView";

vi.mock("../lib/format", async (orig) => ({ ...(await orig<typeof import("../lib/format")>()), saveBlob: vi.fn() }));

beforeEach(() => { sessionStorage.clear(); vi.unstubAllGlobals(); vi.mocked(format.saveBlob).mockClear(); });

async function open(opts: FakeOptions = {}, tab?: string) {
  const backend = fakeBackend(opts);
  vi.stubGlobal("fetch", backend.fetchFn);
  const user = userEvent.setup();
  render(<App />);
  await user.type(screen.getByLabelText("API key"), GOOD_KEY);
  await user.click(screen.getByRole("button", { name: "Connect" }));
  await screen.findByRole("cell", { name: "vendor_agreement_2025.pdf" });
  if (tab) await user.click(screen.getByRole("tab", { name: tab }));
  return { user, backend };
}
const idOf = (b: ReturnType<typeof fakeBackend>, filename: string) => b.docs.find((d) => d.filename === filename)!.document_id;
const historyItems = () => [...document.querySelectorAll<HTMLElement>(".history > li")];
const posts = (b: ReturnType<typeof fakeBackend>, path: string) => b.calls.filter((c) => c.method === "POST" && c.path === path);

describe("navigation", () => {
  it("has five tabs and keeps an answer when you switch away and back", async () => {
    const { user } = await open({}, "Ask");
    expect(screen.getAllByRole("tab").map((t) => t.textContent)).toEqual(["Documents", "Ask", "Compare", "Reports", "History"]);
    await user.type(screen.getByLabelText("Your question"), "How many days to pay an invoice?");
    await user.click(screen.getByRole("button", { name: "Ask" }));
    await screen.findByRole("list", { name: "Sources" });
    await user.click(screen.getByRole("tab", { name: "Documents" }));
    expect(screen.queryByRole("list", { name: "Sources" })).not.toBeInTheDocument();         // hidden...
    await user.click(screen.getByRole("tab", { name: "Ask" }));
    expect(screen.getByRole("list", { name: "Sources" })).toBeInTheDocument();               // ...but not lost
  });
});

describe("Ask: answer mode (streaming)", () => {
  it("streams, then shows the verified answer with clickable sources and their pages", async () => {
    const { user, backend } = await open({}, "Ask");
    await user.type(screen.getByLabelText("Your question"), "How many days to pay an invoice?");
    await user.click(screen.getByRole("button", { name: "Ask" }));
    expect(await screen.findByLabelText("Sources")).toBeInTheDocument();
    const call = posts(backend, "/api/v1/ask/stream")[0];
    expect(call.body).toEqual({ question: "How many days to pay an invoice?", document_ids: null });
    const ask = fxJson("ask.json");
    const sources = within(screen.getByLabelText("Sources")).getAllByRole("listitem");
    expect(sources).toHaveLength(ask.citations.length);
    expect(sources[0]).toHaveTextContent(`page ${ask.citations[0].page}`);
    expect(screen.getByText(/retrieval coverage 100%/)).toBeInTheDocument();
    await user.click(screen.getAllByRole("button", { name: "Show source S2" })[0]);
    expect(sources[1]).toHaveClass("hl");
    expect(sources[0]).not.toHaveClass("hl");
    expect(screen.getByRole("button", { name: "Ask" })).toBeEnabled();
  });

  it("restricts the search to the selected documents", async () => {
    const { user, backend } = await open({}, "Ask");
    await user.click(screen.getByRole("checkbox", { name: "vendor_agreement_2026.docx" }));
    await user.type(screen.getByLabelText("Your question"), "payment?");
    await user.click(screen.getByRole("button", { name: "Ask" }));
    await screen.findByLabelText("Sources");
    expect(posts(backend, "/api/v1/ask/stream")[0].body).toEqual({ question: "payment?", document_ids: [idOf(backend, "vendor_agreement_2026.docx")] });
  });

  it("says plainly when nothing was found, and shows no sources", async () => {
    const { user } = await open({ answer: "notfound" }, "Ask");
    await user.type(screen.getByLabelText("Your question"), "meaning of life on Mars");
    await user.click(screen.getByRole("button", { name: "Ask" }));
    expect(await screen.findByText(/do not contain enough evidence/)).toBeInTheDocument();
    expect(screen.getByText(/could not find this information/i)).toBeInTheDocument();
    expect(screen.queryByLabelText("Sources")).not.toBeInTheDocument();
  });

  it("Stop cancels a running answer cleanly (no error shown)", async () => {
    const { user } = await open({ hangStream: true }, "Ask");
    await user.type(screen.getByLabelText("Your question"), "anything");
    await user.click(screen.getByRole("button", { name: "Ask" }));
    expect(await screen.findByText(/Found 3 passage\(s\) · retrieval coverage 90%/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Stop" }));
    expect(await screen.findByText("Stopped.")).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Ask" })).toBeEnabled();
  });

  it("shows the server's reason for a 429 with a hint, and for a stream error event", async () => {
    const a = await open({ askHttpError: { status: 429, error: "RateLimitExceeded", detail: "Too many requests." } }, "Ask");
    await a.user.type(screen.getByLabelText("Your question"), "q");
    await a.user.click(screen.getByRole("button", { name: "Ask" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/Too many requests\..*too quickly/);
    expect(screen.getByRole("button", { name: "Ask" })).toBeEnabled();
  });

  it("shows a stream error event as an error", async () => {
    const { user } = await open({ streamError: "The model is unavailable." }, "Ask");
    await user.type(screen.getByLabelText("Your question"), "q");
    await user.click(screen.getByRole("button", { name: "Ask" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("The model is unavailable.");
  });

  it("cannot send an empty question, and Ctrl+Enter sends", async () => {
    const { user, backend } = await open({}, "Ask");
    expect(screen.getByRole("button", { name: "Ask" })).toBeDisabled();
    await user.type(screen.getByLabelText("Your question"), "   ");
    expect(screen.getByRole("button", { name: "Ask" })).toBeDisabled();
    await user.type(screen.getByLabelText("Your question"), "hello{Control>}{Enter}{/Control}");
    await screen.findByLabelText("Sources");
    expect(posts(backend, "/api/v1/ask/stream")).toHaveLength(1);
  });
});

describe("Ask: agent mode", () => {
  it("shows what the agent understood, its comparison, caveats and trace", async () => {
    const { user, backend } = await open({}, "Ask");
    await user.click(screen.getByRole("radio", { name: /Agent/ }));
    await user.type(screen.getByLabelText("Your question"), "Compare the two vendor agreements");
    await user.click(screen.getByRole("button", { name: "Ask" }));
    expect(await screen.findByText("compare", { selector: "strong" })).toBeInTheDocument();
    expect(posts(backend, "/api/v1/agent")).toHaveLength(1);
    expect(posts(backend, "/api/v1/ask/stream")).toHaveLength(0);
    expect(screen.getByText("Comparison details")).toBeInTheDocument();
    expect(screen.getByLabelText("Summary")).toBeInTheDocument();
    expect(screen.getByText(/How the agent got here \(2 steps\)/)).toBeInTheDocument();
  });
});

describe("Compare", () => {
  const fixture = fxJson<CompareResult>("compare.json");

  async function runCompare() {
    const ctx = await open({}, "Compare");
    const [a, b] = screen.getAllByRole("combobox");
    await ctx.user.selectOptions(a, "vendor_agreement_2025.pdf");
    await ctx.user.selectOptions(b, "vendor_agreement_2026.docx");
    await ctx.user.click(screen.getByRole("button", { name: "Compare" }));
    await screen.findByLabelText("Summary");
    return ctx;
  }

  it("sends the two ids and shows the recorded summary numbers, changes and key terms", async () => {
    const { backend } = await runCompare();
    expect(posts(backend, "/api/v1/compare")[0].body).toEqual({ document_a: idOf(backend, "vendor_agreement_2025.pdf"), document_b: idOf(backend, "vendor_agreement_2026.docx") });
    const items = within(screen.getByLabelText("Summary")).getAllByRole("listitem").map((li) => li.textContent);
    expect(items).toEqual([
      `${fixture.summary.modified} changed`, `${fixture.summary.removed} only in A`, `${fixture.summary.added} only in B`,
      `${fixture.summary.unchanged} unchanged`, `${fixture.summary.high_priority} high priority`,
    ]);
    expect(screen.getByText(fixture.changes[0].headline)).toBeInTheDocument();
    const key = screen.getByLabelText("Key term comparison");
    expect(within(key).getByText("effective date")).toBeInTheDocument();
    expect(within(key).getByText("2025-01-01")).toBeInTheDocument();
    expect(screen.getByText(fixture.warnings[0])).toBeInTheDocument();
  });

  it("shows word-level changes as deleted/inserted text", async () => {
    await runCompare();
    const dated = screen.getByText(fixture.changes[0].headline).closest("li")!;
    expect(dated.querySelector("del")).toHaveTextContent("2025");
    expect(dated.querySelector("ins")).toHaveTextContent("2026");
  });

  it("filters: high priority only, and by kind", async () => {
    const { user } = await runCompare();
    const total = fixture.changes.length;
    const high = fixture.changes.filter((c) => c.priority === "high").length;
    expect(screen.getByText(`${total} of ${total} shown`)).toBeInTheDocument();
    await user.click(screen.getByRole("checkbox", { name: "High priority only" }));
    expect(screen.getByText(`${high} of ${total} shown`)).toBeInTheDocument();
    await user.click(screen.getByRole("checkbox", { name: "High priority only" }));
    await user.selectOptions(screen.getByLabelText("Kind of change"), "removed");
    const removed = fixture.changes.filter((c) => c.kind === "removed").length;
    expect(screen.getByText(`${removed} of ${total} shown`)).toBeInTheDocument();
    await user.selectOptions(screen.getByLabelText("Kind of change"), "added");
    expect(screen.getByText("No changes match this filter.")).toBeInTheDocument();
  });

  it("will not compare a document with itself, and swap exchanges A and B", async () => {
    const { user } = await open({}, "Compare");
    const [a, b] = screen.getAllByRole("combobox") as HTMLSelectElement[];
    await user.selectOptions(a, "vendor_agreement_2025.pdf");
    await user.selectOptions(b, "vendor_agreement_2025.pdf");
    expect(screen.getByRole("button", { name: "Compare" })).toBeDisabled();
    expect(screen.getByText("Choose two different documents.")).toBeInTheDocument();
    await user.selectOptions(b, "vendor_agreement_2026.docx");
    await user.click(screen.getByRole("button", { name: "Swap A and B" }));
    expect((screen.getAllByRole("combobox")[0] as HTMLSelectElement).selectedOptions[0].textContent).toBe("vendor_agreement_2026.docx");
    expect((screen.getAllByRole("combobox")[1] as HTMLSelectElement).selectedOptions[0].textContent).toBe("vendor_agreement_2025.pdf");
  });
});

describe("ComparisonView filters with mixed priorities", () => {
  // In the recorded pair every change is "high", which cannot show that the filter works; so here the priorities are mixed on purpose.
  const mixed = (): CompareResult => {
    const r = fxJson<CompareResult>("compare.json");
    r.changes[0].priority = "medium"; r.changes[1].priority = "low"; r.changes[2].priority = "medium";
    return r;
  };

  it("'High priority only' really removes the medium and low ones", async () => {
    render(<ComparisonView result={mixed()} />);
    expect(screen.getByText("6 of 6 shown")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("checkbox", { name: "High priority only" }));
    expect(screen.getByText("3 of 6 shown")).toBeInTheDocument();
    expect(document.querySelectorAll(".change.high")).toHaveLength(3);
    expect(document.querySelectorAll(".change.medium, .change.low")).toHaveLength(0);
  });

  it("combines with the kind filter", async () => {
    render(<ComparisonView result={mixed()} />);
    await userEvent.click(screen.getByRole("checkbox", { name: "High priority only" }));
    await userEvent.selectOptions(screen.getByLabelText("Kind of change"), "modified");
    expect(screen.getByText("0 of 6 shown")).toBeInTheDocument();                      // the three modified ones are now medium/low
    expect(screen.getByText("No changes match this filter.")).toBeInTheDocument();
  });
});

describe("Reports", () => {
  it("builds a report, downloads it, keeps a saved copy and shows the server's warning", async () => {
    const { user, backend } = await open({}, "Reports");
    await user.click(screen.getByRole("checkbox", { name: "vendor_agreement_2025.pdf" }));
    await user.click(screen.getByRole("button", { name: "Create report" }));
    expect(await screen.findByRole("status")).toHaveTextContent(/Downloaded document-report\.pdf and saved it below/);
    expect(screen.getByRole("status")).toHaveTextContent("No Unicode font found");
    expect(posts(backend, "/api/v1/reports")[0].body).toEqual({ kind: "document", document_ids: [idOf(backend, "vendor_agreement_2025.pdf")], format: "pdf", save: true });
    expect(format.saveBlob).toHaveBeenCalledTimes(1);
    expect(vi.mocked(format.saveBlob).mock.calls[0][1]).toBe("document-report.pdf");
    expect(await screen.findByText("New document report")).toBeInTheDocument();                 // appears in the saved list
  });

  it("can skip saving: no id comes back and the list does not grow", async () => {
    const { user, backend } = await open({}, "Reports");
    const before = backend.reports.length;
    await user.click(screen.getByRole("checkbox", { name: "vendor_agreement_2025.pdf" }));
    await user.click(screen.getByRole("checkbox", { name: /Keep a copy/ }));
    await user.selectOptions(screen.getByLabelText("Format"), "md");
    await user.click(screen.getByRole("button", { name: "Create report" }));
    expect(await screen.findByRole("status")).toHaveTextContent("Downloaded document-report.md.");
    expect(posts(backend, "/api/v1/reports")[0].body).toMatchObject({ format: "md", save: false });
    expect(backend.reports).toHaveLength(before);
  });

  it("a comparison report needs two different documents", async () => {
    const { user, backend } = await open({}, "Reports");
    await user.click(screen.getByRole("radio", { name: /Comparison report/ }));
    expect(screen.getByRole("button", { name: "Create report" })).toBeDisabled();
    const [a, b] = screen.getAllByRole("combobox").filter((c) => (c as HTMLSelectElement).options[0]?.textContent === "Choose a document…");
    await user.selectOptions(a, "vendor_agreement_2025.pdf");
    expect(screen.getByRole("button", { name: "Create report" })).toBeDisabled();
    await user.selectOptions(b, "vendor_agreement_2025.pdf");
    expect(screen.getByRole("button", { name: "Create report" })).toBeDisabled();           // same document twice
    await user.selectOptions(b, "vendor_agreement_2026.docx");
    await user.click(screen.getByRole("button", { name: "Create report" }));
    await screen.findByRole("status");
    expect(posts(backend, "/api/v1/reports")[0].body).toMatchObject({ kind: "comparison", document_ids: [idOf(backend, "vendor_agreement_2025.pdf"), idOf(backend, "vendor_agreement_2026.docx")] });
  });

  it("lists saved reports from the server, re-downloads one in another format, and deletes after confirmation", async () => {
    const { user, backend } = await open({}, "Reports");
    const saved = fxJson<{ report_id: string; title: string }[]>("reports.json");
    expect(await screen.findByText(saved[0].title)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: `Download ${saved[0].title} as Web page (HTML)` }));
    await waitFor(() => expect(format.saveBlob).toHaveBeenCalled());
    const get = backend.calls.find((c) => c.method === "GET" && c.path === `/api/v1/reports/${saved[0].report_id}`)!;
    expect(get.query).toBe("?format=html");
    expect(vi.mocked(format.saveBlob).mock.calls[0][1]).toBe("saved.html");

    const confirm = vi.spyOn(window, "confirm").mockReturnValueOnce(false).mockReturnValueOnce(true);
    await user.click(screen.getByRole("button", { name: `Delete ${saved[0].title}` }));
    expect(backend.calls.some((c) => c.method === "DELETE" && c.path.startsWith("/api/v1/reports/"))).toBe(false);
    await user.click(screen.getByRole("button", { name: `Delete ${saved[0].title}` }));
    await waitFor(() => expect(screen.queryByText(saved[0].title)).not.toBeInTheDocument());
    expect(confirm).toHaveBeenCalledTimes(2);
  });
});

describe("History", () => {
  it("lists questions newest first, marks unanswered ones and shows the stored answer with sources", async () => {
    const { user } = await open({}, "History");
    await waitFor(() => expect(historyItems().length).toBeGreaterThan(0));
    const items = historyItems();
    const hist = fxJson<{ question: string; found: boolean }[]>("history.json");
    expect(items.map((li) => li.querySelector("strong")?.textContent)).toEqual(hist.map((h) => h.question));
    expect(within(items[0]).getByText("no answer found")).toBeInTheDocument();
    expect(within(items[2]).queryByText("no answer found")).not.toBeInTheDocument();
    await user.click(items[2].querySelector("summary")!);
    expect(within(items[2]).getByLabelText("Sources")).toBeInTheDocument();
  });

  it("Ask again moves to the Ask tab with the question filled in", async () => {
    const { user } = await open({}, "History");
    await waitFor(() => expect(historyItems().length).toBeGreaterThan(0));
    const items = historyItems();
    await user.click(items[2].querySelector("summary")!);
    await user.click(within(items[2]).getByRole("button", { name: "Ask again" }));
    expect(screen.getByRole("tab", { name: "Ask" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByLabelText("Your question")).toHaveValue("How many days to pay an invoice?");
  });

  it("clears only after confirmation", async () => {
    const { user, backend } = await open({}, "History");
    await waitFor(() => expect(historyItems().length).toBeGreaterThan(0));
    vi.spyOn(window, "confirm").mockReturnValueOnce(false).mockReturnValueOnce(true);
    await user.click(screen.getByRole("button", { name: "Clear history" }));
    expect(backend.calls.some((c) => c.method === "DELETE" && c.path === "/api/v1/history")).toBe(false);
    await user.click(screen.getByRole("button", { name: "Clear history" }));
    expect(await screen.findByText("No questions asked yet.")).toBeInTheDocument();
    expect(backend.history).toHaveLength(0);
  });

  it("loads more pages without repeating entries", async () => {
    const { user, backend } = await open({ historyCount: 45 }, "History");
    await waitFor(() => expect(historyItems()).toHaveLength(20));
    await user.click(screen.getByRole("button", { name: "Load more" }));
    await waitFor(() => expect(historyItems()).toHaveLength(40));
    await user.click(screen.getByRole("button", { name: "Load more" }));
    await waitFor(() => expect(historyItems()).toHaveLength(45));
    expect(screen.queryByRole("button", { name: "Load more" })).not.toBeInTheDocument();
    const offsets = backend.calls.filter((c) => c.path === "/api/v1/history" && c.method === "GET").map((c) => c.query);
    expect(offsets).toEqual(["?limit=20&offset=0", "?limit=20&offset=20", "?limit=20&offset=40"]);
    expect(new Set(historyItems().map((li) => li.querySelector("strong")?.textContent)).size).toBe(45);
  });

  it("reloads when the tab is opened again (sees questions asked in between)", async () => {
    const { user, backend } = await open({}, "History");
    await waitFor(() => expect(historyItems().length).toBeGreaterThan(0));
    await user.click(screen.getByRole("tab", { name: "Documents" }));
    await user.click(screen.getByRole("tab", { name: "History" }));
    await waitFor(() => expect(backend.calls.filter((c) => c.path === "/api/v1/history" && c.method === "GET").length).toBe(2));
  });
});
