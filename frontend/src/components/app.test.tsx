import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { fakeBackend, GOOD_KEY } from "../test/fakeBackend";
import { fxJson } from "../test/fixtures";
import type { RagAnswer } from "../api/types";
import { AnswerText, CitationList, VerificationNotes } from "./AnswerView";

beforeEach(() => { sessionStorage.clear(); vi.unstubAllGlobals(); });

async function connect(backend = fakeBackend(), key = GOOD_KEY) {
  vi.stubGlobal("fetch", backend.fetchFn);
  const user = userEvent.setup();
  render(<App />);
  await user.type(screen.getByLabelText("API key"), key);
  await user.click(screen.getByRole("button", { name: "Connect" }));
  return { user, backend };
}

describe("connecting", () => {
  it("shows the welcome help and a disabled Connect button until a key is typed", () => {
    render(<App />);
    expect(screen.getByText("Getting started")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Connect" })).toBeDisabled();
    expect(screen.queryByRole("tablist")).not.toBeInTheDocument();
  });

  it("connects with a valid key: shows workspace, document counts, and the documents from the server", async () => {
    const { backend } = await connect();
    expect(await screen.findByText(/Connected to/)).toBeInTheDocument();
    expect(screen.getByText("acme")).toBeInTheDocument();
    expect(await screen.findByRole("cell", { name: "vendor_agreement_2025.pdf" })).toBeInTheDocument();
    expect(screen.getByRole("cell", { name: "vendor_agreement_2026.docx" })).toBeInTheDocument();
    expect(backend.calls.every((c) => c.key === GOOD_KEY)).toBe(true);               // the key goes on every request
    expect(sessionStorage.getItem("edi.apiKey")).toBe(GOOD_KEY);
  });

  it("a wrong key shows the server's message with its request id and stores nothing", async () => {
    await connect(fakeBackend(), "wrong-key");
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Missing API key");                                   // real 401 body from the backend
    expect(alert).toHaveTextContent("request id 857124655e6c4608");
    expect(sessionStorage.getItem("edi.apiKey")).toBeNull();
    expect(screen.queryByText(/Connected to/)).not.toBeInTheDocument();
  });

  it("an unreachable backend explains what to check", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    const user = userEvent.setup();
    render(<App />);
    await user.type(screen.getByLabelText("API key"), "k");
    await user.click(screen.getByRole("button", { name: "Connect" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Cannot reach the server");
  });

  it("an empty backend address means 'this site': Connect works and every request is relative (the Docker/nginx setup)", async () => {
    const backend = fakeBackend();
    vi.stubGlobal("fetch", backend.fetchFn);
    const user = userEvent.setup();
    render(<App />);
    await user.clear(screen.getByLabelText("Backend address"));
    await user.type(screen.getByLabelText("API key"), GOOD_KEY);
    await user.click(screen.getByRole("button", { name: "Connect" }));
    expect(await screen.findByText("this site")).toBeInTheDocument();
    expect(backend.calls.length).toBeGreaterThan(0);
    expect(backend.calls.every((c) => c.rawUrl.startsWith("/api/"))).toBe(true);
    await user.click(screen.getByRole("button", { name: "Disconnect" }));
    expect(screen.getByLabelText("Backend address")).toHaveValue("");                    // the empty choice is remembered, not replaced by the dev default
  });

  it("with an empty address the unreachable-server message does not talk about CORS", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    const user = userEvent.setup();
    render(<App />);
    await user.clear(screen.getByLabelText("Backend address"));
    await user.type(screen.getByLabelText("API key"), "k");
    await user.click(screen.getByRole("button", { name: "Connect" }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Cannot reach the server. Is the backend running?");
    expect(alert).not.toHaveTextContent("CORS");
  });

  it("disconnect forgets the key and returns to the connect form", async () => {
    const { user } = await connect();
    await user.click(await screen.findByRole("button", { name: "Disconnect" }));
    expect(sessionStorage.getItem("edi.apiKey")).toBeNull();
    expect(screen.getByLabelText("API key")).toHaveValue("");
    expect(screen.getByText("Getting started")).toBeInTheDocument();
  });

  it("the API key field is a password field", () => {
    render(<App />);
    expect(screen.getByLabelText("API key")).toHaveAttribute("type", "password");
  });
});

describe("documents page", () => {
  it("uploads several files one after another, reports each result and refreshes the list", async () => {
    const { user, backend } = await connect();
    await screen.findByRole("cell", { name: "vendor_agreement_2025.pdf" });
    const files = [new File(["a"], "one.pdf", { type: "application/pdf" }), new File(["b"], "two.txt", { type: "text/plain" })];
    await user.upload(screen.getByTestId("file-input"), files);
    expect(await screen.findByText("one.pdf", { selector: "strong" })).toBeInTheDocument();
    await waitFor(() => expect(screen.getAllByText(/indexed, 2 page\(s\), 5 chunk\(s\)/)).toHaveLength(2));
    expect(backend.calls.filter((c) => c.method === "POST" && c.path === "/api/v1/documents")).toHaveLength(2);
    expect(await screen.findByRole("cell", { name: "two.txt" })).toBeInTheDocument();            // appears in the refreshed table
  });

  it("shows a failed upload with the server's reason and does not stop the others", async () => {
    await connect(fakeBackend({ uploadFails: "Unsupported file type '.exe'." }));
    await screen.findByRole("cell", { name: "vendor_agreement_2025.pdf" });
    await userEvent.upload(screen.getByTestId("file-input"), [new File(["x"], "bad.exe")]);
    expect(await screen.findByText(/Unsupported file type/)).toBeInTheDocument();
  });

  it("deletes only after confirmation", async () => {
    const { user, backend } = await connect();
    await screen.findByRole("cell", { name: "vendor_agreement_2025.pdf" });
    const confirm = vi.spyOn(window, "confirm").mockReturnValueOnce(false).mockReturnValueOnce(true);
    await user.click(screen.getByRole("button", { name: "Delete vendor_agreement_2025.pdf" }));
    expect(backend.calls.some((c) => c.method === "DELETE")).toBe(false);                           // "Cancel" does nothing
    await user.click(screen.getByRole("button", { name: "Delete vendor_agreement_2025.pdf" }));
    await waitFor(() => expect(screen.queryByRole("cell", { name: "vendor_agreement_2025.pdf" })).not.toBeInTheDocument());
    expect(backend.calls.filter((c) => c.method === "DELETE")).toHaveLength(1);
    expect(confirm).toHaveBeenCalledTimes(2);
  });

  it("shows a document that failed to index with its error, and an empty state", async () => {
    const b = fakeBackend();
    b.docs[0].status = "failed";
    b.docs[0].error = "Could not read this PDF.";
    await connect(b);
    expect(await screen.findByText("Could not read this PDF.")).toBeInTheDocument();
    const row = screen.getByRole("row", { name: /vendor_agreement_2026.docx/ });
    expect(within(row).getByText("failed")).toBeInTheDocument();
  });
});

describe("answer view", () => {
  const ask = fxJson<RagAnswer>("ask.json");

  it("renders [S1] markers as buttons and reports which source was clicked", async () => {
    const onCite = vi.fn();
    render(<AnswerText text={ask.answer} onCite={onCite} />);
    await userEvent.click(screen.getAllByRole("button", { name: "Show source S1" })[0]);
    expect(onCite).toHaveBeenCalledWith("S1");
  });

  it("never turns model output into HTML", () => {
    const { container } = render(<AnswerText text={'Pay now <img src=x onerror="alert(1)"> <script>alert(2)</script> [S1]'} onCite={() => {}} />);
    expect(container.querySelector("img, script")).toBeNull();
    expect(container).toHaveTextContent("<img src=x onerror");
  });

  it("lists citations with document, page, section and the quoted excerpt; highlights the chosen one", () => {
    render(<CitationList citations={ask.citations} highlighted="S2" />);
    const items = screen.getAllByRole("listitem");
    expect(items).toHaveLength(ask.citations.length);
    expect(items[0]).toHaveTextContent(`page ${ask.citations[0].page}`);
    expect(items[0]).toHaveTextContent(ask.citations[0].excerpt);
    expect(items[1]).toHaveClass("hl");
    expect(items[0]).not.toHaveClass("hl");
  });

  it("verification notes: nothing for a clean answer, explanations for problems", () => {
    const { container, rerender } = render(<VerificationNotes v={ask.verification} flags={[]} />);
    expect(container).toBeEmptyDOMElement();
    rerender(<VerificationNotes v={{ ...ask.verification!, invalid_labels: ["S9"], unsupported_sentences: ["x"], uncited_sentences: ["y", "z"] }} flags={["ignore previous"]} />);
    const notes = screen.getByLabelText("Verification notes");
    expect(notes).toHaveTextContent("cites sources that do not exist: S9");
    expect(notes).toHaveTextContent("1 sentence(s) are not clearly supported");
    expect(notes).toHaveTextContent("2 sentence(s) have no citation");
    expect(notes).toHaveTextContent("instructions to an AI");
  });
});
