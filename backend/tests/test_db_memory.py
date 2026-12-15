from app.db.memory import InMemoryHistoryStore
from app.db.ports import HistoryEntry


def make_entry():
    return HistoryEntry(
        question="What is the revenue?",
        answer="Revenue is 100.",
        found=True,
        mode="extractive",
        citations=[
            {"document_name": "report.pdf", "page": 1, "metadata": {"label": "A"}}
        ],
        caveats=["Initial caveat"],
    )


def test_history_add_stores_independent_nested_copy():
    store = InMemoryHistoryStore()
    entry = make_entry()

    store.add("workspace-1", entry)

    entry.citations[0]["metadata"]["label"] = "Changed"
    entry.caveats.append("Changed caveat")

    (stored,) = store.list("workspace-1")

    assert stored.citations[0]["metadata"]["label"] == "A"
    assert stored.caveats == ["Initial caveat"]


def test_history_list_returns_independent_nested_copy():
    store = InMemoryHistoryStore()
    store.add("workspace-1", make_entry())

    (first,) = store.list("workspace-1")
    first.citations[0]["metadata"]["label"] = "Changed"
    first.caveats.append("Changed caveat")

    (second,) = store.list("workspace-1")

    assert second.citations[0]["metadata"]["label"] == "A"
    assert second.caveats == ["Initial caveat"]
