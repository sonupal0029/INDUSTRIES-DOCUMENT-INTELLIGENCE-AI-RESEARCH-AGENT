"""Document type classification: TF-IDF features + logistic regression (scikit-learn).

IMPORTANT: the built-in training set is a tiny, synthetic bootstrap corpus so the project
works on day one. Its confidence numbers are model probabilities, NOT measured accuracy.
Phase 14 measures accuracy on labelled documents; train on real labelled data for production.
"""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from app.extraction.schemas import Classification

SEED_CORPUS: dict[str, list[str]] = {
    "invoice": [
        "Invoice number INV-1001 bill to customer invoice date due date subtotal tax total amount due",
        "Tax invoice vendor remit to quantity unit price line total balance due purchase order payment status",
        "Invoice no date of issue description qty rate amount GST total payable bank details",
        "Billing invoice net 30 subtotal sales tax grand total please pay by due date",
    ],
    "contract": [
        "This Agreement is made between the parties effective date term termination renewal obligations",
        "Master services agreement payment terms governing law confidentiality either party may terminate with written notice",
        "The Supplier shall deliver the services; the Customer shall pay invoices within days; the agreement renews automatically",
        "Contract term expires liability indemnification warranties effective date signatures of both parties",
    ],
    "financial_report": [
        "Annual report revenue net income operating expenses balance sheet cash flow fiscal year earnings per share",
        "Quarterly financial results total assets liabilities shareholders equity EBITDA margin year over year",
        "Income statement revenue cost of goods sold gross profit operating income audited consolidated",
        "Financial statements depreciation dividends retained earnings auditors report",
    ],
    "research_paper": [
        "Abstract we propose a method experiments results dataset baseline references introduction conclusion",
        "In this paper we study the problem and evaluate our approach related work methodology findings",
        "Keywords hypothesis experimental setup statistical significance figure table bibliography",
        "We present a novel model trained on benchmark datasets and report accuracy and ablation studies",
    ],
    "business_proposal": [
        "Proposal executive summary scope of work deliverables timeline pricing proposed solution",
        "We are pleased to submit this proposal outlining our approach project plan and investment",
        "Statement of work project phases milestones budget estimate why choose us next steps",
        "Business case value proposition proposed engagement fees and timeline",
    ],
    "policy": [
        "Company policy purpose scope employees must comply procedures violations disciplinary action",
        "This policy applies to all staff responsibilities compliance review date approved by",
        "Leave policy employees receive days of paid leave requests must be approved by the manager",
        "Code of conduct acceptable use information security policy employees are required to follow",
    ],
    "technical_documentation": [
        "API reference endpoint request response parameters installation configuration example code",
        "Technical documentation architecture components deployment troubleshooting version requirements",
        "User guide setup instructions command line options configuration file system requirements",
        "Developer manual function returns arguments module class interface integration",
    ],
    "legal_document": [
        "Court order plaintiff defendant hereby ordered pursuant to statute section jurisdiction",
        "Legal notice whereas the undersigned affidavit witness sworn declaration attorney",
        "Terms and conditions disclaimer limitation of liability applicable law dispute resolution arbitration",
        "Regulation compliance legal opinion counsel statute clause litigation",
    ],
}


class DocumentClassifier:
    def __init__(self, min_confidence: float = 0.45):
        self.min_confidence = min_confidence
        texts = [t for docs in SEED_CORPUS.values() for t in docs]
        labels = [label for label, docs in SEED_CORPUS.items() for _ in docs]
        self._model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english"),
            LogisticRegression(max_iter=2000, C=20.0),
        )
        self._model.fit(texts, labels)

    def predict(self, text: str) -> Classification:
        sample = text[:8000]
        if not sample.strip():
            return Classification(label="other", confidence=0.0, scores={})
        probs = dict(zip(self._model.classes_, self._model.predict_proba([sample])[0]))
        label = max(probs, key=probs.get)
        confidence = float(probs[label])
        if confidence < self.min_confidence:
            label = "other"
        return Classification(label=label, confidence=round(confidence, 4),
                              scores={k: round(float(v), 4) for k, v in sorted(probs.items(), key=lambda kv: -kv[1])})
