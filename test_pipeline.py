"""
Unit tests for retriever and validator components.
Run with: pytest tests/ -v
"""

import pytest
from unittest.mock import MagicMock, patch
from src.validator import OutputValidator
from src.retriever import DocumentRetriever


# ------------------------------------------------------------------ #
# OutputValidator tests
# ------------------------------------------------------------------ #


class TestOutputValidator:
    def setup_method(self):
        self.validator = OutputValidator()

    def test_validate_claim_with_supporting_evidence(self):
        claim = "The company reported strong revenue growth in Q3."
        chunks = [
            {
                "id": "abc123",
                "source": "report.txt",
                "text": "The company reported strong revenue growth in Q3 2024, up 18% YoY.",
            }
        ]
        result = self.validator.validate_claim(claim, chunks)
        assert result["valid"] is True
        assert result["support_score"] > 0.25

    def test_validate_claim_with_no_evidence(self):
        result = self.validator.validate_claim("Revenue grew 50%.", [])
        assert result["valid"] is False
        assert result["support_score"] == 0.0

    def test_validate_claim_insufficient_overlap(self):
        claim = "Quantum computing will replace classical hardware by 2030."
        chunks = [{"id": "x1", "source": "doc.txt", "text": "The weather was sunny today."}]
        result = self.validator.validate_claim(claim, chunks)
        assert result["valid"] is False

    def test_score_answer_grounded(self):
        answer = "Revenue grew due to strong product demand and market expansion."
        chunks = [
            {
                "id": "c1",
                "source": "doc.txt",
                "text": "Revenue grew significantly due to strong product demand and expansion into new markets.",
            }
        ]
        score = self.validator.score_answer(answer, chunks)
        assert 0.0 <= score <= 1.0
        assert score > 0.2

    def test_score_answer_empty(self):
        assert self.validator.score_answer("", []) == 0.0

    def test_normalize(self):
        result = OutputValidator._normalize("Hello, World! This is a TEST.")
        assert result == "hello  world  this is a test"

    def test_lexical_overlap_identical(self):
        score = OutputValidator._lexical_overlap("the cat sat on the mat", "the cat sat on the mat")
        assert score == 1.0

    def test_lexical_overlap_disjoint(self):
        score = OutputValidator._lexical_overlap("apple orange banana", "car truck bus")
        assert score == 0.0


# ------------------------------------------------------------------ #
# DocumentRetriever tests (mocked embeddings)
# ------------------------------------------------------------------ #


class TestDocumentRetriever:
    def setup_method(self):
        with patch("src.retriever.TextEmbeddingModel") as mock_model:
            mock_instance = MagicMock()
            mock_model.from_pretrained.return_value = mock_instance
            self.retriever = DocumentRetriever()
            self.mock_embedding_model = mock_instance

    def test_chunk_documents_basic(self):
        docs = [{"source": "test.txt", "text": " ".join(["word"] * 600)}]
        chunks = self.retriever._chunk_documents(docs)
        assert len(chunks) > 1
        assert all("id" in c and "text" in c and "source" in c for c in chunks)

    def test_chunk_documents_short(self):
        docs = [{"source": "short.txt", "text": "Short document."}]
        chunks = self.retriever._chunk_documents(docs)
        assert len(chunks) == 1

    def test_normalize(self):
        result = OutputValidator._normalize("  Hello   World  ")
        assert "hello" in result
        assert "world" in result

    def test_retrieve_empty_corpus(self):
        results = self.retriever.retrieve("test query")
        assert results == []
