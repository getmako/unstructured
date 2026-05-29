"""Integration test: verify the custom OCR agent can process a real PDF via the pipeline."""

import os

import pytest

from unstructured.partition.utils.constants import OCR_AGENT_CUSTOM

EXAMPLE_DOCS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "..",
    "example-docs",
)


@pytest.mark.skipif(
    not os.path.exists(os.path.join(EXAMPLE_DOCS, "layout-parser-paper.pdf")),
    reason="sample PDF not available",
)
def test_custom_ocr_processes_pdf(monkeypatch):
    monkeypatch.setenv("OCR_AGENT", OCR_AGENT_CUSTOM)

    from unstructured.partition.pdf import partition_pdf

    elements = partition_pdf(
        filename=os.path.join(EXAMPLE_DOCS, "layout-parser-paper.pdf"),
        strategy="ocr_only",
        ocr_languages="eng",
    )
    assert len(elements) > 0
    full_text = " ".join(el.text for el in elements if el.text)
    assert len(full_text) > 0
    assert "LayoutParser" in full_text
