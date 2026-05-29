import numpy as np
import pandas as pd
import unstructured_pytesseract
from PIL import Image
from unstructured_inference.inference.elements import TextRegion

from unstructured.partition.pdf_image import ocr
from unstructured.partition.utils.constants import (
    OCR_AGENT_CUSTOM,
    Source,
)
from unstructured.partition.utils.ocr_models.custom_ocr import OCRAgentCustom

MOCK_OCR_DF = pd.DataFrame(
    {
        "left": [10, 20, 30, 0],
        "top": [5, 15, 25, 0],
        "width": [15, 25, 35, 0],
        "height": [10, 20, 30, 0],
        "text": ["Hello", "World", "!", ""],
    },
)


def test_custom_ocr_agent_get_layout_from_image(monkeypatch):
    monkeypatch.setattr(
        unstructured_pytesseract,
        "image_to_data",
        lambda *args, **kwargs: MOCK_OCR_DF,
    )

    image = Image.new("RGB", (100, 100))
    ocr_agent = OCRAgentCustom()
    ocr_layout = ocr_agent.get_layout_from_image(image, ocr_languages="eng")

    expected_layout = [
        TextRegion.from_coords(10, 5, 25, 15, "Hello", source=Source.OCR_CUSTOM),
        TextRegion.from_coords(20, 15, 45, 35, "World", source=Source.OCR_CUSTOM),
        TextRegion.from_coords(30, 25, 65, 55, "!", source=Source.OCR_CUSTOM),
    ]
    assert ocr_layout == expected_layout


def test_custom_ocr_agent_get_text_from_image(monkeypatch):
    monkeypatch.setattr(
        unstructured_pytesseract,
        "image_to_string",
        lambda *args, **kwargs: "Hello World",
    )

    image = Image.new("RGB", (100, 100))
    ocr_agent = OCRAgentCustom()
    text = ocr_agent.get_text_from_image(image, ocr_languages="eng")
    assert text == "Hello World"


def test_custom_ocr_agent_is_text_sorted():
    ocr_agent = OCRAgentCustom()
    assert ocr_agent.is_text_sorted() is True


def test_custom_ocr_agent_preprocess_image_rgb():
    image = Image.new("RGB", (100, 100), color=(128, 128, 128))
    result = OCRAgentCustom._preprocess_image(image)
    assert isinstance(result, np.ndarray)
    assert len(result.shape) == 2


def test_custom_ocr_agent_preprocess_image_grayscale():
    image = Image.new("L", (100, 100), color=128)
    result = OCRAgentCustom._preprocess_image(image)
    assert isinstance(result, np.ndarray)
    assert len(result.shape) == 2


def test_custom_ocr_agent_get_layout_elements_from_image(monkeypatch):
    monkeypatch.setattr(
        unstructured_pytesseract,
        "image_to_data",
        lambda *args, **kwargs: MOCK_OCR_DF,
    )
    monkeypatch.setattr(
        unstructured_pytesseract,
        "image_to_string",
        lambda *args, **kwargs: "Hello World\n\n!",
    )

    image = Image.new("RGB", (100, 100))
    ocr_agent = OCRAgentCustom()
    elements = ocr_agent.get_layout_elements_from_image(image, ocr_languages="eng")
    assert len(elements) > 0
    texts = [el.text for el in elements]
    assert any("Hello" in t for t in texts)


def test_custom_ocr_agent_via_env_variable(monkeypatch):
    monkeypatch.setenv("OCR_AGENT", OCR_AGENT_CUSTOM)
    ocr_agent = ocr.get_ocr_agent()
    assert isinstance(ocr_agent, OCRAgentCustom)


def test_custom_ocr_agent_parse_data_empty():
    df = pd.DataFrame(
        {"left": [], "top": [], "width": [], "height": [], "text": []},
    )
    result = OCRAgentCustom._parse_data(df)
    assert result == []


def test_custom_ocr_agent_source_value():
    assert Source.OCR_CUSTOM.value == "ocr_custom"
