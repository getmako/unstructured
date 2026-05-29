from typing import List

import cv2
import numpy as np
import unstructured_pytesseract
from PIL import Image as PILImage
from unstructured_inference.inference.elements import TextRegion
from unstructured_inference.inference.layoutelement import (
    LayoutElement,
)
from unstructured_pytesseract import Output

from unstructured.logger import logger
from unstructured.partition.pdf_image.ocr import get_elements_from_ocr_regions
from unstructured.partition.utils.constants import Source
from unstructured.partition.utils.ocr_models.ocr_interface import OCRAgent


class OCRAgentCustom(OCRAgent):
    """Custom OCR agent with enhanced image preprocessing for improved text extraction.

    Applies grayscale conversion, adaptive thresholding, and morphological noise removal
    before running tesseract OCR. This pipeline improves accuracy on scanned documents,
    low-contrast images, and noisy backgrounds compared to the default tesseract agent.
    """

    def load_agent(self):
        pass

    def is_text_sorted(self):
        return True

    def get_text_from_image(self, image: PILImage, ocr_languages: str = "eng") -> str:
        preprocessed = self._preprocess_image(image)
        return unstructured_pytesseract.image_to_string(
            preprocessed,
            lang=ocr_languages,
        )

    def get_layout_from_image(
        self, image: PILImage, ocr_languages: str = "eng"
    ) -> List[TextRegion]:
        logger.info("Processing entire page OCR with custom agent...")
        preprocessed = self._preprocess_image(image)
        ocr_df = unstructured_pytesseract.image_to_data(
            preprocessed,
            lang=ocr_languages,
            output_type=Output.DATAFRAME,
        )
        ocr_df = ocr_df.dropna()
        return self._parse_data(ocr_df)

    def get_layout_elements_from_image(
        self, image: PILImage, ocr_languages: str = "eng"
    ) -> List[LayoutElement]:
        ocr_regions = self.get_layout_from_image(image, ocr_languages=ocr_languages)
        ocr_text = self.get_text_from_image(image, ocr_languages=ocr_languages)
        return get_elements_from_ocr_regions(
            ocr_regions=ocr_regions,
            ocr_text=ocr_text,
            group_by_ocr_text=True,
        )

    @staticmethod
    def _preprocess_image(image: PILImage) -> np.ndarray:
        """Apply grayscale conversion, adaptive thresholding, and morphological denoising."""
        img_array = np.array(image)
        if len(img_array.shape) == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_array

        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        kernel = np.ones((1, 1), np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        return cleaned

    @staticmethod
    def _parse_data(ocr_data, zoom: float = 1) -> List[TextRegion]:
        if zoom <= 0:
            zoom = 1

        text_regions = []
        for row in ocr_data.itertuples():
            text = row.text
            if not text:
                continue
            cleaned_text = str(text) if not isinstance(text, str) else text.strip()
            if cleaned_text:
                x1 = row.left / zoom
                y1 = row.top / zoom
                x2 = (row.left + row.width) / zoom
                y2 = (row.top + row.height) / zoom
                text_region = TextRegion.from_coords(
                    x1, y1, x2, y2, text=cleaned_text, source=Source.OCR_CUSTOM
                )
                text_regions.append(text_region)

        return text_regions
