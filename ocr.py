"""
ocr.py
PaddleOCR reading + CER, copied from the project notebook.
paddleocr is imported lazily so the app still runs if it is not installed.
"""
import numpy as np
import cv2


def load_reader():
    from paddleocr import PaddleOCR
    return PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_mkldnn=False,
        device="cpu"
    )


def preprocess_for_ocr(image):
    image = np.asarray(image)
    # Ensure uint8 format
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    # Convert grayscale to BGR
    if len(image.shape) == 2:
        image = cv2.cvtColor(
            image,
            cv2.COLOR_GRAY2BGR
        )
    return np.ascontiguousarray(image)


def perform_ocr(reader, image):
    image = preprocess_for_ocr(image)
    results = reader.predict(image)
    recognized_text = ""
    confidence = 0.0
    for result in results:
        result_data = result.json["res"]
        texts = result_data.get("rec_texts", [])
        scores = result_data.get("rec_scores", [])
        recognized_text = "".join(texts)
        if len(scores) > 0:
            confidence = float(np.mean(scores))
    return recognized_text, confidence


def calculate_cer(ground_truth, prediction):
    m = len(ground_truth)
    n = len(prediction)
    dp = np.zeros((m + 1, n + 1), dtype=int)
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = (
                0 if ground_truth[i - 1] == prediction[j - 1]
                else 1
            )
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost
            )
    return dp[m][n] / m if m > 0 else 0
