import logging
import os

from dotenv import load_dotenv

load_dotenv()

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("used_book_grading")

# API Keys
GEMINI_API_KEY = os.getenv("GENAI_API_KEY")
ALADIN_API_KEY = os.getenv("ALADIN_API_KEY")

# Gemini
GEMINI_MODEL = "gemini-2.0-flash"

# Aladin
ALADIN_BASE_URL = "http://www.aladin.co.kr/ttb/api/ItemLookUp.aspx"
ALADIN_NAMESPACE = {"ns": "http://www.aladin.co.kr/ttb/apiguide.aspx"}
ALADIN_BOOK_FIELDS = [
    "title", "author", "pubDate", "description", "isbn", "isbn13",
    "priceSales", "priceStandard", "publisher", "cover",
    "salesPoint", "customerReviewRank",
]

# Timeouts
API_TIMEOUT = 10

# YOLO
YOLO_MODEL_PATH = "yolov8n.pt"
YOLO_CONFIDENCE_THRESHOLD = 0.25

# Quality grades
QUALITY_GRADES = ["최상", "상", "중", "매입불가"]
