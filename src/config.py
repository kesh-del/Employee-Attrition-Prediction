from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

DATA_PATH = DATA_DIR / "WA_Fn-UseC_-HR-Employee-Attrition.csv"

TARGET_COLUMN = "Attrition"
RANDOM_STATE = 42
TEST_SIZE = 0.2

OUTPUT_DIR.mkdir(exist_ok=True)
