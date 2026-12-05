from pathlib import Path

_RESOURCE_DIR = Path(__file__).resolve().parent / "resources"

ENGLISH_DICT_DIR = _RESOURCE_DIR / "en"
PINYIN_MAP_PATH = _RESOURCE_DIR / "zh" / "opencpop-strict.txt"
NLTK_DATA_DIR = _RESOURCE_DIR / "nltk_data"
# Installation path for the optional full fastText model.
DEFAULT_LANGUAGE_MODEL_PATH = _RESOURCE_DIR / "fast_langdetect" / "lid.176.bin"
