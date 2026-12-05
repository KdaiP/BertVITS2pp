from ..resource_paths import NLTK_DATA_DIR


def use_bundled_nltk_data() -> None:
    from nltk import data

    path = str(NLTK_DATA_DIR)
    if path not in data.path:
        data.path.insert(0, path)
