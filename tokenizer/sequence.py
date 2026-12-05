from .gpt_sovits_tokenizer.text import SYMBOL_TO_ID


def format_phone_ids(phones: list[int], *, add_special_tokens: bool = True) -> list[int]:
    ids = [SYMBOL_TO_ID["blank"]] * (2 * len(phones) - 1)
    ids[::2] = phones
    if add_special_tokens:
        return [SYMBOL_TO_ID["sop"], *ids, SYMBOL_TO_ID["eop"]]
    return ids
