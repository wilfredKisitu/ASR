"""Parse generated BiCodec token IDs."""

import re


def extract_codec_ids(decoded: str) -> tuple[list[int], list[int]]:
    semantic = [int(token) for token in re.findall(r"<\|bicodec_semantic_(\d+)\|>", decoded)]
    global_ids = [int(token) for token in re.findall(r"<\|bicodec_global_(\d+)\|>", decoded)]
    return semantic, global_ids
