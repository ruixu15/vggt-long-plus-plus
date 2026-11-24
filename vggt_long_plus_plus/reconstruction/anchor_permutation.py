from __future__ import annotations


def anchor_permutation(
    frame_ids: list[int], anchor_frame_id: int
) -> tuple[list[int], list[int]]:
    anchor_index = frame_ids.index(anchor_frame_id)
    forward = [anchor_index] + [i for i in range(len(frame_ids)) if i != anchor_index]
    inverse = [0] * len(frame_ids)
    for permuted_index, original_index in enumerate(forward):
        inverse[original_index] = permuted_index
    return forward, inverse


def permute_items(items: list, permutation: list[int]) -> list:
    return [items[i] for i in permutation]
