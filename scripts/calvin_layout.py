from typing import NamedTuple


class ABCLayout(NamedTuple):
    frames: int
    planner_rows: int
    af_parents: int
    af_windows: int
    shards: int

    def require_full(self, *, existing=False):
        if self == FULL_ABC or (existing and self == LEGACY_CACHE):
            return
        raise ValueError(f"Unexpected CALVIN ABC layout: {self}, expected {FULL_ABC}")


FULL_ABC = ABCLayout(674946, 910913, 17870, 893043, 147)
LEGACY_CACHE = ABCLayout(674909, 910913, 17869, 893016, 147)


def annotation_layout(records, frames):
    lengths = [end - start + 1 for _, _, start, end, _ in records]
    return ABCLayout(
        len(frames),
        sum(size - 9 for size in lengths),
        sum(size >= 11 for size in lengths),
        sum(max(0, size - 10) for size in lengths),
        len({row[0] for row in records}),
    )
