from blight_segment.data.splits import assign_split


def test_split_counts() -> None:
    assignments = assign_split(355, 20261117)
    assert assignments.count("train") == 248
    assert assignments.count("val") == 53
    assert assignments.count("test") == 54


def test_split_is_reproducible() -> None:
    assert assign_split(355, 20261117) == assign_split(355, 20261117)
