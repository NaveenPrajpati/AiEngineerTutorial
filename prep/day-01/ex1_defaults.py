"""Exercise 1 — the mutable default trap.

Both functions below have the bug. Fix them WITHOUT changing their signatures'
parameter names. Then make the tests pass.
"""


def add_tag(tag, tags=None):
    if tags is None:
        tags = []
    tags.append(tag)
    return tags


def make_user(name, settings=None):
    if settings is None:
        settings = {}

    settings["name"] = name
    return settings


# ---------------- tests (do not edit) ----------------
def test_add_tag_fresh_each_call():
    assert add_tag("a") == ["a"]
    assert add_tag("b") == ["b"]


def test_add_tag_uses_given_list():
    mine = ["x"]
    result = add_tag("y", mine)
    assert result == ["x", "y"]
    assert result is mine  # caller passed a list, so we SHOULD mutate it


def test_make_user_independent():
    u1 = make_user("naveen")
    u2 = make_user("asha")
    assert u1 == {"name": "naveen"}
    assert u2 == {"name": "asha"}
    assert u1 is not u2


if __name__ == "__main__":
    test_add_tag_fresh_each_call()
    test_add_tag_uses_given_list()
    test_make_user_independent()
    print("ALL PASSED")
