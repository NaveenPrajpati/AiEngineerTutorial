"""Exercise 3 — update nested settings without touching the caller's dict.

set_in(settings, path, value) returns a NEW dict where the key path is set to value.
`path` is a list of keys, e.g. ["ui", "theme"] means settings["ui"]["theme"].
Missing intermediate dicts should be created. The caller's dict must stay unchanged.

Write it TWICE:
  set_in_deepcopy  -> use copy.deepcopy, then mutate the copy.
  set_in_shared    -> NO deepcopy. Only copy the dicts along `path`; every branch
                      you don't touch is SHARED with the original (same object).
                      (This is how React/Redux immutable updates work.)

Then answer in a comment at the bottom: when would you pick each one, and why?
"""

import copy


def set_in_deepcopy(settings, path, value):
    settings_copy = copy.deepcopy(settings)

    print(settings_copy)
    current = settings_copy

    for key in path[:-1]:
        if key not in current:
            current[key] = {}
        current = current[key]

    current[path[-1]] = value

    print(settings_copy)

    return settings_copy


def set_in_shared(settings, path, value):
    settings_copy = copy.copy(settings)

    print(settings)
    print(settings_copy)
    current = settings_copy

    for key in path[:-1]:
        if key not in current:
            current[key] = {}
        current = current[key]

    current[path[-1]] = value

    print(settings_copy)

    return settings_copy


# ---------------- tests (do not edit) ----------------
def make_settings():
    return {
        "ui": {"theme": "light", "font": {"size": 12}},
        "llm": {"model": "small", "temperature": 0.2},
    }


def check_impl(fn):
    original = make_settings()
    snapshot = make_settings()
    out = fn(original, ["ui", "font", "size"], 16)
    assert out["ui"]["font"]["size"] == 16
    assert original == snapshot, "caller's dict was changed!"
    out2 = fn(original, ["cache", "ttl"], 60)
    assert out2["cache"] == {"ttl": 60}
    assert "cache" not in original


def test_deepcopy_version():
    check_impl(set_in_deepcopy)


def test_shared_version():
    check_impl(set_in_shared)
    original = make_settings()
    out = set_in_shared(original, ["ui", "theme"], "dark")
    assert out["llm"] is original["llm"], "untouched branch should be shared"
    assert out["ui"] is not original["ui"], "branch on the path must be copied"


if __name__ == "__main__":
    test_deepcopy_version()
    test_shared_version()
    print("ALL PASSED")

# When would you pick deepcopy vs shared? Answer here: i dont understand set_in_shared 
#
