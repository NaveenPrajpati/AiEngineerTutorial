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

    current = settings_copy

    for key in path[:-1]:
        if key not in current:
            current[key] = {}
        current = current[key]

    current[path[-1]] = value

    return settings_copy


def set_in_shared(settings, path, value):
    out = settings.copy()

    current_old = settings
    current_new = out

    for key in path[:-1]:
        if key in current_old:
            copied = current_old[key].copy()
        else:
            copied = {}

        current_new[key] = copied

        current_old = current_old.get(key, {})
        current_new = copied

    current_new[path[-1]] = value

    return out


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

# When would you pick deepcopy vs shared? (answer added by Claude, in simple words)
#
# deepcopy  -> copies EVERYTHING, every time. Simple and 100% safe: nobody can ever
#              change your copy by accident. But slow and memory-heavy for big data.
#              Pick it when the data is small, or when you hand the copy to code
#              you don't control (it might mutate anything).
#
# shared    -> copies ONLY the dicts on the path you change (here: outer -> ui -> font).
#              Everything else (llm) is the SAME object in old and new. Fast and cheap,
#              even for a huge config. The rule that keeps it safe: nobody may mutate
#              the data in place; every change must go through set_in_shared.
#              Pick it for big data updated often (a 5 MB config on every request).
#              It's exactly how React/Redux state updates work.
