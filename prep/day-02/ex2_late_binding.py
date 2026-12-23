"""Fix the late-binding bug THREE ways.

make_handlers_buggy is given. Write three fixed versions:
  1. default-argument trick
  2. functools.partial
  3. a factory function (a helper that returns a new lambda/function per value)
Each must return a list of functions where handlers[i]() returns f"handled {name}".
"""

from functools import partial

NAMES = ["search", "summarise", "translate"]


def make_handlers_buggy(names):
    return [lambda: f"handled {name}" for name in names]


def make_handlers_default(names):
    return [lambda x=name: f"handled {x}" for name in names]


def make_handlers_partial(names):
    return [partial(lambda x: f"handled {x}", name) for name in names]


def make_one(name):
    return lambda: f"handled {name}"


def make_handlers_factory(names):
    nnames = []

    for name in names:
        nnames.append(make_one(name))
    return nnames


def test_all():
    assert [h() for h in make_handlers_buggy(NAMES)] == [
        "handled translate"
    ] * 3  # proves the bug
    expected = ["handled search", "handled summarise", "handled translate"]
    for fn in (make_handlers_default, make_handlers_partial, make_handlers_factory):
        assert [h() for h in fn(NAMES)] == expected, fn.__name__


if __name__ == "__main__":
    test_all()
    print("ALL PASSED")
