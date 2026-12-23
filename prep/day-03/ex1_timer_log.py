"""Exercise 1 — your first real decorators.

timer(fn):
  - works on ANY function (*args, **kwargs)
  - returns the original result unchanged
  - stores how long the LAST call took (seconds, float) on wrapper.last_duration
  - keeps name and docstring (@wraps)

log_calls(fn):
  - every call appends a string to wrapper.history, exactly in this format:
        "add(2, 3) -> 5"            (positional args only)
        "greet('naveen', loud=True) -> 'HELLO NAVEEN'"
    Hint: repr() gives 'naveen' with quotes. Keyword args go after positional, as key=repr(value).
  - wrapper.history starts as an empty list BEFORE the first call
  - keeps name and docstring
"""

import time
from functools import wraps


def timer(fn):

    @wraps(fn)
    def wraper(*args, **kwargs):
        start = time.perf_counter()
        result = fn(*args, **kwargs)
        end = time.perf_counter()
        wraper.last_duration = end - start
        return result

    wraper.last_duration = 0.0
    return wraper


def log_calls(fn):  # -> _Wrapped:
    history = []

    @wraps(fn)
    def wraper(*args, **kwargs):
        result = fn(*args, **kwargs)
        arguments = [repr(arg) for arg in args]
        arguments += [f"{key}={value!r}" for key, value in kwargs.items()]

        history.append(f"{fn.__name__}({', '.join(arguments)}) -> {result!r}")
        return result

    wraper.history = history
    return wraper


# ---------------- tests (do not edit) ----------------
@timer
def slow_add(a, b=0):
    """Adds slowly."""
    time.sleep(0.05)
    return a + b


@log_calls
def add(a, b):
    return a + b


@log_calls
def greet(name, loud=False):
    """Says hello."""
    msg = f"hello {name}"
    return msg.upper() if loud else msg


def test_timer():
    assert slow_add(2, b=3) == 5
    assert slow_add.last_duration >= 0.05
    assert slow_add.__name__ == "slow_add"
    assert slow_add.__doc__ == "Adds slowly."


def test_log_calls():
    assert add.history == []
    add(2, 3)
    greet("naveen", loud=True)
    assert add.history == ["add(2, 3) -> 5"]
    assert greet.history == ["greet('naveen', loud=True) -> 'HELLO NAVEEN'"]
    assert greet.__name__ == "greet" and greet.__doc__ == "Says hello."


if __name__ == "__main__":
    test_timer()
    test_log_calls()
    print("ALL PASSED")
