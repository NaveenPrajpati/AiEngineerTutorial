"""Exercise 3 — a decorator with state: call limiter (like an API quota).

limit_calls(max_calls):
  - the decorated function may run at most `max_calls` times
  - after that, calling it raises RuntimeError("limit reached for <function name>")
  - wrapper.remaining() returns how many calls are left
  - wrapper.reset() sets the count back to zero
  - every decorated function has its OWN counter
"""

from functools import wraps
from itertools import count

# ---------------- SIMPLE STEPS (added after your question) ----------------
# Shape: limit_calls(max_calls) -> decorator(fn) -> wrapper.
#   1. In decorator (before wrapper): count = 0   <- runs once PER decorated function = own counter
#   2. In wrapper:
#        if count >= max_calls: raise RuntimeError(f"limit reached for {fn.__name__}")
#        else: count += 1 (needs nonlocal), then return fn(*args, **kwargs)
#   3. Also in decorator: def remaining(): return max_calls - count
#                         def reset(): nonlocal count; count = 0
#   4. wrapper.remaining = remaining; wrapper.reset = reset; return wrapper


def limit_calls(max_calls):
    def decorator(fn):
        count = 0

        def remaining():
            return max_calls - count

        def reset():
            nonlocal count
            count = 0

        @wraps(fn)
        def wraper(*args, **kwargs):
            nonlocal count
            if count >= max_calls:
                raise RuntimeError(f"limit reached for {fn.__name__}")
            else:
                count += 1
                return fn(*args, **kwargs)

        wraper.remaining = remaining
        wraper.reset = reset
        return wraper

    return decorator


# ---------------- tests (do not edit) ----------------
@limit_calls(2)
def ask_llm(q):
    return f"answer to {q}"


@limit_calls(1)
def embed(text):
    return [0.1, 0.2]


def test_limit():
    assert ask_llm.remaining() == 2
    assert ask_llm("a") == "answer to a"
    assert ask_llm("b") == "answer to b"
    assert ask_llm.remaining() == 0
    try:
        ask_llm("c")
        assert False, "should have raised"
    except RuntimeError as e:
        assert str(e) == "limit reached for ask_llm"
    ask_llm.reset()
    assert ask_llm.remaining() == 2 and ask_llm("d") == "answer to d"


def test_independent():
    assert embed("x") == [0.1, 0.2]
    assert embed.remaining() == 0
    assert ask_llm.remaining() >= 0  # untouched by embed


if __name__ == "__main__":
    test_limit()
    test_independent()
    print("ALL PASSED")
