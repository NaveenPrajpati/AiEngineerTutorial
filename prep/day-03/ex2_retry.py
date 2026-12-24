"""Exercise 2 — the retry decorator from your diagnostic, written by YOU.

retry(times=3, delay=0.0, exceptions=(Exception,)):
  - calls the function; if it raises one of `exceptions`, waits `delay` seconds and tries again
  - at most `times` attempts IN TOTAL
  - if every attempt fails, re-raise the LAST exception
  - an exception NOT in `exceptions` must be raised immediately (no retry)
  - expose wrapper.attempts = number of attempts made in the LAST call
  - keeps name and docstring

BONUS (do it after the sync tests pass):
  async_retry(...) — same behaviour for `async def` functions, using `await asyncio.sleep(delay)`.
  Think: why can't the sync version just wrap an async function? What would it return?
"""

import asyncio
import time
from functools import wraps

# ---------------- SIMPLE STEPS (added after your question) ----------------
# Shape: retry(...) returns decorator; decorator(fn) returns wrapper. (Same as `repeat`.)
# Inside wrapper:
#   1. last_error = None
#   2. loop attempt from 1 to times:
#        wrapper.attempts = attempt
#        try:    return fn(*args, **kwargs)          <- success: done
#        except exceptions as e:                      <- only the listed types are caught
#            last_error = e
#            if not the last attempt: time.sleep(delay)
#   3. after the loop: raise last_error
# Exceptions NOT in `exceptions` are not caught, so they fly out by themselves. No extra code.
# Use @wraps(fn). SKIP the async bonus for now; it moves to Day 8.


import time
from functools import wraps


import time
from functools import wraps


def retry(times=3, delay=0.0, exceptions=(Exception,)):
    if times < 1:
        raise ValueError("times must be at least 1")

    def decorator(fn):

        @wraps(fn)
        def wrapper(*args, **kwargs):
            last_error = None

            for attempt in range(1, times + 1):
                wrapper.attempts = attempt

                try:
                    return fn(*args, **kwargs)

                except exceptions as e:
                    last_error = e

                    if attempt < times:
                        time.sleep(delay)

            raise last_error

        wrapper.attempts = 0
        return wrapper

    return decorator


def async_retry(times=3, delay=0.0, exceptions=(Exception,)):
    pass  # TODO (bonus)


# ---------------- tests (do not edit) ----------------
def make_flaky(fail_times, exc=ValueError):
    state = {"calls": 0}

    def flaky():
        """Fails a few times, then works."""
        state["calls"] += 1
        if state["calls"] <= fail_times:
            raise exc(f"fail {state['calls']}")
        return "ok"

    return flaky, state


def test_succeeds_after_failures():
    flaky, state = make_flaky(2)
    wrapped = retry(times=3)(flaky)
    assert wrapped() == "ok"
    assert state["calls"] == 3 and wrapped.attempts == 3
    assert (
        wrapped.__name__ == "flaky"
        and wrapped.__doc__ == "Fails a few times, then works."
    )


def test_gives_up_and_reraises_last():
    flaky, state = make_flaky(10)
    wrapped = retry(times=3)(flaky)
    try:
        wrapped()
        assert False, "should have raised"
    except ValueError as e:
        assert str(e) == "fail 3"
    assert state["calls"] == 3


def test_does_not_retry_other_exceptions():
    flaky, state = make_flaky(5, exc=KeyError)
    wrapped = retry(times=3, exceptions=(ValueError,))(flaky)
    try:
        wrapped()
        assert False, "should have raised"
    except KeyError:
        pass
    assert state["calls"] == 1


def test_delay_is_used():
    flaky, _ = make_flaky(2)
    wrapped = retry(times=3, delay=0.05)(flaky)
    start = time.perf_counter()
    wrapped()
    assert time.perf_counter() - start >= 0.1  # two waits


def test_async_bonus():
    state = {"calls": 0}

    @async_retry(times=3)
    async def fetch():
        state["calls"] += 1
        if state["calls"] < 3:
            raise ValueError("boom")
        return "data"

    assert asyncio.run(fetch()) == "data"
    assert state["calls"] == 3


if __name__ == "__main__":
    test_succeeds_after_failures()
    test_gives_up_and_reraises_last()
    test_does_not_retry_other_exceptions()
    test_delay_is_used()
    print("SYNC PASSED")
    test_async_bonus()
    print("ALL PASSED (including bonus)")
