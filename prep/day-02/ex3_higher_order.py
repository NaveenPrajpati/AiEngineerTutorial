"""Functions that take and return functions.

compose(f, g)       -> returns a function h where h(x) == f(g(x))
pipeline(*funcs)    -> returns a function that applies funcs LEFT TO RIGHT:
                       pipeline(a, b, c)(x) == c(b(a(x))). pipeline() with no funcs returns x unchanged.
memoize(fn)         -> returns a wrapper that caches results by argument (single positional arg is fine).
                       The wrapper must also expose wrapper.calls = how many times fn REALLY ran.
                       Hint: functions are objects, so you can set attributes on them.
"""


def compose(f, g):
    def h(x):
        return f(g(x))

    return h


def pipeline(*funcs):

    def h(x):
        fun = x
        for f in funcs:
            fun = f(fun)

        return fun

    return h


def memoize(fn):
    count = {}

    def cal(x):
        if x not in count:
            count[x] = fn(x)

        cal.calls = len(count)
        return count[x]

    cal.calls = 0
    return cal


def test_compose():
    inc = lambda x: x + 1
    dbl = lambda x: x * 2
    assert compose(inc, dbl)(5) == 11
    assert compose(dbl, inc)(5) == 12


def test_pipeline():
    clean = pipeline(str.strip, str.lower, lambda s: s.replace(" ", "_"))
    assert clean("  Hello World ") == "hello_world"
    assert pipeline()(42) == 42


def test_memoize():
    def slow_square(n):
        return n * n

    fast = memoize(slow_square)
    assert fast(4) == 16 and fast(4) == 16 and fast(5) == 25
    assert fast.calls == 2  # 4 computed once, 5 once


def test_memoize_really_caches():
    ran = []

    def tracked(n):
        ran.append(n)  # records every REAL run of the function
        return n + 100

    fast = memoize(tracked)
    assert fast.calls == 0, "calls should start at 0 before any call"
    for _ in range(5):
        assert fast(1) == 101
    assert ran == [1], f"fn should run once for repeated args, but ran {len(ran)} times"
    assert fast.calls == 1


if __name__ == "__main__":
    test_compose()
    test_pipeline()
    test_memoize()
    test_memoize_really_caches()
    print("ALL PASSED")
