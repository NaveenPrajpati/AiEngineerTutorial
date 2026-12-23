"""Closures with state.

make_counter(start=0, step=1) -> returns a function. Each call returns the next value:
    c = make_counter(10, 5); c() -> 15; c() -> 20
make_accumulator() -> returns a function add(x) that keeps a running total and returns it:
    acc = make_accumulator(); acc(5) -> 5; acc(3) -> 8
Every counter/accumulator must have its OWN state. No globals, no classes.
"""


def make_counter(start=0, step=1):
    count = start

    def counter():
        nonlocal count
        count += step
        return count

    return counter


def make_accumulator():
    count = 0

    def accumulate(n):
        nonlocal count
        count += n
        return count

    return accumulate


def test_counter():
    c = make_counter(10, 5)
    assert c() == 15 and c() == 20
    d = make_counter()
    assert d() == 1 and d() == 2 and c() == 25  # independent


def test_accumulator():
    a, b = make_accumulator(), make_accumulator()
    assert a(5) == 5 and a(3) == 8
    assert b(1) == 1  # independent


if __name__ == "__main__":
    test_counter()
    test_accumulator()
    print("ALL PASSED")
