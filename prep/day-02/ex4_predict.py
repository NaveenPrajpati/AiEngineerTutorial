"""Predict FIRST in the PREDICTION comment, then run. Explain every miss in WHY.

Key question for #3: why does items.append(v) work without nonlocal,
when count += 1 needed it? (Think Day 1: mutate vs rebind.)
"""

# 1
x = "global"


def f():
    x = "local"

    def g():
        return x

    return g()


print(1, f(), x)
# PREDICTION:1 local global
# WHY (if wrong):


# 2
def outer():
    n = 0

    def inner():
        n = 5

    inner()
    return n


print(2, outer())
# PREDICTION: 2 0
# WHY (if wrong):


# 3
def make():
    items = []

    def add(v):
        items.append(v)  # no nonlocal — does this work?
        return items

    return add


a = make()
a(1)
print(3, a(2))
# PREDICTION: 3, [1,2]
# WHY (if wrong):


# 4
def make_power(p):
    return lambda base: base**p


sq = make_power(2)
print(4, sq(3), sq.__closure__[0].cell_contents)
# PREDICTION:4 9
# WHY (if wrong): i dont know what does this sq.__closure__[0] give

# 5
funcs = []
for i in range(3):

    def show():
        return i

    funcs.append(show)
i = 10
print(5, [fn() for fn in funcs])
# PREDICTION:5 [10,10,10]
# WHY (if wrong):
