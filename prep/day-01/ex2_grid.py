"""Exercise 2 — grids and aliasing.

1. make_grid(rows, cols, fill) returns a rows x cols list of lists where every row
   is a DIFFERENT list object.
2. has_aliased_rows(grid) returns True if any two rows are the same object.
   Use `is` (not ==). Two rows that are equal but separate objects are NOT aliased.
"""


def make_grid(rows, cols, fill=0):
    grid = [[fill] * cols for _ in range(rows)]
    return grid


def has_aliased_rows(grid):
    for i in range(len(grid) - 1):
        for j in range(i+1,len(grid)):
            if grid[i] is grid[j]:
                return True

    return False


# ---------------- tests (do not edit) ----------------
def test_make_grid_shape():
    g = make_grid(2, 3, 7)
    assert g == [[7, 7, 7], [7, 7, 7]]


def test_make_grid_independent_rows():
    g = make_grid(3, 3)
    g[0][0] = 1
    assert g == [[1, 0, 0], [0, 0, 0], [0, 0, 0]]


def test_aliasing_detection():
    bad = [[0] * 3] * 3
    assert has_aliased_rows(bad) is True
    assert has_aliased_rows(make_grid(3, 3)) is False
    row = [1, 2]
    assert has_aliased_rows([row, [9], row]) is True
    assert has_aliased_rows([]) is False


if __name__ == "__main__":
    test_make_grid_shape()
    test_make_grid_independent_rows()
    test_aliasing_detection()
    print("ALL PASSED")
