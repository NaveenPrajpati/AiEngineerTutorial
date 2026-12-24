"""Exercise 4 — a mini FastAPI-style router. This is how @app.get works inside.

ROUTES is a dict: path -> function.
route(path):    decorator that REGISTERS the function in ROUTES and returns the function UNCHANGED.
                Registering the same path twice raises ValueError(f"duplicate route {path}").
dispatch(path, **params): looks up the function and calls it with params.
                Unknown path -> return {"status": 404}.
                Otherwise   -> return {"status": 200, "body": <function result>}.

Then answer at the bottom: with @route on top of @log_calls (stacked), which function
ends up in ROUTES, the original or the wrapper? Why does that order matter?
"""

from functools import wraps

ROUTES = {}


def route(path):

    def decorator(fn):

        if path in ROUTES:
            raise ValueError(f"duplicate route {path}")

        ROUTES[path] = fn

        return fn

    return decorator


def dispatch(path, **params):

    if path not in ROUTES:
        return {"status": 404}

    fn = ROUTES[path]

    result = fn(**params)

    return {"status": 200, "body": result}


# ---------------- tests (do not edit) ----------------
def test_router():
    @route("/health")
    def health():
        return "ok"

    @route("/search")
    def search(q, k=3):
        return f"top {k} for {q}"

    assert ROUTES["/health"] is health  # registered unchanged
    assert dispatch("/health") == {"status": 200, "body": "ok"}
    assert dispatch("/search", q="rag", k=5) == {"status": 200, "body": "top 5 for rag"}
    assert dispatch("/nope") == {"status": 404}
    try:

        @route("/health")
        def health2():
            return "dup"

        assert False, "duplicate should raise"
    except ValueError as e:
        assert str(e) == "duplicate route /health"


if __name__ == "__main__":
    test_router()
    print("ALL PASSED")

# With @route on top of @log_calls, which function is in ROUTES and why does order matter?
# if route is on top of log_calls then route run first then log_call execute , i thing i am not getting what does you asking in this question
