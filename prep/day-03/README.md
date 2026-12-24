# Day 3 — Decorators from scratch

Rules: type every line yourself. No AI, no copy-paste. Stuck 15 min -> ask Claude for a hint.
Run each file. When all pass, tell Claude "Day 3 exercises done".

| File               | What you practise                                           | Time   |
| ------------------ | ----------------------------------------------------------- | ------ |
| ex1_timer_log.py   | \*args/\*\*kwargs, @wraps, attributes on wrappers           | 35 min |
| ex2_retry.py       | decorator with arguments (3 layers); bonus: async version   | 50 min |
| ex3_limit_calls.py | state per decorated function, extra methods on the wrapper  | 30 min |
| ex4_router.py      | registering decorators (how @app.get works), stacking order | 30 min |

## My notes (your own words)

- What a decorator is, and what `@deco` is shorthand for: decorator is function which take function and return function , @deco means deco is function which take function mentioned below it and it return new function maybe with some modification if need
- \*args / \*\*kwargs: args contains values passed to function in tuple while kwargs give loud=True
- Why @wraps (and the FastAPI example): wraps is function provided by funtools which help in retaining function metadata , like remembering name of function Fastapi route
- Why decorators with arguments need 3 layers: if decoration accepting argument then it need three layers 1- function layer 2- decorator layer, 3- wraper layer
- Stacking order (applied vs runs): in decorator stacking top most decorator run first then so on
