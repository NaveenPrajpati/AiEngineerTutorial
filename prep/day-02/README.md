# Day 2 — Functions as objects, closures, lambdas, late binding

Rules: type every line yourself. No AI, no copy-paste. Stuck 15 min -> ask Claude for a hint.
Run each file: `python ex1_closures.py` etc. When all print "ALL PASSED", tell Claude "Day 2 exercises done".

| File                | What you practise                                         | Time   |
| ------------------- | --------------------------------------------------------- | ------ |
| ex1_closures.py     | Closures that keep their own state (nonlocal)             | 20 min |
| ex2_late_binding.py | Fix late binding 3 ways                                   | 20 min |
| ex3_higher_order.py | compose, pipeline, memoize (stepping stone to decorators) | 40 min |
| ex4_predict.py      | Scope puzzles: predict, run, explain                      | 25 min |

## My notes (your own words)

- Functions are objects: values can asign to function just like object fun.a=1 similar to obj.a=1
- LEGB: function variable access priority local , enclosing, global,
- Closure: clouse are functions which remember values from calling(enclosing) functions
- nonlocal / global, and why mutating needs no nonlocal: for reasign value to enclosing function variable inside closure function nonlocal
- Late binding + 3 fixes: first is pass default argument , second use partial from funtool , third make factory
