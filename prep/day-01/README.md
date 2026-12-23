# Day 1 — References, mutability, copying

Rules: type every line yourself. No AI, no copy-paste. Run with:
    python ex1_defaults.py   (etc.)  — each file runs its own tests at the bottom.
When all files print "ALL PASSED", tell Claude in chat: "Day 1 exercises done".

| File | What you practise | Time |
|------|-------------------|------|
| ex1_defaults.py | Fix the mutable-default bug (None sentinel) | 15 min |
| ex2_grid.py | Build a grid without aliasing; detect aliasing with `is` | 20 min |
| ex3_settings.py | Update nested settings without touching the caller's dict — two ways | 40 min |
| ex4_predict.py | Predict output FIRST in comments, then run and explain any miss | 30 min |

## My notes (write in your own words after finishing)
(Draft from Claude — rewrite each line in your own words; that's the point.)

- Names vs objects: a variable is a name tag on an object. `=` never copies; it adds another tag
  to the same object. `==` compares values, `is` compares identity (same object). Use `is` only
  for singletons: `x is None`.
- Mutable vs immutable: list/dict/set can change in place. int/float/str/tuple/None never change;
  every "change" builds a new object and moves the tag.
- Rebind vs mutate: `x = ...` rebinds only that one name. `x.append()`, `x[0] = ...`, `x += [..]`
  (for lists) mutate the shared object, so every name on it sees the change.
  Function args = "call by sharing": mutation inside is visible to the caller, rebinding is not.
- Default-argument trap + fix: defaults are created ONCE when `def` runs, so a mutable default is
  shared by every call. Fix: `param=None`, then `if param is None: param = []` inside.
  Same trap: `dict.fromkeys(keys, [])` and `[[0]*3]*3` share one inner object.
- Shallow vs deep copy: shallow (`a[:]`, `list(a)`, `.copy()`, `copy.copy`) = new outer container,
  SAME inner objects. `copy.deepcopy` copies all the way down. Middle ground: copy only the path you
  change and share the rest (set_in_shared) — fast, but shared parts must never be mutated.
