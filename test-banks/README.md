# Question banks

One YAML file per test. `tools/build_tests.py` turns them into the JSON files used by the
website, and checks every answer key while it does so.

```yaml
id: lecture12                     # used in the test URL: tests/quiz.html?bank=lecture12
title: "Lecture 12 – …"
lecture: 12                       # null for tests that are not tied to one lecture
description: "…"
questions_per_attempt: 10         # questions drawn at random on every attempt
pass_mark: 0.7
include:                          # optional: also draw questions from other banks
  - bank: lecture16
    count: 5
questions:
  - id: unique-id                 # static question
    topic: short topic
    image: img/figure.png         # optional, drawn by tools/build_tests.py
    prompt: "Markdown with $LaTeX$"
    verify: "round(I.linear_interp((1, 0), (4, math.log(4)), 2), 4)"   # optional check of the key
    options:
      - text: "…"
        correct: true
        feedback: "Why this is right"
      - text: "…"
        feedback: "Why this is wrong"
    explanation: "Worked explanation shown after submitting"
  - id: gen-something             # parameterized question
    generator: central_difference_gradient   # function in tools/test_generators.py
    variants: 8                   # how many different number sets
    seed: 11
```

Every static question needs exactly one correct option, feedback on every option and an
explanation. Generators compute the correct answer with `numtech`. `verify:` expressions
can use `I` (interpolation), `O` (optimization), `R` (roots), `A` (accuracy), `LA` (linalg),
`RG` (regression), `D` (odes), `SPL` (splines), `FO` (fourier), `IN` (integration), `np` and `math`.
