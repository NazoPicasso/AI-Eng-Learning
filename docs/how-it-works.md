# How every lesson works

Each lesson has the same shape, so you always know where you are.

| Step | What it is | Why it exists |
|---|---|---|
| The problem | A concrete failure | You learn faster when you feel the need |
| Intuition | The idea, no code | Understanding before typing |
| Build it | From scratch, no frameworks | You know what the library hides |
| Use it | Same task, standard library | See where theory meets practice |
| Break it | One deliberate failure | Bugs teach more than successes |
| Keep it | Real output + an artifact | Proof that it works |

## The rule for moving on

Continue only when you can explain the output **and** make one small change to the code without guessing. The full checklist is in [Mastery gates](mastery.md).

## Running the code

Every command runs from the repository root. Each lesson folder looks like this:

```text
NN-lesson-name/
  index.md      the lesson
  code/         runnable code
  tests/        pytest tests
```
