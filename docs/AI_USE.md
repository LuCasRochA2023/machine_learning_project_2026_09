# AI-use statement

**Tools:** Claude Code (Anthropic) and Gemini (Google).

## How they were used
| Work | Tool |
|---|---|
| Planning the approach and the tests | Claude Code |
| Drafting code in `src/project/`, `tests/` and `scripts/` | Claude Code |
| Reviewing changes before they were merged | Claude Code |
| Explaining course concepts; drafting the handout text and design notes | Claude Code |
| Independent audits of the specification and the code | Gemini |
| Assembling this clean copy of the repository | Claude Code |

## Who decided and who owns it
- A team member decided every choice that matters for the grade: validation split, cleaning rules, feature-selection method, model, metric and threshold tuning.
- A team member approved every change before it was merged.
- Every line is reviewed and owned by the team members named in the README team table. Each owner can explain their module or section line by line without assistance.

## Course rules
- Using LLMs is allowed, and the team is responsible for every line and must be able to explain it (course FAQ).
- No LLM is cited as a source in the notebook or the handout (project brief).
- No AutoML or automated feature-generation package is used; every estimator is scikit-learn.
