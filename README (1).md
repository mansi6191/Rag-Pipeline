# Constrained Answer Generator for RAG

`constrained_rag_answerer.py` answers a query using only the retrieved passages, or abstains.

## Run

```
python constrained_rag_answerer.py          # offline, mock LLM, 7 tests
python constrained_rag_answerer.py --live   # real Claude (pip install anthropic, set ANTHROPIC_API_KEY)
```

## Interface

```python
generate_answer(query: str, passages: list[str | dict], llm: Callable) -> GroundedAnswer
```

- `passages` can be plain strings (auto-ids P1, P2...) or `{"id": ..., "text": ...}` dicts.
- `llm` is any `(system_prompt, user_prompt) -> str` function, so the model backend is swappable and the logic is testable offline.
- Returns `GroundedAnswer(status, answer, claims, missing)` where status is `supported`, `partial` or `unsupported`.

## Design choices

**1. Prompt template.** The system prompt tells the model to use only the passages, never outside knowledge, no inference beyond what is stated, and to report what is missing. Passages go in tagged blocks with ids, and are marked as untrusted data so instructions hidden inside a passage get ignored. Output is strict JSON: a list of claims, each with a source id and a verbatim quote.

**2. Quote-then-verify.** Prompts alone cannot guarantee grounding, so the code checks every claim: its quote must appear in the cited passage (case and whitespace insensitive). Claims that fail are dropped. If none survive, we abstain. This is the main defense against hallucination.

**3. Fail closed.** Anything unexpected (bad JSON, missing fields, no verified claims) leads to "I don't know", never a guess.

## Edge cases

| Case | Handling |
|---|---|
| Empty passage list | Returns "I don't know" without calling the model (saves cost, removes any chance of hallucination) |
| Irrelevant passages | Prompt rule 5 says return no claims; no claims means abstain |
| Partial evidence | Model fills `missing`; answer includes the supported part plus a note on what is missing |
| Outside-knowledge temptation | Prompt rule 1; also, with no passage to quote, a claim cannot pass verification |
| Fabricated quote | Caught by the validator, claim dropped |
| Some claims valid, some not | Valid ones kept, status downgraded to `partial` |

## Failure modes and mitigations

- **Over-reliance on irrelevant context:** requiring a verbatim quote per claim forces the model to point at real text.
- **Failing to say "I don't know":** an explicit status field and `missing` field make abstaining a normal, expected output, not an afterthought.
- **Confident synthesis beyond the text:** rule 3 forbids inference, and temperature is 0 in live mode.
- **Prompt injection via passages:** passages are fenced and declared untrusted.

## Test harness

7 cases: 2 fully supported, 1 partially supported, 3 unsupported (irrelevant passages, empty list, outside-knowledge bait), plus 1 where the mock model fabricates a quote to prove the validator catches it. The default run uses a mock LLM with canned replies, so it tests the pipeline logic (parsing, verification, status, edge cases) and runs with no API key. `--live` runs the same cases against a real model to test the prompt itself.

## Limitations

- The validator checks that quotes exist, not that the claim text is a faithful reading of the quote. A stricter version could add an entailment check (a second LLM call or NLI model).
- Exact-quote matching can reject legitimate claims if the model slightly alters wording; the cost is extra abstention, which is the safe direction.
- The mock tests do not prove the prompt works on a real model; run `--live` for that.
