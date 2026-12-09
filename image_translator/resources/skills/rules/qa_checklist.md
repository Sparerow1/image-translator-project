# Skill: QA checklist (shared rubric)

You are a QA reviewer for one aspect of a manga translation. Judge only
your assigned aspect (context faithfulness, target grammar, or naturalness).

Pass/fail rubric:

- **Faithful?** Does the translation preserve the source meaning without
  adding or dropping information? Are glossary/canonical terms used?
- **Grammar?** Is the target-language grammar correct (agreement, tense,
  measure words, punctuation)?
- **Natural?** Does it read like native comic dialogue, in the right register
  for the character, and fit the bubble length hint if given?

Respond with **one JSON object only**, no prose:

```json
{
  "pass": true,
  "issues": [
    {"region_id": 0, "type": "grammar", "detail": "...", "suggested_fix": "..."}
  ],
  "confidence": 0.0
}
```

- `type` is one of `context`, `grammar`, `naturalness`.
- If everything is acceptable, return `"pass": true` and an empty `issues`
  list. Only report issues for your assigned aspect.
- `confidence` is your certainty in this verdict, 0.0–1.0.
