# Build plan v1.4: what actually got built

> The starting plan, written before any code, is [plan-v1.md](plan-v1.md).
> This is the final one. Rich version: [plan-v1.4.html](plan-v1.4.html).

**Code complete, live-verified, 71 offline checks.**

v1 was the diagnosis and the plan. This is the record of what changed on contact with
reality, in the order it happened.

---

## How it evolved

**v1, before any code.** Read the starter source, ran it twice, wrote up the diagnosis: no
date in the system prompt, and `TavilySearch()` constructed with no arguments so every
retrieval decision belonged to the model invisibly. Designed the precedence order as the
single organising idea and split the work into P0 (grounding, run accounting, retrieval
flags), P1 (citation checking, tracing, interactive loop) and P2 (nice to haves).

**Build.** P0 and P1 shipped. Two design decisions diverged from the plan:

- **Dropped `langchain-tavily` for `tavily-python`.** v1 assumed pinned parameters would be
  bound as constructor defaults and stripped from the model's schema. Rebuilding a Pydantic
  schema per run is clever and unreadable. A hand-written tool over the raw client is less
  code and does more: the model sees six parameters instead of the full surface, and the raw
  results come back, which is what makes citation checking and per-search timing possible.
- **No dollar cost estimates.** v1 listed them in the footer. Pricing a Nebius model means
  hardcoding a table that cannot be verified, so tokens and Tavily's own usage payload are
  reported instead. Both measured.

P2 was cut. Verification is an offline harness against a stubbed Tavily client rather than a
pytest suite.

**First live runs.** Both original failures confirmed fixed: the World Cup question searched
`who won world cup 2026 FIFA` and returned the correct 2026 result; the AI search question
searched `AI search market changes 2026`. Neither emitted a hallucinated `start_date`.

**Then the live runs started finding things the offline tests could not.** Those are the
three lessons in the README, and they are the most useful part of this record:

1. The citation checker was passing silently while doing nothing, because the model cited
   `[1]`, `[4]`, `[5]` and the checker only looked for URLs.
2. Reference numbers collided across searches, so a repeated source could read as fabricated.
3. A run took 100 seconds, 97.6s of it in Nebius and 2.7s in Tavily. Without per-actor spans
   that is indistinguishable from slow retrieval.

**Interface work, driven by using it.** A spinner naming what the run is blocked on, because
97 seconds of silent terminal looks like a hang. Retrieved sources listed and numbered under
each search. The provenance column stopped repeating the word "model" on every row. Running
with no arguments prints the whole control surface.

**Failure modes, driven by deliberately breaking it.** A mistyped `--model` produced 60 lines
of LangGraph stack for a one-sentence problem. Known failures now get one line, unknown
models are matched against the live Nebius catalogue with `difflib`, and bad flag values are
rejected before the run starts.

**Documentation.** The README was restructured after reading it back cold: it confused the
question typed with the query the model generated, scattered the parameters across four
sections, and never explained what `--auto` costs.

## The `--auto` question

Testing `--auto` produced three searches where the same question without it produced one.
Tavily's documentation settled part of it: `auto_parameters` is server-side only and never
triggers a second search. The extra searches came from the model, which the system prompt
instructs to search again when results look weak, and the printed relevance scores showed
they were (0.26, 0.09, 0.00, including entirely unrelated results).

Two facts came out of it, both now documented: explicit parameters still beat auto-inference,
and auto-inference can escalate `search_depth` to advanced, which doubles that search's
credit cost. Pinning `--depth` avoids the surcharge.

**What I did not conclude:** whether `--auto` actually produces worse results. The two runs
used different query strings, so it is not a controlled comparison, and one pair of runs
cannot separate an `--auto` effect from query variance. It is written up in the README under
*Not done* as the experiment worth running, rather than asserted as a finding.

## What shipped

| Area | Result |
|---|---|
| Grounding | Date in the system prompt plus a `current_datetime` tool; specific instruction not to invent date filters |
| Retrieval control | Eleven flags, all documented in one table, with a fixed precedence order and printed provenance |
| Citations | Numbered references, both citation styles resolved, fabrication and out-of-range refs reported |
| Observability | OpenTelemetry GenAI semantic conventions, console span tree, OTLP export by standard env vars |
| Failure handling | One actionable line for known failures, model suggestions, pre-flight flag validation |
| Interface | Self-documenting prompt, spinner naming the blocker, `--chat` with `/retry`, `/sources`, `/trace` |

## Not done

- A ground-truth eval suite. Needs a labelled dataset; anything assembled quickly would be a
  weaker signal than the faithfulness check that shipped.
- Dollar cost estimates. Tokens and Tavily's usage payload are reported instead.
- A customer-workflow adaptation. There is no real customer here.
- Establishing what `--auto` costs in result quality. See above.
