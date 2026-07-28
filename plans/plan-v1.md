# Improving the Tavily starter agent: build plan

**Thesis:** the starter agent is *ungrounded* and *opaque*. It never tells the model
what day it is, and it hands every retrieval decision to the model while showing the
user none of them. Fix: **ground it, expose the knobs, make every run auditable.**

Target: ~4 hours (P0 + P1). P2 is cut-if-tired.

---

## 1. Diagnosis: what's actually wrong

All line refs are `starter_agent.py`.

### Confirmed defects

**The model has no clock.** `SYSTEM_PROMPT` (L52–55) contains no date. So when you ask
"what changed *this year*", the model answers from its training cutoff. In screenshot 2
it emitted `start_date: "2025-01-01"`, in July 2026. It filtered out the entire period
you were asking about. In screenshot 1 it searched `"...most recent 2022 2023"`. This is
the single highest-value bug: **silently wrong recency filtering, presented confidently.**

**Every retrieval knob is delegated to the model, invisibly.** `TavilySearch()` is
constructed with zero arguments (L161). I checked the `langchain-tavily` source; the
parameter surface splits in two, and that split is the whole story:

| Model-controlled (`args_schema`, LLM fills these in per call) | Developer-only (constructor, LLM cannot touch) |
| --- | --- |
| `query`, `search_depth`, `topic`, `time_range`, `start_date`, `end_date`, `include_domains`, `exclude_domains` | `max_results`, `country`, `include_answer`, `include_raw_content`, `auto_parameters`, `include_usage`, `exact_match`, `chunks_per_source`, `include_favicon` |

Because the constructor is empty, the right column is all Tavily server defaults and the
left column is all model whim. Consequences:

- The model unilaterally picked `search_depth: "advanced"` in screenshot 2. Advanced
  costs more Tavily credits than basic. **The model is deciding your bill**, silently.
- `max_results` is constructor-only, so *neither* the model *nor* the user can currently
  change it. It's pinned at the server default.
- Nothing enforces source quality. Screenshot 2's top hits are `omnius.so`,
  `invisiosolutions.com`, `seerinteractive.com`: SEO content marketing, not primary
  sources. `topic`, `include_domains` and `exclude_domains` all exist and all go unused.

**Correction to my earlier read:** `--model` *does* already exist (L142–145, defaults to
`moonshotai/Kimi-K2.6`). The real defect is that the model is never *shown*. Nothing in
the output, header, or footer names it. You cannot tell from a transcript what produced
the answer. That's the part worth fixing.

**Errors are swallowed.** L260–262 catches bare `Exception`, prints `{exc}`, and does
`raise ... from None`, deliberately destroying the traceback. Undebuggable.

**No accounting.** No tokens, no latency, no cost, no search count. Nothing to answer
"what did this cost and where did the time go?"; observability is currently zero.

**Not really a CLI.** One question in, one answer out, process exits. No follow-up, no
refine, no stdin, no `--json`. `question: list[str]` (L141) is a hack so unquoted
multi-word questions work.

**Citations are unverified.** The final answer's source list is written by the model from
memory of the tool output. Nothing checks that a cited URL was actually returned.

---

## 2. Who did what: unpacking the two screenshots

| Actor | What it actually did |
| --- | --- |
| **Nebius** | Nothing semantic. It's the inference host, an OpenAI-compatible endpoint serving the weights. Owns latency and token billing. Swapping it changes cost and speed, not behaviour. |
| **Kimi-K2.6** (the model) | Decided to search at all; wrote the query string; chose `search_depth: advanced`; **invented `start_date: 2025-01-01`**; decided one search was enough; wrote the synthesis and chose which URLs to cite. Almost every visible decision is the model's. |
| **Tavily** | Executed exactly the parameters it was handed and returned ranked results (title / url / content). It did *not* choose the date filter, it was told to. It could also have returned a synthesized `answer`, raw page content, favicons, and credit usage; none were requested. |
| **The starter code** | Never told the model the date. Never constrained a single parameter. Truncates results to 5 *for display only* (L114) while sending the full JSON to the model. |

The honest headline: **the failure you saw is a context-engineering failure in the
harness, not a Tavily failure and not a Nebius failure.**

---

## 3. The design spine: parameter provenance

One idea ties every feature together. Each retrieval parameter can be decided at three
tiers, and the CLI should make the tier explicit and the precedence strict:

```
  user flag        →  pinned, model cannot override    (explicit intent)
  tavily auto      →  auto_parameters=True, Tavily infers from the query
  model guess      →  current behaviour, now visible in the run header
```

The run header prints which tier set each parameter. That single table *is* the
"what did Nebius do vs what did Tavily do vs what can I control" answer, and it makes
the `start_date` bug impossible to ship unnoticed ever again.

---

## 4. Build plan

### P0: the core (~2h)

1. **Temporal grounding.** Inject current date + timezone into the system prompt, *and*
   register a `current_datetime` tool. Belt and braces: the prompt kills the hallucinated
   filter, the tool makes the reasoning step visible in the trace. Prompt rule: never
   invent date filters, derive them from the known date.
2. **Run header + footer.** Header: model, provider, resolved retrieval parameters with
   provenance tier, date, run id. Footer: latency split (model vs Tavily), tokens
   in/out, estimated cost, Tavily credits (`include_usage=True`), searches run, unique
   domains hit.
3. **Retrieval knobs as real flags.** `--depth {fast,basic,advanced}`, `--topic
   {general,news,finance}`, `--max-results`, `--time-range`, `--start-date`,
   `--include-domain`, `--exclude-domain`, `--country`, `--auto` (hand inference to
   Tavily). Anything set by flag is bound as a constructor default and stripped from the
   model's `args_schema` so it cannot be overridden. Anything unset stays model-controlled
   and is labelled as such.

### P1: the differentiators (~2h)

4. **Citation verification.** After the answer, extract every cited URL and check it
   against the set Tavily actually returned. Report *cited-but-never-retrieved*
   (fabricated), *retrieved-but-unused*, and grounding coverage. This is a real eval that
   needs **no ground-truth dataset**. It tests faithfulness, not correctness, which is
   the honest thing to test in a 4-hour build.
5. **Tracing.** OpenTelemetry spans following the GenAI semantic conventions, plus
   opt-in LangSmith via env var. `--trace` renders the span tree to the console with no
   collector required. Industry-standard tracing, and the
   same decomposition as §2: one span per actor.
6. **Interactive loop.** After the answer: `[r]` retry with different params, `[f]`
   follow-up (keeps conversation state), `[s]` show sources table, `[q]` quit. This is
   what makes it an actual CLI rather than a script: you can re-run the same question
   at `--depth advanced --topic news` without paying for a cold start.

### P2: cut if tired (~1h)

7. Source rendering: dedupe by domain, show relevance scores, numbered `[1]` refs
   mapping to a sources table.
8. `--json` output for piping.
9. On-disk cache keyed on (query, params) so retries don't re-bill Tavily.
10. ~6 pytest tests, network mocked: date grounding is present, user flags beat model
    args, citation verifier catches a fabricated URL.

### Explicitly not doing, and saying so in the README

- **Adapt to a specific customer workflow.** No real customer here; inventing a fake
  persona would be theatre.
- **Ground-truth eval suite.** Needs a labelled dataset. Anything I could fabricate in
  four hours would be a worse signal than the faithfulness check in P1.
- **Geo-IP location lookup.** `--country` covers the useful part of it without the
  privacy cost.

---

## 5. Deliverables

| Item | Form |
| --- | --- |
| Implementation | Single-file `agent.py`, PEP 723 inline deps, still `uv run agent.py "..."`. Plus `test_agent.py`. No `starter_agent.py` in the repo. |
| Technical statement | `README.md` + a richer HTML version communicating technical and business value. |
| Build record | This plan (`PLAN.md` + `plan.html`) and the session log. |

