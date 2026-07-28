# A grounded, auditable Tavily search agent

```bash
uv run agent.py "what changed in the AI search market this year?"
uv run agent.py "openai funding" --topic news --time-range week --trace
uv run agent.py --chat
```

Setup:

```bash
cp .env.example .env   # then fill in TAVILY_API_KEY and NEBIUS_API_KEY
```

> The richer version of this document is [README.html](README.html).

---

## 1. What the starter agent did

I ran it twice before changing anything. Both runs failed the same way, and the failure is
easy to miss because the answers look confident. The distinction that matters below is
between **the question I typed** and **the query the model generated from it**. They are
not the same string, and the gap is where the bug lives.

**Run 1**, asked in July 2026:

```
$ uv run starter_agent.py "What changed in the AI search market this year?"

Tool call tavily_search
args: {"query": "AI search market changes 2025 new developments",
       "search_depth": "advanced", "start_date": "2025-01-01"}
```

I asked about *this year*. The model turned that into a search for **2025** and added a hard
date filter starting 1 January 2025, excluding the entire period I was asking about.
Nothing in the output flagged it.

**Run 2**, same session:

```
$ uv run starter_agent.py "Who won world cup"

Tool call tavily_search
args: {"query": "FIFA World Cup winner most recent 2022 2023", "search_depth": "basic"}

→ "Argentina won the most recent FIFA World Cup in 2022 (held in Qatar)."
```

The 2026 World Cup had finished nine days earlier.

### Two causes

- **`SYSTEM_PROMPT` contains no date.** With no clock, the model fills date filters in from
  its training data.
- **`TavilySearch()` is constructed with no arguments.** Its parameters split in two:
  `query`, `search_depth`, `topic`, `time_range`, `start_date`, `end_date` and the domain
  filters sit in the tool's `args_schema` and are filled in *by the model*; `max_results`,
  `country`, `auto_parameters` and `include_usage` are *constructor-only*. An empty
  constructor hands every retrieval decision to the model and surfaces none of them.

Two consequences: the model chose `search_depth: "advanced"` by itself, which costs 2 Tavily
credits against 1 for basic, so the model was setting the bill. And `max_results` is
constructor-only, so neither the model nor the user could change it.

Where the fault lies: Tavily executed exactly the parameters it was given: it did not
choose the date filter, it was told to. Nebius is the inference host and owns latency and
token billing, nothing semantic. This is a context-engineering problem in the harness, and
naming it correctly is the difference between fixing it and switching vendors for no reason.

## 2. The design

Every retrieval parameter resolves in a fixed order:

```
you (a CLI flag)   >   tavily auto_parameters   >   the model's own guess
```

That is `Policy.resolve()`, about fifteen lines. It prints before every search:

```
╭─ search · 5 results · tavily 1.2s ────────────────────────────────────────╮
│        query  Nebius latest news updates                                  │
│ search_depth  fast                       you (overrode model)             │
│   time_range  month                                                       │
│        topic  news                                                        │
╰─────────────────────────── unlabelled rows were the model's choice ───────╯
 [1]  Nebius Group (NBIS) Is Down 7.8% After Launching…  simplywall.st   0.75
 [2]  Nebius Group (NASDAQ:NBIS) Shares Down 15%         marketbeat.com  0.72
```

## 3. Every parameter, in one place

"Who can set it" is the column that matters. *You only* means the parameter is not in the
tool schema at all, so the model cannot touch it. For the shared ones, your flag wins and
the search box says so.

| Flag | Values | Who can set | Notes |
|---|---|---|---|
| `--model` | any Nebius model id | you only | Defaults to `moonshotai/Kimi-K2.6`. Printed on launch and in the footer, so a transcript always names the model that produced it. |
| `--depth` | `fast` · `basic` · `advanced` | you or model | **Cost lever.** `advanced` is 2 Tavily credits; the others are 1. |
| `--topic` | `general` · `news` · `finance` | you or model | `news` and `finance` use different indexes and recency handling. |
| `--time-range` | `day` · `week` · `month` · `year` | you or model | Relative window. Usually a better choice than explicit dates. |
| `--start-date` `--end-date` | `YYYY-MM-DD` | you or model | The parameter the starter got wrong. Validated before the run. |
| `--max-results` | integer | you only | Tavily defaults to 5. Constructor-only in `langchain-tavily`, which is why the starter could not change it. |
| `--country` | country name | you only | Boosts results from that country. Only applies to `--topic general`. |
| `--include-domain` `--exclude-domain` | a domain, repeatable | you only | The bluntest quality lever: restrict to primary sources, or drop known content farms. |
| `--auto` | flag | you only | See below. |
| `--trace` | flag | you only | Prints the OpenTelemetry span tree after the answer. |
| `--chat` | flag | you only | Keeps conversation state; adds `/retry`, `/sources`, `/trace`. |
| `--help` | flag | you only | The same table, from the command line. |

### What `--auto` actually does

It sets Tavily's `auto_parameters`, which is **server-side only**: Tavily infers parameters
from the query's intent. It does not make the agent search more than once. Two things to
know:

- Anything you set explicitly still wins, so `--auto` only fills the gaps you left.
- **It can escalate `search_depth` to advanced, which doubles the credit cost of that
  search.** Pinning `--depth fast` or `--depth basic` alongside `--auto` avoids the surcharge.

If you see several search boxes in one run, that is the model, not `--auto`. The system
prompt tells it to search again when results come back weak, and the printed relevance
scores let you see why it decided to.

## 4. Improvements

### 4.1 Retrieval control and discoverability

Every parameter above is a flag, and anything you pin the model cannot override. Running
with no arguments prints the whole control surface, the default model, and the
non-interactive command to skip the prompt next time. The starter gave you a bare
`typer.Argument` and no way to discover that `--model` existed.

```
$ uv run agent.py

Launching Tavily research agent · moonshotai/Kimi-K2.6

╭───────────────────────────────────────────────────────────╮
│ Skip this prompt next time:                               │
│                                                           │
│   uv run agent.py "your question" --depth advanced --trace│
│                                                           │
│   --model NAME       any Nebius model                     │
│   --depth            fast | basic | advanced              │
│   --topic            general | news | finance             │
│   --time-range       day | week | month | year            │
│   --start-date DATE  --end-date DATE   YYYY-MM-DD         │
│   --max-results N    --country CC                         │
│   --include-domain D --exclude-domain D                   │
│   --auto             let Tavily infer what you don't pin  │
│   --trace            show the span tree                   │
│   --chat             ask follow-ups                       │
│   --help             every flag                           │
│                                                           │
│ Default model: moonshotai/Kimi-K2.6                       │
╰───────────────────────────────────────────────────────────╯

Question
  e.g. what changed in the AI search market this year?
›
```

**Temporal grounding.** Today's date goes into the system prompt, and a `current_datetime`
tool is registered so the model can also fetch it explicitly. The instruction is specific (do not invent date
filters, derive them from today's date) because a general instruction to be accurate does
nothing.

**A smaller tool surface.** I replaced `langchain-tavily` with a hand-written tool over
`tavily-python`. The model sees six parameters instead of the full schema, and the raw
results come back, which is what makes citation checking and per-search timing possible. The
model also receives a compact numbered list rather than the raw JSON the starter passed
through, which cuts input tokens.

### 4.2 User experience

- **Sources are listed and numbered** under each search, with domain and relevance score.
  Those numbers are what the answer cites.
- **A spinner names what the run is blocked on**: `waiting for Nebius · <model>` or
  `searching Tavily`. One live run spent 97.6s in Nebius against 2.7s in Tavily; without
  this the terminal is silent for a minute and a half and looks hung.
- **`--chat` keeps state**, and `/retry --depth advanced --topic news` re-runs the same
  question under new settings without retyping it.
- **A run footer** with model, tokens, the latency split, sources, domains, Tavily's credit
  usage and the citation result.

### 4.3 Observability

Spans follow the OpenTelemetry GenAI semantic conventions: `invoke_agent` at the root,
`chat {model}` per model call carrying `gen_ai.usage.input_tokens` and `output_tokens`, and
`execute_tool tavily_search` carrying the resolved parameters and result count.

```
╭─ run ────────────────────────────────────────────────────╮
│        model  moonshotai/Kimi-K2.6 via Nebius            │
│       tokens  3,076 in · 1,306 out                       │
│         time  11.8s total · 7.5s model · 4.2s tavily     │
│    retrieval  1 search · 5 sources · 4 domains           │
│    citations  5/5 grounded                               │
│ tavily usage  {'credits': 2}                             │
╰──────────────────────────────────────────────────────────╯

trace
└── invoke_agent tavily-agent  11705ms
    ├── chat moonshotai/Kimi-K2.6  2390ms  input_tokens=424   output_tokens=251
    ├── execute_tool tavily_search  4215ms  results=5  search_depth=advanced
    └── chat moonshotai/Kimi-K2.6  5087ms  input_tokens=2652  output_tokens=1055
```

`--trace` renders that tree locally with no collector. Export is configured entirely by the
standard `OTEL_*` environment variables, so the same build sends traces to LangSmith,
Phoenix, Jaeger or Honeycomb without a code change:

```bash
export OTEL_EXPORTER_OTLP_ENDPOINT="https://api.smith.langchain.com/otel"
export OTEL_EXPORTER_OTLP_HEADERS="x-api-key=<key>,Langsmith-Project=tavily-agent"
```

Emitting plain OTel rather than a vendor SDK means the agent drops into whatever stack a
customer already runs.

### 4.4 Citation checking and error handling

Results carry run-wide reference numbers, the model cites `[2]` or `[1,3]`, and every
citation is resolved against what Tavily actually returned. This cannot tell you an answer is
correct, but it can tell you it is grounded, meaning the model is not citing pages it invented.
It needs no labelled dataset, which is what makes it practical to run on every query. A URL
returned by two searches keeps one reference number, and a citation of `[9]` when five
results exist is reported as fabricated.

The starter destroyed tracebacks with `raise ... from None`. Restoring them is not enough on
its own: sixty lines of LangGraph stack for a mistyped model name is accurate and unhelpful.
Known failures get one line:

```
╭──────────────────────────────────────────────────────────╮
│ No such model: moonshotai/Kimi-K2.5                      │
│                                                          │
│ Did you mean:                                            │
│   moonshotai/Kimi-K2.6                                   │
│                                                          │
│ All models: https://tokenfactory.nebius.com              │
╰──────────────────────────────────────────────────────────╯

Retry with moonshotai/Kimi-K2.6? [Y/n]
```

Rejected keys, rate limits and exhausted Tavily credits each get their own message. Bad
`--depth`, `--topic`, `--time-range` or dates are caught before the run starts, so a typo
costs nothing instead of a round trip and a model call. Anything unrecognised still prints
the full traceback.

## 5. Why this is worth money

| Change | Value |
|---|---|
| Precedence order | Wrong-date retrieval was invisible. A wrong parameter is now a visible line of output rather than a confidently wrong answer someone acts on. |
| Pinned `--depth` | Search depth is a cost lever. Moving it from the model to the operator makes spend predictable instead of emergent. |
| Citation checking | Faithfulness measured on every run with no labelling effort, the cheapest available answer to "can we trust this?" |
| Compact tool output | The starter sent whole JSON payloads into context. Numbered summaries cut input tokens and make citations checkable. |
| Standard OTel | Drops into an existing observability stack. No vendor lock-in, no bespoke integration work. |

## 6. Lessons learned

71 offline assertions run against a stubbed Tavily client, covering the precedence order,
both citation styles, reference stability, the tool schema the model sees, span attributes
and `/retry` parsing. Three things the live runs caught that those tests did not:

- **The citation checker passed silently while doing nothing.** The tool hands the model
  numbered results, so it cited `[1]`, `[4]`, `[5]`. The checker only looked for `http://`
  URLs, found none, and reported `none cited` on a fully grounded answer. The stub tests
  passed because they asserted the behaviour I had designed rather than the behaviour the
  model produced. A check that reports success in the exact case it exists to catch is
  worse than no check.
- **Reference numbers collided across searches.** A URL returned by two searches was
  numbered twice, so citing the second number read as fabricated once sources were
  de-duplicated. One URL now keeps one number for the whole run.
- **Latency was in a place I would have guessed wrong.** A run took 100 seconds: 97.6s in
  Nebius, 2.7s in Tavily. Without per-actor spans that is indistinguishable from slow
  retrieval, and the obvious next move, tuning search, would have been the wrong one.

## 7. Not done

- **A ground-truth eval suite.** Needs a labelled dataset; anything assembled quickly would
  be a weaker signal than the faithfulness check that shipped.
- **Dollar cost estimates.** Tokens and Tavily's own usage payload are reported instead,
  both measured. Pricing a Nebius model would mean hardcoding a table I cannot verify.
- **A customer-workflow adaptation.** There is no real customer here, and inventing a persona
  would not demonstrate much.
- **Establishing what `--auto` costs in result quality.** In one pair of runs the `--auto`
  run returned visibly weaker first-page results and the model searched three times to
  compensate. The two runs used different query strings, so that is not a controlled
  comparison and I am not drawing a conclusion from it. The experiment worth running: the
  same query, repeated, with and without `--auto`, comparing relevance scores and total
  credits, because if auto-inference reliably costs a re-search, it is more expensive than
  the per-call credit price suggests.
