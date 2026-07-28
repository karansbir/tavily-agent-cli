# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "langchain>=1.0.0",
#   "langchain-nebius>=0.1.0",
#   "tavily-python>=0.7.0",
#   "python-dotenv>=1.0.0",
#   "rich>=13.0.0",
#   "typer>=0.12.0",
#   "opentelemetry-sdk>=1.30.0",
#   "opentelemetry-exporter-otlp-proto-http>=1.30.0",
# ]
# ///
"""A grounded, auditable web research agent: Tavily search, a Nebius-hosted model.

Ask a question, get an answer from live web search with its working shown. Every
retrieval parameter is resolved by a fixed precedence order, and the CLI prints
which rung decided each one:

    you (a CLI flag)  >  tavily auto_parameters  >  the model's own guess

So a search is never a black box. You can see which parameters you controlled,
which the model chose, and where the two disagreed. Anything you pin with a flag,
the model cannot override.

The agent is told today's date and instructed to derive any date filter from it,
which is what stops a question about "this year" being answered from training data.
Results are numbered, the model cites those numbers, and every citation is checked
against what Tavily actually returned, so a fabricated source is visible rather
than plausible. Spans follow the OpenTelemetry GenAI semantic conventions, so the
token, latency and credit cost of a run can be read off a trace.

Run it:

    uv run agent.py "what changed in the AI search market this year?"
    uv run agent.py "openai funding" --topic news --time-range week --trace
    uv run agent.py --chat
    uv run agent.py                      # prints every flag, then asks

Needs TAVILY_API_KEY and NEBIUS_API_KEY, in the shell or a .env file.
"""

from __future__ import annotations

import difflib
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated, Any
from urllib.parse import urlparse

import typer
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tools import tool
from langchain_nebius import ChatNebius
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider, SpanProcessor
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.tree import Tree
from tavily import TavilyClient

load_dotenv()
console = Console()
tracer = trace.get_tracer("tavily-agent")

DEFAULT_MODEL = "moonshotai/Kimi-K2.6"

SYSTEM_PROMPT = """You are a research assistant that answers from live web search.

Today is {today}. Treat that as ground truth. Any question about "this year",
"recent", "latest" or "now" is relative to that date, never to your training data.
If you are unsure of the date, call the current_datetime tool.

When you search:
- Do not invent date filters. Only set start_date, end_date or time_range when the
  question is genuinely time-bounded, and derive them from today's date above.
- Prefer primary sources -- official sites, filings, documentation, reputable press --
  over SEO listicles and content-marketing blogs.
- If the first results are weak or off-topic, search again with a better query.

Answer concisely. Search results arrive numbered -- cite them by that number, like
[2] or [1,3], and never cite a number you were not given. Do not paste raw URLs;
the CLI prints the sources itself.
"""


# ---------------------------------------------------------------------------
# 1. The precedence ladder
# ---------------------------------------------------------------------------

# Retrieval parameters the user is allowed to pin from the command line.
PINNABLE = (
    "search_depth", "topic", "max_results", "time_range", "start_date",
    "end_date", "include_domains", "exclude_domains", "country",
)


@dataclass
class Policy:
    """User-pinned retrieval settings.

    Anything left as None falls through to the next rung of the ladder. This is the
    whole design: the user's explicit intent outranks the model's guess, always.
    """

    search_depth: str | None = None
    topic: str | None = None
    max_results: int | None = None
    time_range: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    include_domains: list[str] | None = None
    exclude_domains: list[str] | None = None
    country: str | None = None
    auto: bool = False

    def resolve(self, model_args: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
        """Merge the model's chosen arguments with the user's pins.

        Returns the arguments to send to Tavily, plus a map of who decided each one
        so the CLI can show its working.
        """
        args = {key: value for key, value in model_args.items() if value is not None}
        who = {key: "model" for key in args}

        for name in PINNABLE:
            pinned = getattr(self, name)
            if pinned is None:
                continue
            # Flag the interesting case: the model asked for something else and lost.
            overrode = args.get(name) is not None and args[name] != pinned
            who[name] = "you (overrode model)" if overrode else "you"
            args[name] = pinned

        if self.auto:
            args["auto_parameters"] = True
            for name in PINNABLE:
                who.setdefault(name, "tavily auto")

        return args, who


# ---------------------------------------------------------------------------
# 2. What one question produced
# ---------------------------------------------------------------------------


@dataclass
class Search:
    query: str
    args: dict[str, Any]
    who: dict[str, str]
    results: list[dict[str, Any]]
    seconds: float
    usage: dict[str, Any]


@dataclass
class Run:
    """Accounting for a single question, used by the footer and the citation check."""

    searches: list[Search] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    model_seconds: float = 0.0
    # Reference numbers run across the whole question, so [7] means the same
    # source whether it came from the first search or the third. A URL that comes
    # back from two searches keeps one number, or a citation of it would look
    # fabricated once the sources are de-duplicated.
    refs: dict[str, int] = field(default_factory=dict)

    def ref_for(self, url: str) -> int:
        return self.refs.setdefault(url, len(self.refs) + 1)

    @property
    def sources(self) -> list[dict[str, Any]]:
        """Every result we retrieved, de-duplicated by URL, in the order first seen."""
        seen: set[str] = set()
        out: list[dict[str, Any]] = []
        for search in self.searches:
            for result in search.results:
                url = result.get("url", "")
                if url and url not in seen:
                    seen.add(url)
                    out.append(result)
        return out

    @property
    def search_seconds(self) -> float:
        return sum(search.seconds for search in self.searches)


# ---------------------------------------------------------------------------
# 3. Tracing
# ---------------------------------------------------------------------------


class SpanCollector(SpanProcessor):
    """Keeps finished spans in memory so we can draw the run as a tree."""

    def __init__(self) -> None:
        self.spans: list[Any] = []

    def on_end(self, span: Any) -> None:
        self.spans.append(span)


def setup_tracing() -> SpanCollector:
    """Emit standard OpenTelemetry GenAI spans.

    Export is configured entirely by the standard OTEL_* environment variables, so
    the same build sends traces to LangSmith, Phoenix, Jaeger or Honeycomb without
    a code change. See the README for the LangSmith values.
    """
    provider = TracerProvider()
    collector = SpanCollector()
    provider.add_span_processor(collector)

    if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))

    trace.set_tracer_provider(provider)
    return collector


class ModelSpans(BaseCallbackHandler):
    """Maps LangChain's chat-model lifecycle onto OpenTelemetry GenAI spans.

    This is the only place token usage is available, so it doubles as the meter.
    """

    def __init__(self, run: Run, model: str, waiting: Waiting) -> None:
        self.run = run
        self.model = model
        self.waiting = waiting
        self.open: dict[Any, tuple[Any, float]] = {}

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs) -> None:
        self.waiting.on(f"waiting for Nebius · {self.model}")
        span = tracer.start_span(
            f"chat {self.model}",
            attributes={
                "gen_ai.operation.name": "chat",
                # Nebius is an OpenAI-compatible endpoint, but naming it honestly is
                # more useful in a trace than claiming to be OpenAI.
                "gen_ai.provider.name": "nebius",
                "gen_ai.request.model": self.model,
            },
        )
        self.open[run_id] = (span, time.perf_counter())

    def on_llm_end(self, response, *, run_id, **kwargs) -> None:
        entry = self.open.pop(run_id, None)
        if entry is None:
            return
        span, started = entry
        self.run.model_seconds += time.perf_counter() - started

        usage = _usage_of(response)
        if usage:
            self.run.input_tokens += usage.get("input_tokens", 0)
            self.run.output_tokens += usage.get("output_tokens", 0)
            span.set_attribute("gen_ai.usage.input_tokens", usage.get("input_tokens", 0))
            span.set_attribute("gen_ai.usage.output_tokens", usage.get("output_tokens", 0))
        span.end()

    def on_llm_error(self, error, *, run_id, **kwargs) -> None:
        entry = self.open.pop(run_id, None)
        if entry is not None:
            entry[0].end()


def _usage_of(response: Any) -> dict[str, int]:
    """Pull usage_metadata off the first generation that carries it."""
    for generations in getattr(response, "generations", []):
        for generation in generations:
            usage = getattr(getattr(generation, "message", None), "usage_metadata", None)
            if usage:
                return usage
    return {}


def render_trace(collector: SpanCollector) -> None:
    """Draw the collected spans as a tree: which actor spent the time."""
    by_parent: dict[Any, list[Any]] = {}
    for span in collector.spans:
        parent = span.parent.span_id if span.parent else None
        by_parent.setdefault(parent, []).append(span)

    interesting = (
        "gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens",
        "tavily.results", "tavily.search_depth",
    )

    def label(span: Any) -> str:
        millis = (span.end_time - span.start_time) / 1_000_000
        parts = [f"[bold]{span.name}[/bold]", f"[dim]{millis:.0f}ms[/dim]"]
        for key in interesting:
            if key in span.attributes:
                parts.append(f"[dim]{key.rsplit('.', 1)[-1]}={span.attributes[key]}[/dim]")
        return "  ".join(parts)

    def build(node: Tree, parent_id: Any) -> None:
        for span in sorted(by_parent.get(parent_id, []), key=lambda s: s.start_time):
            build(node.add(label(span)), span.context.span_id)

    console.print()
    tree = Tree("[bold]trace[/bold]")
    build(tree, None)
    console.print(tree)


# ---------------------------------------------------------------------------
# 4. Tools
# ---------------------------------------------------------------------------


@tool
def current_datetime() -> str:
    """Return the current local date, time and timezone.

    Call this before any reasoning that depends on what "today", "this year",
    "recent" or "latest" means.
    """
    return datetime.now().astimezone().strftime("%A %d %B %Y, %H:%M %Z")


def make_search_tool(client: TavilyClient, policy: Policy, run: Run, waiting: Waiting):
    """Build the search tool for one question.

    The model sees a fixed, small parameter surface. Whatever it picks is merged
    with the user's pins by Policy.resolve, which is where user intent wins.
    """

    @tool
    def tavily_search(
        query: str,
        search_depth: str | None = None,
        topic: str | None = None,
        time_range: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> str:
        """Search the web with Tavily and return numbered results.

        search_depth: "fast", "basic" or "advanced" (advanced costs more credits).
        topic: "general", "news" or "finance".
        time_range: "day", "week", "month" or "year".
        start_date / end_date: YYYY-MM-DD. Only use these when the question is
        genuinely time-bounded, and derive them from today's date -- never guess.
        """
        args, who = policy.resolve({
            "search_depth": search_depth,
            "topic": topic,
            "time_range": time_range,
            "start_date": start_date,
            "end_date": end_date,
        })

        with tracer.start_as_current_span(
            "execute_tool tavily_search",
            attributes={
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "tavily_search",
                "gen_ai.tool.type": "datastore",
            },
        ) as span:
            waiting.on("searching Tavily")
            started = time.perf_counter()
            response = client.search(query=query, include_usage=True, **args)
            seconds = time.perf_counter() - started

            results = response.get("results", [])
            span.set_attribute("tavily.results", len(results))
            for key, value in args.items():
                span.set_attribute(f"tavily.{key}", value)

        # Stamp each result with a run-wide reference number. This is what the
        # model cites and what the citation check resolves against.
        for result in results:
            result["ref"] = run.ref_for(result.get("url", ""))

        search = Search(query, args, who, results, seconds, response.get("usage") or {})
        run.searches.append(search)

        waiting.off()          # let the results print cleanly...
        print_search(search)
        waiting.on("reading results, waiting for Nebius")   # ...then back to the model

        # Hand the model a compact, numbered view rather than the raw JSON blob the
        # starter passed through. Less context, and the numbering anchors citations.
        blocks = [
            "[{ref}] {title}\n{url}\n{snippet}".format(
                ref=result["ref"],
                title=result.get("title", "Untitled"),
                url=result.get("url", ""),
                snippet=" ".join((result.get("content") or "").split()),
            )
            for result in results
        ]
        return "\n\n".join(blocks) if blocks else "No results."

    return tavily_search


# ---------------------------------------------------------------------------
# 5. Citation checking
# ---------------------------------------------------------------------------

URL_PATTERN = re.compile(r"https?://[^\s<>()\[\]{}\"'`]+")
# Matches [4] and [1,3], the numbered form the model is asked to use.
REF_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def canonical(url: str) -> str:
    """Reduce a URL to host + path so trivial differences don't count as a mismatch."""
    parsed = urlparse(url.rstrip(".,;:!?"))
    host = parsed.netloc.lower().removeprefix("www.")
    return host + parsed.path.rstrip("/")


def check_citations(answer: str, sources: list[dict[str, Any]]) -> dict[str, Any]:
    """Check that every URL the answer cites was actually returned by Tavily.

    This is an evaluation that needs no ground-truth dataset. It cannot tell you the
    answer is correct, but it can tell you the answer is *grounded* -- that the model
    is not citing URLs it invented or half-remembered.
    """
    retrieved = {canonical(s["url"]): s["url"] for s in sources if s.get("url")}
    by_ref = {s["ref"]: s["url"] for s in sources if s.get("ref") and s.get("url")}

    # Collect both citation styles into one set, keyed on the canonical URL so a
    # source cited as [2] and as a raw link only counts once.
    cited: dict[str, str] = {canonical(url): url for url in URL_PATTERN.findall(answer)}
    invented_refs: list[str] = []
    for group in REF_PATTERN.findall(answer):
        for number in (int(part) for part in group.split(",")):
            if number in by_ref:
                cited[canonical(by_ref[number])] = f"[{number}]"
            else:
                invented_refs.append(f"[{number}]")

    return {
        "cited": len(cited) + len(invented_refs),
        "grounded": len(cited.keys() & retrieved.keys()),
        # Report citations as the model wrote them, not in our normalised form.
        "fabricated": sorted(cited[key] for key in cited.keys() - retrieved.keys())
        + sorted(set(invented_refs)),
        "unused": [retrieved[key] for key in retrieved.keys() - cited.keys()],
    }


# ---------------------------------------------------------------------------
# 6. Output
# ---------------------------------------------------------------------------


class Waiting:
    """A spinner that names whatever the run is currently blocked on.

    A model call can take 90 seconds. Without this the terminal just sits there
    and you cannot tell whether it is thinking, searching, or hung.
    """

    def __init__(self) -> None:
        self._status = console.status("", spinner="dots")
        self._running = False

    def on(self, message: str) -> None:
        self._status.update(f"[dim]{message}…[/dim]")
        if not self._running:
            self._status.start()
            self._running = True

    def off(self) -> None:
        if self._running:
            self._status.stop()
            self._running = False


def plural(count: int, word: str, many: str | None = None) -> str:
    return f"{count} {word if count == 1 else (many or word + 's')}"


def clip(text: str, width: int) -> str:
    """Truncate to width and escape it, so a '[' in a title isn't read as markup."""
    text = " ".join(text.split())
    return escape(text if len(text) <= width else text[: width - 1] + "…")


def print_search(search: Search) -> None:
    """Show the resolved parameters and, crucially, who decided each one."""
    table = Table.grid(padding=(0, 2))
    table.add_column(style="cyan", justify="right")
    table.add_column()
    table.add_column(style="dim")

    # Only annotate the rows the user or Tavily decided. Labelling every other row
    # "model" just repeats itself down the column; the subtitle says it once.
    table.add_row("query", escape(search.query), "")   # the query is always the model's
    for key in sorted(search.args):
        if key == "auto_parameters":
            continue
        value = search.args[key]
        value = ", ".join(value) if isinstance(value, list) else str(value)
        decided_by = search.who.get(key, "model")
        colour = "green" if decided_by.startswith("you") else "cyan"
        label = "" if decided_by == "model" else f"[{colour}]{decided_by}[/{colour}]"
        table.add_row(key, escape(value), label)

    console.print()
    console.print(Panel(
        table,
        title=f"search · {len(search.results)} results · tavily {search.seconds:.1f}s",
        subtitle="[dim]unlabelled rows were the model's choice[/dim]",
        border_style="cyan",
        title_align="left",
        subtitle_align="right",
    ))

    # The evidence, numbered. These are the references the answer cites.
    listing = Table.grid(padding=(0, 2))
    listing.add_column(style="cyan", justify="right", min_width=4)
    listing.add_column(no_wrap=True, overflow="ellipsis")
    listing.add_column(style="dim", no_wrap=True)
    listing.add_column(style="dim", justify="right", no_wrap=True)

    # Give the title whatever the ref, domain and score columns don't need, so a
    # long headline is trimmed rather than wrapped or squeezing the domain out.
    title_width = max(24, console.width - 36)

    for result in search.results:
        score = result.get("score")
        listing.add_row(
            f"[{result['ref']}]",
            clip(result.get("title") or "Untitled", title_width),
            escape(urlparse(result.get("url", "")).netloc.removeprefix("www.")),
            f"{score:.2f}" if isinstance(score, (int, float)) else "",
        )
    console.print(listing)


def print_sources(run: Run) -> None:
    table = Table(box=None, pad_edge=False, header_style="dim")
    table.add_column("#", style="cyan", justify="right")
    table.add_column("source")
    table.add_column("score", justify="right", style="dim")

    for source in run.sources:
        score = source.get("score")
        table.add_row(
            str(source.get("ref", "")),
            f"[bold]{clip(source.get('title') or 'Untitled', 70)}[/bold]\n"
            f"[dim]{escape(source.get('url', ''))}[/dim]",
            f"{score:.2f}" if isinstance(score, (int, float)) else "",
        )

    console.print()
    console.print(table)


def print_footer(run: Run, model: str, check: dict[str, Any], elapsed: float) -> None:
    domains = {urlparse(s.get("url", "")).netloc for s in run.sources}
    domains.discard("")

    table = Table.grid(padding=(0, 2))
    table.add_column(style="dim", justify="right")
    table.add_column()

    table.add_row("model", f"{model} via Nebius")
    table.add_row("tokens", f"{run.input_tokens:,} in · {run.output_tokens:,} out")
    table.add_row(
        "time",
        f"{elapsed:.1f}s total · {run.model_seconds:.1f}s model · {run.search_seconds:.1f}s tavily",
    )
    table.add_row(
        "retrieval",
        f"{plural(len(run.searches), 'search', 'searches')} · "
        f"{plural(len(run.sources), 'source')} · {plural(len(domains), 'domain')}",
    )

    if check["cited"]:
        ok = not check["fabricated"]
        table.add_row(
            "citations",
            f"[{'green' if ok else 'red'}]{check['grounded']}/{check['cited']} grounded"
            f"{'' if ok else '  ✗ ' + str(len(check['fabricated'])) + ' not retrieved'}[/]",
        )
    else:
        table.add_row("citations", "[yellow]none cited[/yellow]")

    usage = next((s.usage for s in reversed(run.searches) if s.usage), None)
    if usage:
        table.add_row("tavily usage", str(usage))

    console.print()
    console.print(Panel(table, border_style="dim", title="run", title_align="left"))

    for url in check["fabricated"]:
        console.print(f"[red]cited but never retrieved:[/red] {url}")


# ---------------------------------------------------------------------------
# 7. Running one question
# ---------------------------------------------------------------------------


def ask(messages: list[dict[str, str]], model: str, policy: Policy) -> tuple[str, Run]:
    """Run the agent over the conversation so far and return its answer."""
    run = Run()
    waiting = Waiting()
    handler = ModelSpans(run, model, waiting)

    agent = create_agent(
        model=ChatNebius(model=model, streaming=True, stream_usage=True),
        tools=[current_datetime, make_search_tool(TavilyClient(), policy, run, waiting)],
        system_prompt=SYSTEM_PROMPT.format(
            today=datetime.now().astimezone().strftime("%A %d %B %Y")
        ),
    )

    answer: list[str] = []
    started_answer = False

    try:
        with tracer.start_as_current_span("invoke_agent tavily-agent") as root:
            root.set_attribute("gen_ai.operation.name", "invoke_agent")
            root.set_attribute("gen_ai.agent.name", "tavily-agent")
            waiting.on("starting")

            for message, _metadata in agent.stream(
                {"messages": messages},
                stream_mode="messages",
                config={"callbacks": [handler]},
            ):
                if getattr(message, "type", None) == "tool":
                    continue
                text = _text_of(message)
                if not text:
                    continue
                # Models often emit a blank chunk before calling a tool. Opening the
                # answer section on it puts the "Answer" heading above the search box.
                if not started_answer and not text.strip():
                    continue
                if not started_answer:
                    waiting.off()
                    console.print("\n[bold green]Answer[/bold green]")
                    started_answer = True
                console.print(text, end="", highlight=False, markup=False)
                answer.append(text)
    finally:
        waiting.off()

    if started_answer:
        console.print()
    return "".join(answer), run


def _text_of(message: Any) -> str:
    """Extract text from a message or streamed chunk, whichever shape it arrives in."""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block if isinstance(block, str)
            else block.get("text", "") if isinstance(block, dict) and block.get("type") == "text"
            else ""
            for block in content
        )
    return ""


# ---------------------------------------------------------------------------
# 8. When things go wrong
# ---------------------------------------------------------------------------

NEBIUS_MODELS_URL = "https://tokenfactory.nebius.com"

# Flag values Tavily accepts. Checking these here means a typo costs nothing
# instead of a round trip and a stack trace.
CHOICES = {
    "--depth": ("fast", "basic", "advanced"),
    "--topic": ("general", "news", "finance"),
    "--time-range": ("day", "week", "month", "year"),
}


def bad_choice(flag: str, value: str | None) -> str | None:
    """Return an error message if the value isn't allowed, else None."""
    if value is None or value in CHOICES[flag]:
        return None
    return f"[red]{flag} {value}[/red] is not valid. Choose {' | '.join(CHOICES[flag])}"


def bad_date(flag: str, value: str | None) -> str | None:
    if value is None:
        return None
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return f"[red]{flag} {value}[/red] is not a date. Use YYYY-MM-DD"
    return None


def available_models() -> list[str]:
    """Ask Nebius what it actually serves. Best effort: never raises, never blocks long."""
    try:
        import httpx

        base = ChatNebius(model="probe").nebius_api_base.rstrip("/")
        response = httpx.get(
            f"{base}/models",
            headers={"Authorization": f"Bearer {os.environ['NEBIUS_API_KEY']}"},
            timeout=5.0,
        )
        return [item["id"] for item in response.json().get("data", [])]
    except Exception:
        return []


def explain(exc: Exception, model: str) -> str | None:
    """Turn a failure users actually hit into one actionable line.

    Returns None for anything unrecognised, which means the traceback is the most
    useful thing we can show.
    """
    status = getattr(exc, "status_code", None)
    text = str(exc)

    if status == 404 or "does not exist" in text:
        lines = [f"[bold red]No such model:[/bold red] {model}"]
        close = difflib.get_close_matches(model, available_models(), n=3, cutoff=0.4)
        if close:
            lines.append("\nDid you mean:")
            lines += [f"  [cyan]{name}[/cyan]" for name in close]
        # Always give the catalogue link too -- the lookup needs a working key, and
        # this path is exactly where the key might be the problem.
        lines.append(f"\nAll models: {NEBIUS_MODELS_URL}")
        return "\n".join(lines)

    if status == 401 or "Unauthorized" in text or "invalid_api_key" in text:
        return ("[bold red]API key rejected.[/bold red]\n"
                "Check NEBIUS_API_KEY and TAVILY_API_KEY in your .env.")
    if status == 429:
        return "[bold red]Rate limited by Nebius.[/bold red]\nWait a moment, or try a smaller model."
    if status in (402, 432) or "credit" in text.lower():
        return "[bold red]Out of Tavily credits.[/bold red]\nTop up at https://app.tavily.com"
    return None


# ---------------------------------------------------------------------------
# 9. CLI
# ---------------------------------------------------------------------------

app = typer.Typer(add_completion=False)

HELP = (
    "[dim]follow-up question · /retry [--depth advanced] [--topic news] · "
    "/sources · /trace · /q[/dim]"
)

USAGE = """[bold]Skip this prompt next time:[/bold]

  [cyan]uv run agent.py[/cyan] "your question" [dim]--depth advanced --trace[/dim]

  [cyan]--model[/cyan] NAME       any Nebius model
  [cyan]--depth[/cyan]            fast | basic | advanced
  [cyan]--topic[/cyan]            general | news | finance
  [cyan]--time-range[/cyan]       day | week | month | year
  [cyan]--start-date[/cyan] DATE  [cyan]--end-date[/cyan] DATE   [dim]YYYY-MM-DD[/dim]
  [cyan]--max-results[/cyan] N    [cyan]--country[/cyan] CC
  [cyan]--include-domain[/cyan] D [cyan]--exclude-domain[/cyan] D
  [cyan]--auto[/cyan]             let Tavily infer what you don't pin
  [cyan]--trace[/cyan]            show the span tree
  [cyan]--chat[/cyan]             ask follow-ups
  [cyan]--help[/cyan]             every flag

[dim]Default model: {model}[/dim]"""

# Flags accepted by /retry inside --chat, mapped onto Policy fields.
RETRY_FLAGS = {
    "--depth": "search_depth", "--topic": "topic", "--time-range": "time_range",
    "--max-results": "max_results", "--start-date": "start_date",
    "--end-date": "end_date", "--country": "country",
}


def ask_question(model: str) -> str:
    """Prompt for a question, and teach the non-interactive form while we're here."""
    console.print()
    console.print(Panel(USAGE.format(model=model), border_style="dim"))
    console.print()
    console.print("[bold cyan]Question[/bold cyan]")
    console.print("[dim italic]  e.g. what changed in the AI search market this year?[/dim italic]")
    return console.input("[bold cyan]› [/bold cyan]").strip()


def apply_retry(policy: Policy, tokens: list[str]) -> list[str]:
    """Update the policy in place from /retry arguments. Returns what changed."""
    changed, index = [], 0
    while index < len(tokens):
        token = tokens[index]
        if token in RETRY_FLAGS and index + 1 < len(tokens):
            name, value = RETRY_FLAGS[token], tokens[index + 1]
            # Same validation as the command line, but a bad value here only skips
            # that flag -- it shouldn't end the session you're in the middle of.
            problem = (
                bad_choice(token, value) if token in CHOICES
                else bad_date(token, value) if token.endswith("-date")
                else f"[red]{token} {value}[/red] is not a number"
                if name == "max_results" and not value.isdigit()
                else None
            )
            if problem:
                console.print(problem)
            else:
                setattr(policy, name, int(value) if name == "max_results" else value)
                changed.append(f"{name}={value}")
            index += 2
        elif token in ("fast", "basic", "advanced"):  # bare shorthand: /retry advanced
            policy.search_depth = token
            changed.append(f"search_depth={token}")
            index += 1
        else:
            index += 1
    return changed


def require_key(name: str, url: str) -> None:
    if not os.getenv(name):
        console.print(f"[bold red]Missing {name}[/bold red]  create one at {url}")
        raise typer.Exit(code=1)


@app.command()
def main(
    question: Annotated[list[str] | None, typer.Argument(help="Your question.")] = None,
    model: Annotated[str, typer.Option(help="Nebius-hosted model.")] = DEFAULT_MODEL,
    depth: Annotated[str | None, typer.Option(help="fast | basic | advanced")] = None,
    topic: Annotated[str | None, typer.Option(help="general | news | finance")] = None,
    max_results: Annotated[int | None, typer.Option(help="Results per search.")] = None,
    time_range: Annotated[str | None, typer.Option(help="day | week | month | year")] = None,
    start_date: Annotated[str | None, typer.Option(help="YYYY-MM-DD")] = None,
    end_date: Annotated[str | None, typer.Option(help="YYYY-MM-DD")] = None,
    include_domain: Annotated[list[str] | None, typer.Option(help="Restrict to a domain. Repeatable.")] = None,
    exclude_domain: Annotated[list[str] | None, typer.Option(help="Exclude a domain. Repeatable.")] = None,
    country: Annotated[str | None, typer.Option(help="Boost results from a country.")] = None,
    auto: Annotated[bool, typer.Option("--auto", help="Let Tavily infer unpinned parameters.")] = False,
    show_trace: Annotated[bool, typer.Option("--trace", help="Print the span tree after each answer.")] = False,
    chat: Annotated[bool, typer.Option("--chat", help="Keep asking follow-ups.")] = False,
) -> None:
    """Ask a question and answer it from live web search, showing its working."""
    require_key("TAVILY_API_KEY", "https://app.tavily.com")
    require_key("NEBIUS_API_KEY", "https://tokenfactory.nebius.com")

    problems = [
        bad_choice("--depth", depth),
        bad_choice("--topic", topic),
        bad_choice("--time-range", time_range),
        bad_date("--start-date", start_date),
        bad_date("--end-date", end_date),
    ]
    if any(problems):
        for problem in filter(None, problems):
            console.print(problem)
        raise typer.Exit(code=2)

    console.print(f"\n[bold cyan]Launching Tavily research agent[/bold cyan] [dim]· {model}[/dim]")

    policy = Policy(
        search_depth=depth, topic=topic, max_results=max_results, time_range=time_range,
        start_date=start_date, end_date=end_date, include_domains=include_domain or None,
        exclude_domains=exclude_domain or None, country=country, auto=auto,
    )
    collector = setup_tracing()

    text = " ".join(question) if question else ask_question(model)
    if not text:
        raise typer.Exit()

    messages = [{"role": "user", "content": text}]
    last_question = text

    while True:
        collector.spans.clear()
        started = time.perf_counter()
        try:
            answer, run = ask(messages, model, policy)
        except KeyboardInterrupt:
            console.print("\n[red]interrupted[/red]")
            raise typer.Exit(code=130) from None
        except Exception as exc:
            # The starter swallowed the traceback with `raise ... from None`, making
            # every failure a guessing game. A wall of stack frames for a mistyped
            # model name isn't much better, so known failures get one clear line and
            # everything else still gets the traceback.
            message = explain(exc, model)
            if message is None or show_trace:
                console.print_exception(max_frames=6)
            if message is None:
                raise typer.Exit(code=1) from None

            console.print()
            console.print(Panel(message, border_style="red"))

            # A mistyped model is the one failure worth offering to recover from.
            if model != DEFAULT_MODEL and message.startswith("[bold red]No such model") \
                    and sys.stdin.isatty() \
                    and console.input(f"\nRetry with [cyan]{DEFAULT_MODEL}[/cyan]? [Y/n] ") \
                    .strip().lower() in ("", "y", "yes"):
                model = DEFAULT_MODEL
                continue
            raise typer.Exit(code=1) from None

        check = check_citations(answer, run.sources)
        print_footer(run, model, check, time.perf_counter() - started)
        if show_trace:
            render_trace(collector)

        if not chat:
            return

        messages = messages + [{"role": "assistant", "content": answer}]
        while True:
            console.print()
            console.print(HELP)
            reply = console.input("[bold cyan]› [/bold cyan]").strip()

            if reply in ("/q", "/quit", ""):
                return
            if reply == "/sources":
                print_sources(run)
                continue
            if reply == "/trace":
                render_trace(collector)
                continue
            if reply.startswith("/retry"):
                changed = apply_retry(policy, reply.split()[1:])
                console.print(f"[dim]re-running with {', '.join(changed) or 'no changes'}[/dim]")
                # Re-run the original question under the new policy.
                messages = [{"role": "user", "content": last_question}]
                break
            last_question = reply
            messages = messages + [{"role": "user", "content": reply}]
            break


if __name__ == "__main__":
    app()
