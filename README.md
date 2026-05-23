# EAG V3 Session 6 Agent

This repository contains a four-layer agent that uses the provided MCP stdio
server for tools and `llm_gatewayV3` for every LLM call.

## Structure

- `schemas.py` - Pydantic v2 contracts for every layer boundary and tool result.
- `perception.py` - turns the raw query into a typed task frame.
- `memory.py` - retrieves and writes durable memory in `state/memory.json`.
- `artifacts.py` - stores oversized tool payload bytes under `state/artifacts/`.
- `decision.py` - chooses the next tool call or final answer.
- `action.py` - executes MCP tools through stdio transport.
- `agent6.py` - wires Perception -> Memory -> Decision -> Action in a loop.
- `mcp_server.py` - MCP server with web, fetch, time, currency, and sandbox file tools.
- `llm_gatewayV3/` - required LLM gateway substrate.

`state/` is ignored by Git and can be removed between attempts.

The loop keeps the initial query perception at startup, then follows the Session
6 orchestrator shape: durable `memory.remember(...)`, MCP tool loading, then per
iteration `memory.read(...)`, `perception.observe(...)`, optional artifact
attachment, `decision.run(...)`, `action.run(...)`, `memory.record_outcome(...)`,
and typed history append.

## Setup

```bash
cp .env.example .env
# Fill .env with at least one gateway provider key, or configure OLLAMA_MODEL.
uv sync
uv run playwright install chromium
```

The MCP server uses `TAVILY_API_KEY` when present and falls back to DDG search
when it is absent. `crawl4ai`, `ddgs`, `tavily-python`, and `mcp` are installed
through `uv`. Chromium is required by crawl4ai's browser fetch path.

Start the gateway in one terminal:

```bash
uv run python llm_gatewayV3/main.py
```

Run a query in another terminal:

```bash
uv run python agent6.py --reset "your query here"
```

Use `--trace` to print tool observations:

```bash
uv run python agent6.py --trace "your query here"
```

## Clean State

```bash
rm -rf state
mkdir -p state
```

Or pass `--reset` to `agent6.py` for the first query in an attempt.

## Four Target Queries

Captured locally through Gateway V3 using `OLLAMA_MODEL=gemma4:latest`.
Gateway was started with:

```bash
uv run python llm_gatewayV3/main.py
```

### Query A Output

Command:

```bash
uv run python agent6.py --reset --trace "Fetch https://en.wikipedia.org/wiki/Claude_Shannon and tell me his birth date, death date, and three key contributions to information theory."
```

Output:

```text
Final answer: Claude Elwood Shannon was born on April 30, 1916, and died on February 24, 2001. His three key contributions to information theory and related fields include Information theory, Artificial intelligence, and Boolean algebra.
Iterations: 2
Relevant memory:
- fetch_url result from iteration 1
Trace:
- Iteration 1: fetch_url
fetch_url result from iteration 1
Full payload stored as art:0a2b90383a9fc858 (256834 bytes, text/plain; charset=utf-8).
```

### Query B Output

Command:

```bash
uv run python agent6.py --reset --trace "Find 3 family-friendly things to do in Tokyo this weekend. Check Saturday's weather forecast there and tell me which one is most appropriate."
```

Output:

```text
Final answer: Here are three family-friendly things to do in Tokyo this weekend:

1. **Waterfront Handmade Market:** A family-friendly market featuring crafts, vintage goods, and local food vendors along the waterfront. (Great for a mix of outdoor exploration and shopping.)
2. **Retro Playgrounds:** Explore local playgrounds like Asukayama Park, which are free to enter and perfect for kids.
3. **Warner Bros. Studio Tour Tokyo:** A structured, indoor activity for Harry Potter fans, offering a full day of entertainment.

**Recommendation based on Weather:**
*Since the specific Saturday weather forecast was not fully available, I recommend choosing an activity based on the expected conditions. If the forecast suggests rain or poor weather, the **Warner Bros. Studio Tour Tokyo** is the most reliable indoor option. If the weather is clear and sunny, the **Waterfront Handmade Market** or **Asukayama Park** would be ideal for enjoying the outdoors.*
Iterations: 6
Relevant memory:
- Events This Weekend in Tokyo | https://tokyocheapo.com/events/weekend/ | 18 hours ago - This family-friendly handmade market features crafts, vintage goods, and local food vendors along the waterfront. ... Walk through illuminated hiking paths where artworks respond to your presence.
- FREE THINGS TO DO IN TOKYO WITH KIDS – The Tokyo Chapter | https://www.thetokyochapter.com/free-things-to-do-in-tokyo-with-kids/ | April 6, 2026 - Amazing Tokyo Retro Playgrounds I have a gigantic list of retro Tokyo playgrounds here. Most of them are free to enter too. For example ( see the full list for addresses and access details) : ... Asukayama Park in Kita-ku Easiest way to get there with kids? Take the Yamanote to Otsuka Station and then just grab a taxi from the taxi rank for 12 mins! Asukayama Park. Where to eat with kids near Asukayama Park? Just 3 mins walk from the park is an incredible family friendly restaurant called Apronmark.
- The best Tokyo Family-friendly activities 2026 - Free cancellation | GetYourGuide | https://www.getyourguide.com/tokyo-l193/family-friendly-activities-tc1094/ | 2 weeks ago - Warner Bros. Studio Tour Tokyo – The Making of Harry Potter1 day • Skip the line
Trace:
- Iteration 1: web_search
- Iteration 2: web_search
- Iteration 3: get_time
- Iteration 4: web_search
- Iteration 5: fetch_url
fetch_url result from iteration 5
Full payload stored as art:9e963cc08af2b347 (18934 bytes, text/plain; charset=utf-8).
```

### Query C Output

Run 1 command:

```bash
uv run python agent6.py --reset --trace "My mom's birthday is 15 May 2026. Remember that and give me a calendar reminder for two weeks before and on the day."
```

Run 1 output:

```text
Final answer: I have remembered that your mom's birthday is May 15, 2026. I recommend setting a calendar reminder for two dates: May 1, 2026 (two weeks before) and May 15, 2026 (the day of the birthday).
Iterations: 1
Relevant memory:
- My mom's birthday is 15 May 2026.
- The user wants a calendar reminder for two weeks before and on May 15, 2026.
```

Run 2 command, without clearing `state/`:

```bash
uv run python agent6.py --trace "When is mom's birthday?"
```

Run 2 output:

```text
Final answer: Your mom's birthday is May 15, 2026.
Iterations: 1
Relevant memory:
- My mom's birthday is 15 May 2026.
```

### Query D Output

Command:

```bash
uv run python agent6.py --reset --trace "Search for 'Python asyncio best practices', read the top 3 results, and give me a short numbered list of the advice they agree on."
```

Output:

```text
Final answer: Based on the top search results, here is a short numbered list of common best practices and concepts for Python asyncio:

1. **Use `async` and `await` correctly:** Structure your code using `async def` for coroutines and use `await` when calling other awaitable functions to ensure proper execution flow and non-blocking behavior.
2. **Understand the Event Loop:** Recognize that `asyncio` operates on a single-threaded event loop. Tasks must yield control back to the loop (e.g., by awaiting I/O operations) to prevent blocking the entire application.
3. **Manage Tasks and Resources:** Use `asyncio.gather()` or similar constructs to run multiple tasks concurrently. Be mindful of resource management and ensure tasks are properly cancelled or awaited to prevent leaks.
4. **Avoid Blocking Calls:** Never run synchronous, blocking I/O operations (like standard `time.sleep()` or synchronous database calls) directly within an `async` function, as this will halt the entire event loop. Use asynchronous equivalents instead.
Iterations: 4
Relevant memory:
- web_search results: 1. Asyncio best practices - Async-SIG - Discussions on Python.org | https://discuss.python.org/t/asyncio-best-practices/12576 | So I thought it’d be great to catalog some of the best practices and patterns to follow while writing asynchronous code in Python, in order to help guide all developers who are planning to use this awesome feature on how… Published December 16, 2021
2. Python's asyncio: A Hands-On Walkthrough – Real Python | https://realpython.com/async-io-python/ | July 30, 2025 - Explore how Python asyncio works and when to use it. Follow hands-on examples to build efficient programs with coroutines and awaitable tasks.
3. Mastering Python’s Asyncio: A Practical Guide | by Moraneus | Medium | https://medium.com/@moraneus/mastering-pythons-asyncio-a-practical-guide-0a673265cf04 | May 17, 2024 - In Python’s asynchronous programming model, a Future is a low-level awaitable object that represents an eventual result of an asynchronous operation. When you create a Future, you're essentially declaring a placeholder for a result that will be available at some point in the future. Futures are a crucial part of the asyncio library, allowing for fine-grained control over asynchronous operations.
- fetch_url result from iteration 2
Full payload stored as art:11068305ef54c7f3 (6484 bytes, text/plain; charset=utf-8).
- fetch_url result from iteration 3
Full payload stored as art:72b978e2ee61b565 (78056 bytes, text/plain; charset=utf-8).
Trace:
- Iteration 1: web_search
- Iteration 2: fetch_url
- Iteration 3: fetch_url
```

## Proof of Perception (PoP)

Each run dumps every Perception and Decision LLM call to
`state/pop/<run_id>/<layer>_<call>_iter<N>.json`. Each file contains the
prompt (system + user), raw gateway response, and the parsed Pydantic
output. Use these to verify typed contracts end-to-end:

```bash
uv run python agent6.py --reset "your query"
ls state/pop/
```

`state/` is gitignored; copy a clean run's `pop/` directory into the
submission if the assignment requires it checked in.

## Video

YouTube demonstration link: pending.
