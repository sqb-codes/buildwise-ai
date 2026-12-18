# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 1. Project Overview

- **Purpose:** BuildWise AI is a command-line engineering document assistant for the fictional Orion Industrial Complex (OIC). It answers questions by retrieving cited evidence from a synthetic training dataset in `documents/`.
- **Capabilities:**
  - Look up equipment tags.
  - Look up technical queries (TQs) and what their status codes mean.
  - Keyword-search the project documents.
  - Answer with citations (document ID, revision, section and page, or sheet and row).
  - Flag discrepancies and missing information for human review.
- **Primary users:** engineering and project professionals (per `prompts/system_prompt.txt`). The dataset is for training only (`documents/README_DATASET.md`).
- **Expected behavior:** the dataset contains **deliberate defects**:
  - P-204 datasheet MAWP is 16 bar(g), but the project spec requires 20 bar(g).
  - The ST-033 pressure rating is missing.
  - The P-204 vendor drawing is missing.
  - The P-204 material certificate is pending.

  The correct response is to cite sources, flag the conflict or gap, and request human review. Never decide which value governs, invent a value, or approve changes.

## 2. Technology Stack

- **Python 3.10+.** Uses `X | None` syntax; the local interpreter is 3.15.2. The virtualenv lives outside the repo at `../bech-env`.
- **Frameworks:** no web or agent framework. The agent loop is hand-built on the `anthropic` SDK. Do not introduce LangChain or LangGraph.
- **Libraries** (`requirements.txt`):
  - `anthropic` (Messages API and tool use)
  - `pydantic` v2 (tool result and finding schemas)
  - `pypdf` (PDF text)
  - `openpyxl` (XLSX)
  - `python-dotenv` (loads `.env`)
  - `defusedxml` (not imported; openpyxl uses it automatically to harden XML parsing)
- **Dev libraries** (`requirements-dev.txt`, includes `requirements.txt`): `pytest`, and `httpx2` (the SDK's HTTP library, imported directly by `tests/test_claude_client.py`).

## 3. Architecture

- **Frontend:** none. `app.py` is a terminal REPL: `/reset` clears history, and `exit` or `quit` leaves.
- **API:** there are no HTTP routes or endpoints. The only external integration is the Anthropic API.

### Request flow

In `single` mode (the default): `app.py` → `BuildWiseAgent.chat()` → `ClaudeClient.create_message()` → on `tool_use`, `execute_tool()` → tool handler → `DocumentStore` → Pydantic result → JSON `tool_result` → back to Claude. The loop repeats up to `MAX_TOOL_ROUNDS` times.

In `supervisor` mode: `app.py` → `SupervisorAgent.chat()` → delegation tool → `SpecialistAgent.run()` → its own `BuildWiseAgent` with one engineering tool → verified `SpecialistReport` → `DelegationResult` → back to the supervisor.

### Components

| Area | File(s) | Responsibility |
|---|---|---|
| Agent loop | `core/buildwise_agent.py` | `run(goal)` returns a frozen Pydantic `RunResult` (`status`: `completed`, `needs_review` (reserved, never set yet), `budget_exhausted`, `truncated`, `refused`, `paused` or `error`; `answer`, `rounds`, `tool_calls`, `input_tokens`, `output_tokens`, cache breakdown, `elapsed_s`, `stop_reason`, `stop_detail`); `chat(goal)` wraps it and returns only `answer`. Only `status == "completed"` commits history. `RunBudget(max_rounds, max_seconds, max_total_tokens)` is checked before every API call: no room for one more call returns `budget_exhausted`, room for one call but not two forces a text-only final round (`stop_detail` names the limit). Per-call cost is estimated from the slowest call and the last call's tokens. Input tokens = `input_tokens` + `cache_creation_input_tokens` + `cache_read_input_tokens`. Pass `max_tool_rounds` (rounds only, no time or token limit) or `budget`, not both; `clock` is injectable for tests. `tools` and `tool_executor` are optional constructor arguments that default to `BUILDWISE_TOOLS` and `execute_tool`. Works on a copy of history and commits it only on a non-empty final answer. API errors (raised as `RuntimeError`), truncation (`max_tokens`, `model_context_window_exceeded`), `refusal`, `pause_turn` and budget exhaustion leave history unchanged. All tool results from one turn go back in a single user message. Results with `status == "error"` get `is_error: True`. The last round (from round 2 on) sends `tool_choice: none` to force a text answer. Committed history is trimmed to `max_history_turns` whole turns, never splitting a `tool_use` from its `tool_result`. Does not import `config`; settings come in through the constructor. |
| LLM client | `core/claude_client.py` | `create_message()` is the single Messages API entry point. It maps each `anthropic.APIError` to a user-safe `RuntimeError`, chained to the original exception. In `API_ERROR_MESSAGES`, subclasses must come before their parents. The SDK client uses `timeout=60, max_retries=2`. `cache_system=True` (used by the agent) marks the system prompt with `cache_control`, caching tools + system. |
| Tool registry | `tools/tools_definition.py` (`BUILDWISE_TOOLS`) | JSON schemas that Claude sees. |
| Tool executor | `core/tool_executor.py` | `ToolRegistry(tools, handlers)` holds one allowlist: schemas, handlers, required arguments, and `execute()`. `DEFAULT_REGISTRY` holds the BuildWise tools; `execute_tool()`, `TOOL_HANDLERS` and `REQUIRED_ARGUMENTS` are aliases of it, used by the agent and the MCP server. A specialist agent gets its own set with `BuildWiseAgent(..., tools=registry.tools, tool_executor=registry.execute)`. Required arguments come from the schemas. It rejects unknown tools, inputs whose keys don't exactly match `required`, and empty or non-string values. Handler exceptions are logged locally, and Claude gets a generic error. `ToolRegistry` raises when it is built if its handlers and schemas list different tools, or if a schema name repeats. |
| Tools | `tools/equipment_tools.py`, `query_tools.py`, `document_tools.py` | Validate input format, query the store, and return `<X>Result(...).model_dump()`. |
| Schemas | `schemas/document_models.py` | `SourceReference` with its computed `citation`, `DocumentChunk`, and the result models. `status` is one of `found`, `not_found`, `invalid_input` or `error`. |
| Untrusted content | `core/untrusted_content.py` | `encode_untrusted()`, `escape_tags()`, `extract_json_object()`, and `parse_model_output()` (which raises a user-safe `RuntimeError`). `engineering_workflow.py` re-exports the old names. |
| Specialist reports | `schemas/specialist_report.py`, `core/report_validation.py` | `SpecialistReport` (`complete`, `partial`, `no_evidence` or `failed`) holds `CitedFact`s. `verify_report()` keeps a fact only if its citation matches a citation rebuilt from a `source` object in that specialist's own `RunResult.tool_calls[*].result`; `tool_input` is ignored. It removes unsupported facts, downgrades the status, and forces human review when facts were removed, when there are discrepancies or gaps, or when status is `no_evidence`/`failed`. `validate_specialist_output()` never raises; invalid output becomes a `failed` report. Not wired in yet. |
| Specialists | `core/specialists.py`, `prompts/specialists/*.txt` | `AgentSpec` (name, prompt file, `ToolRegistry`, model, max tool rounds) and `SpecialistAgent`. Three specs, each with one tool from `DEFAULT_REGISTRY.subset()`: equipment, technical query and document (4 rounds; the others 3). `model=None` uses `CLAUDE_MODEL`. Each `run(task)` builds a new `BuildWiseAgent` (fresh history), wraps the task as `<task>` + `encode_untrusted()`, and returns a `SpecialistResult` holding a verified `SpecialistReport`. It never raises for API, stop-reason or report failures; those become `failed` reports. Used by the supervisor. |
| Supervisor | `core/supervisor.py`, `tools/delegation_tools.py`, `prompts/supervisor_prompt.txt` | `SupervisorAgent` wraps a `BuildWiseAgent` whose only tools are `ask_equipment_specialist`, `ask_tq_specialist` and `ask_document_specialist` (each takes `task`, at most 1000 characters). Delegations run one after another; later rounds can delegate follow-ups. Each handler returns a `DelegationResult`: `found`, `not_found`, `invalid_input` or `error` (error is used for `failed`). Removed facts are passed as a count only, never as text. `CallBudget` and `BudgetedClaudeClient` count every API call in one request, from the supervisor and the specialists. A client's last allowed call is sent with `tool_choice: none`. Specialists keep 1 call back for the supervisor, and a delegation is skipped when fewer than 2 calls are available. When any report needs review, the answer gets a `Human review required: flagged by …` line; history is not changed. It has the same `chat`, `clear_history` and `get_history` as `BuildWiseAgent`. |
| Prompt | `prompts/system_prompt.txt` via `prompt_loader.py` | Guardrails and citation format. Tool results are treated as untrusted data. `load_prompt(path)` loads any prompt file. A missing prompt raises `FileNotFoundError`; an empty one raises `ValueError`. |

### Document processing (`document_engine/`)

- **`loaders.py`:**
  - PDFs become one chunk per numbered section per page. Text at the top of a page that continues the previous page's section keeps that section number.
  - It parses `Document ID: … Revision: …`, strips the page boilerplate and the training notice, and tags every chunk in a document with its equipment tag. A document gets a tag only if it has an identification table; today that is the datasheet and the QA report (P-204).
  - XLSX files become one chunk per row, with header→value `fields`. Duplicate headers get a suffix (`Status (2)`).
  - Hostile-file limits: 500 PDF pages, 10,000 rows per sheet, 5,000 chunks per file, and 100 MB total uncompressed XLSX size (checked with `zipfile` before openpyxl). Deliberate refusals raise `DocumentRejectedError`, whose message is safe to show.
  - `TAG_PATTERN` (`[A-Z]{1,3}-[0-9]{2,4}`) is defined here once and imported by `tools/equipment_tools.py`.
- **`store.py`:**
  - An in-memory TF-IDF keyword index, with no embeddings. `search()` is the only method to change for a vector backend.
  - `find_by_tag()` matches whole tokens only (`P-204` ≠ `P-2045`).
  - `find_row()` finds an exact sheet row.
- **Store lifecycle:**
  - `get_document_store()` is an `lru_cache` singleton over `config.DOCUMENTS_DIR`. `app.py` builds it at startup so dataset problems fail early.
  - Unreadable or oversized (>20 MB) files, symlinks and files resolving outside the folder go into `load_errors` instead of aborting. `load_errors` holds only user-safe reasons (`app.py` prints them); raw exceptions are logged.
  - Only files directly in the folder are loaded, not subfolders.
- **Citation formats:** `OIC-ME-DS-204 Rev A §2, p.1` for PDFs, and `06_Technical_Query_Register / TQ_Register row 2` for spreadsheets.

### Not wired into `app.py`

- `core/engineering_workflow.py`: two-stage extract → `EngineeringFindings` → report, using `prompts/extraction_prompt.txt` and `report_prompt.txt`. The user task and source text are JSON-encoded inside XML-style tags; malformed output raises a user-safe `RuntimeError`.
- `core/model_router.py`: keyword-based Haiku/Sonnet/Opus routing, imported nowhere.
- `core/conversation_manager.py`: imported nowhere.
- Root `claude_client.py` and `tools/calculation_tools.py` are empty.

## 4. Development Guidelines

- **Adding a tool:** keep three things in sync:
  - the schema in `BUILDWISE_TOOLS`,
  - the entry in `TOOL_HANDLERS`,
  - the handler's keyword arguments, which must equal the schema's `required` list.

  Return a Pydantic result model with the standard `status` values. `not_found` messages must tell Claude not to infer values.
- **Calling the API:** route every Messages API call through `ClaudeClient.create_message()`. Don't call `anthropic` directly.
- **Data access:** reuse `get_document_store()`, `query_terms()`, and `to_excerpt()`, `to_record()` and `truncate()` (in `tools/document_tools.py`). Don't re-read files from a tool.
- **Behavior and wording:** many behavior and wording rules live in `prompts/system_prompt.txt`. Check it before changing code.
- **Dependencies:** don't add any unless they are needed.
- **Comments:** comment only non-obvious logic, matching the existing style.
- **Scope:** keep changes scoped to the task.

## 5. Testing and Verification

```bash
source ../bech-env/bin/activate
pip install -r requirements-dev.txt
python app.py

pytest                                   # offline: 380 pass, 3 live tests skipped
pytest tests/test_tools.py::test_equipment_lookup_unknown_tag_is_not_found   # single test
RUN_LIVE_TESTS=1 pytest -m live          # 3 tests in tests/test_agent_live.py; real API calls via .env

python -m tests.test_claude_tool_selection   # script, one live API call (not collected by pytest)
python -m tests.evaluate_prompts             # script, live API calls; exits 1 if any case fails
```

- `pytest.ini` sets `pythonpath = .` and `testpaths = tests`, so imports are top-level (`from core...`).
- Offline tests use `FakeClaudeClient` and `make_message()` from `tests/conftest.py`. These script responses from text strings or `(id, name, input)` tool-use tuples and record requests. The `document_store` fixture loads the real `documents/`.
- Mark tests that call the API with `@pytest.mark.live`.
- No linter, formatter or type checker is configured.
- **After any code change, run `pytest` and confirm it passes.** Run the live tests when you change prompts, tool schemas or agent behavior.

## 6. Security Guidelines

- **Secrets:** `.env` holds `ANTHROPIC_KEY` and is git-ignored (`.env`, `.env.*`). `.claude/settings.local.json` denies reading `.env`. Never read, print or commit it, and never hard-code keys.
- **Input validation happens twice:**
  - first in `execute_tool` (allowlist, exact keys, non-empty strings),
  - then in each handler (format regex and length limits).

  Keep both layers when adding tools.
- **Prompt injection:** document content and tool results are untrusted data. Keep the system prompt's instruction to ignore embedded instructions. `engineering_workflow.py` JSON-encodes the user task and source text, and escapes `<`, for the same reason.
- **Errors:** don't expose stack traces, paths or credentials to Claude or the user. Follow the existing patterns: a generic tool error in the executor and a user-safe `RuntimeError` in the client.
- **Logging:** `execute_tool` logs up to 200 characters of tool input at INFO. Every `BuildWiseAgent.run()` (supervisor and specialists included) logs exactly one INFO `agent_run_summary {json}` record, also in `extra={"run_summary": ...}`: `run_id` (also on `RunResult`), status, stop detail and reason, `error_type` for raised exceptions (re-raised; `stop_detail` `exception` or `cancelled`), rounds, tool count, allowlisted tool names, tool error count, tokens (`input_tokens` already includes the cache counts) and `elapsed_s`. It never includes the goal, answer, tool inputs or results. Per-round details stay at DEBUG. `LOG_LEVEL` applies only to project loggers; `anthropic`, `httpx`, `httpx2` and `httpcore` stay at WARNING or higher because they can log request bodies. Don't add logging of full user messages or API keys.
- **Auth:** there is no authentication or authorization layer.

## 7. Important Project Constraints

- **`config.py` raises at import** if `ANTHROPIC_KEY`, `CLAUDE_MODEL`, `CLAUDE_HAIKU_MODEL`, `CLAUDE_SONNET_MODEL` or `CLAUDE_OPUS_MODEL` is missing.
  - `tests/conftest.py` injects dummy values unless `RUN_LIVE_TESTS=1`.
  - `get_document_store()` imports `config` lazily so `document_engine` works without API settings. Keep it that way.
- **Optional environment variables:**
  - `BUILDWISE_DOCUMENTS_DIR`
  - `LOG_LEVEL` (default `WARNING`; must be a standard level name)
  - `MAX_TOOL_ROUNDS` (default 5; below 1 raises, above 10 is clamped to 10)
  - `MAX_TOKENS` (default 2000)
  - `MAX_HISTORY_TURNS` (default 10)
  - `BUILDWISE_MODE` (`single`, the default, or `supervisor`; any other value raises)
  - `MAX_API_CALLS_PER_REQUEST` (default 15; supervisor mode only; below 1 raises)
  - `MAX_RUN_SECONDS` (default 120) and `MAX_RUN_TOKENS` (default 50000): single mode only; below 1 raises
- **Dataset coupling:** `technical_query_lookup` hard-codes the sheets `TQ_Register` and `Status_Codes` and the columns `TQ_ID`, `Status` and `Meaning`. Don't rename them or "fix" the deliberate dataset defects; tests and prompts depend on them.
- **Tag pattern:** `TAG_PATTERN` lives in `document_engine/loaders.py`; `tools/equipment_tools.py` imports it. Change it in one place only.
- **Limits:**

  | Limit | Value |
  |---|---|
  | Tag and TQ argument length | 20 characters |
  | Search query length | 200 characters |
  | Excerpt length | 800 characters |
  | Search results | 5 |
  | Equipment lookup matches | 25 |
  | Spreadsheet field value in tool output | 200 characters |
  | File size | 20 MB |
  | Output tokens (`MAX_TOKENS`) | 2000 |
  | `request_tool_selection` max tokens | 1024 |

- **Model and history:** the agent always uses `CLAUDE_MODEL` (the router is not wired in). Committed history is trimmed to the last `MAX_HISTORY_TURNS` user turns and sent in full every turn.
- **Git:** the git repo root is this project folder. `.gitignore` excludes `.claude/`, so local agents and settings are not committed.

### Known unresolved issues (do not fix unless asked)

- None currently.

## 8. Compact Instructions

When compacting context, preserve:

- **Architecture:**
  - the hand-built agent loop with history committed only on success,
  - the single `create_message()` entry point,
  - the tool allowlist with arguments derived from the schemas,
  - the Pydantic result statuses,
  - the cited-chunk document engine with TF-IDF search,
  - the lazy `config` import.
- **Constraints:**
  - the deliberate dataset defects and the cite/flag/escalate behavior,
  - hard-coded sheet and column names,
  - the single shared `TAG_PATTERN`,
  - size and token limits,
  - `.env` must never be read.
- **Open issues:** none currently.
- **Testing:** `pytest` must pass after changes, and live tests are opt-in via `RUN_LIVE_TESTS=1 pytest -m live`.
