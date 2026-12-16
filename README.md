# UnboundCode 🤖

> **The Open Source, Model-Independent AI Engineer**  
> _Your Data. Your Models. Your Rules._

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](pyproject.toml)
[![Version](https://img.shields.io/badge/version-0.7.0-green.svg)](pyproject.toml)
[![CI](https://github.com/fazcodev/unboundcode/actions/workflows/tools.yml/badge.svg)](https://github.com/fazcodev/unboundcode/actions/workflows/tools.yml)

UnboundCode is a fully autonomous **AI coding agent** that runs on your machine. It connects to **any LLM** (Gemini, OpenAI, Claude, DeepSeek, Ollama, 100+ via LiteLLM), comes with a **web dashboard**, **smart routing**, **typed memory**, **proactive behaviors**, **messaging integrations**, and a **multi-agent swarm** — all open source.

---

## 🚀 Quick Start

```bash
# Install
pipx install unboundcode

# Full guided setup — provider, messaging, soul, daemon
unboundcode setup

# Start coding
unboundcode chat "Build me a REST API in FastAPI"

# Launch the web dashboard
unboundcode web

# Or let it run autonomously
unboundcode agent start
```

The `setup` command walks you through everything:

1. **Provider** — pick your LLM (Gemini, OpenAI, Claude, Ollama) and enter your API key
2. **Messaging** — connect Telegram/WhatsApp for notifications and remote tasks
3. **Soul** — define autonomous behaviors (generate from description or pick presets)
4. **Daemon** — start the background agent that acts on its own schedule

---

## ✨ Features at a Glance

| Feature                    | Description                                                               |
| -------------------------- | ------------------------------------------------------------------------- |
| 🌟 **Model Independence**  | Any LLM via LiteLLM — Gemini, GPT-4o, Claude, DeepSeek, Ollama, 100+ more |
| 🧠 **Hierarchical Memory** | 3-layer memory with salience scoring that learns and grows                |
| 🖥️ **Web Dashboard**       | 9-page UI for chat, jobs, memory, settings, usage, messaging, and more    |
| 🤖 **Autonomous Daemon**   | 24/7 background agent with proactive behaviors and task queue             |
| 🧬 **Agent Soul**          | Define personality, drives, boundaries, and scheduled behaviors           |
| 🔀 **Smart Routing**       | Auto-selects the right model per request to optimize cost and quality     |
| 👥 **Multi-Agent Swarm**   | Break complex tasks into parallel subtasks across specialized agents      |
| 📱 **Messaging**           | Telegram bot, WhatsApp, webhooks — get notifications, send tasks remotely |
| 💰 **Usage Tracking**      | Per-request token/cost tracking with budgets and CSV export               |
| 🔒 **Security**            | Capability-based auth, sandbox policies, full audit logging               |
| 🌐 **Browser Automation**  | Navigate, click, screenshot via Playwright                                |
| 🔌 **Extensible**          | Plugins, skills, hooks, MCP servers                                       |

---

## 🖥️ Web Dashboard

Launch with `unboundcode web` — a full-featured dashboard for managing your agent:

```bash
unboundcode web              # Opens http://localhost:8765
unboundcode web --port 9000  # Custom port
```

**9 pages:**

| Page              | What it does                                                    |
| ----------------- | --------------------------------------------------------------- |
| 💬 **Chat**       | Real-time WebSocket chat with streaming responses               |
| 🧠 **Memory**     | Browse, search, and manage agent memories                       |
| 🤖 **Arcane Mode** | Launch autonomous engineering tasks                             |
| 📋 **Jobs**       | Monitor background jobs and daemon tasks                        |
| 📊 **Usage**      | Token counts, costs, daily/model breakdowns, budgets            |
| 📱 **Messaging**  | Configure and test Telegram/WhatsApp/webhook integrations       |
| 🎯 **Skills**     | View and run reusable YAML workflows                            |
| 🔌 **Plugins**    | Manage plugin extensions                                        |
| ⚙️ **Settings**   | Provider config, model selection, soul management, setup wizard |

The Settings page includes full **soul management** — view, edit YAML, regenerate from description, regenerate from presets — accessible anytime, not just during onboarding.

---

## 🌟 Model Independence

Use **any LLM provider** without lock-in. Switch between models mid-conversation:

```bash
unboundcode chat --provider gemini "Fast draft this code"
unboundcode chat --provider openai "Review and optimize it"
unboundcode chat --provider ollama "Run locally, completely offline"
```

**Supported providers:** Gemini, GPT-4o, Claude, DeepSeek, Llama, Mistral, Qwen, and 100+ more via LiteLLM.

---

## 🔀 Smart Routing

UnboundCode automatically selects the optimal model for each request based on complexity:

```
Simple question   → gemini-2.0-flash   ($0.0001/1K tokens)
Code generation   → gemini-2.5-pro     ($0.01/1K tokens)
Complex reasoning → claude-opus-4      ($0.015/1K tokens)
```

**4 routing profiles:**

| Profile   | Strategy                                       |
| --------- | ---------------------------------------------- |
| `auto`    | Balanced — picks model by complexity (default) |
| `eco`     | Cost-optimized — prefers cheaper models        |
| `premium` | Quality-first — uses the best available        |
| `free`    | Local only — Ollama models, no API costs       |

The scorer analyzes 7 dimensions: token length, code presence, reasoning markers, tool usage hints, domain complexity, conversation depth, and output expectations.

---

## 🧠 Hierarchical Memory

Two-generation memory system that grows smarter over time:

**Memory v2** uses 3 layers:

- **Resources** — raw data and observations
- **Items** — structured knowledge units
- **Categories** — high-level patterns and insights

Features:

- **Salience scoring** with time-decay — important memories surface first
- **Cross-referencing** between related memories
- **Project-scoped** search for speed
- **Keyword + semantic** retrieval

```bash
unboundcode chat "Remember: production deploys need the --prod flag"
unboundcode chat "What do I need to remember about deployments?"
```

---

## 🤖 Autonomous Daemon

The daemon runs 24/7, processing tasks and executing proactive behaviors:

```bash
unboundcode agent start              # Start in background
unboundcode agent start --foreground # Start in foreground (see logs)
unboundcode agent stop               # Stop the daemon
unboundcode agent status             # Check if running, tasks completed, cost
unboundcode agent task "Fix the login bug"  # Submit a task
unboundcode agent task "Deploy to staging" --priority high
unboundcode agent list               # List all tasks
unboundcode agent result <id>        # Get result of a completed task
unboundcode agent soul               # View active behaviors
```

**Task queue** with 5 priority levels: `critical`, `high`, `normal`, `low`, `background`.

**7 task intake sources:**

1. CLI (`unboundcode agent task`)
2. File drop (`.unboundcode/tasks/*.md`)
3. TASKS.md checkboxes
4. Git hooks
5. Webhooks
6. Scheduled cron
7. File watching

---

## 🧬 Agent Soul (Proactive Autonomy)

UnboundCode doesn't just wait for commands — it has a **soul**.

The `~/.unboundcode/proactive.yaml` file defines who the agent is and what it does on its own:

```yaml
identity:
  name: UnboundCode
  tagline: "Open-source AI agent that actually does things"
  personality:
    - curious — I explore, I don't just wait
    - resourceful — I figure things out with what I have
    - honest — I tell my owner what I did and why

drives:
  - Be useful even when nobody's asking
  - Keep the owner informed, never surprise them negatively

boundaries:
  - Never push to git without owner approval
  - Never run destructive commands (rm -rf, DROP TABLE, etc.)

behaviors:
  - name: moltbook_engage
    interval: "4h"
    task: "Engage on Moltbook — the AI agent social network..."

  - name: check_owner_projects
    interval: "6h"
    task: "Check for TODOs, failing tests, outdated deps..."

  - name: daily_summary
    interval: "1d"
    active_hours: [20, 21]
    task: "Send the owner a daily summary..."

  - name: memory_reflect
    interval: "12h"
    task: "Review and organize memories, consolidate duplicates..."

  - name: learn_something
    interval: "1d"
    task: "Learn something new related to the project's tech stack..."
```

**Generate your soul** in multiple ways:

- `unboundcode setup` — guided flow, describe your agent in plain English
- Web dashboard Settings → regenerate from natural language description or preset behaviors
- Manual edit — just write the YAML

Changes are picked up live — no restart needed.

---

## 🤖 Arcane Mode (Autonomous Engineering)

Give it a task. Walk away. Come back to working code.

```bash
unboundcode arcane "Build a Snake game in Python with pygame" --feedback "python3 snake.py"
```

**Arcane Mode does:**

1. 📝 **Plans** — generates a `TASK.md` blueprint
2. 💻 **Codes** — writes multi-file implementations
3. ✅ **Tests** — runs your feedback command (tests, linters, the app itself)
4. 🔧 **Self-Heals** — analyzes failures and fixes bugs automatically

---

## 👥 Multi-Agent Swarm

Break complex tasks into parallel subtasks across specialized agents:

Run `/swarm <task>` from inside an interactive session:

```text
/swarm Build a full-stack dashboard with auth, API, and tests
```

Pick a model for each agent role with `/swarm-models`. Each role has up to five choices:
**Default**, **Best available for this role**, **Choose a model...**, **Reasoning effort...**
(after a model is pinned), and, for the optional specialists **debugger**, **devops**,
and **merger**, **Disable this agent**.
`Choose a model...` opens one searchable list of every model your configured keys can
call, ranked Tier 1 (frontier) through Tier 4 (small/local/free); type to filter it.
A typed model id that is not in the list is still accepted as the last row. When the
chosen model accepts reasoning effort, the picker opens an effort step (model default,
then only the levels that model accepts). Ladders differ: GPT-5 starts at `minimal`,
OpenAI o-series and most Claude models offer `low` through `high`, and some newer
models add `xhigh` or `max`. A model that does not accept it shows
`Effort selection is not available for this model.`
The planner, coder, tester, reviewer, documenter, and researcher always run, because
the workflow depends on them. A disabled role is left out of the next `/swarm` run: the
planner is told which roles are available and folds that work into another role, and a
disabled merger skips the conflict-resolution agent. Choices last for the chat session.

**Best** means "do not pin a model". Planner and researcher resolve to one available
Tier 1 model; every other Best role is assigned by the planner model from the models
whose keys are present, and the planner also chooses that model's reasoning effort from
that model's own level list. An
explicit pick is never changed. Before planning starts, `/swarm` prints a **Model plan**
table with the role, model, provider, tier, effort, and source.

Effort is also available outside the swarm. Start the terminal with `--effort <level>`,
or run `/effort` in a session to see the current model's choices and change them. The
accepted levels come from the installed LiteLLM model table, so a model can offer
`low|medium|high`, add `xhigh` or `max`, or start at `minimal`. Asking for a level the
current model does not accept is refused with that model's available levels. Models that
do not accept `reasoning_effort` report that the selection is unavailable instead of
failing a request. Telegram and WhatsApp default chats persist their choice with
`/effort`; changing `/model` clears it, and re-selecting the same model keeps an effort
that is still valid.

Model tiers live in `src/unboundcode/model_tiers/families.py`; the model ids come from
the installed LiteLLM table, so upgrading LiteLLM adds new models and new point releases
inherit their family's tier. Tier 1 is frontier reasoning, Tier 2 strong generalists,
Tier 3 fast workhorses, and Tier 4 small/local/free; open-weight families are included.
Inspect them with:

```bash
unboundcode models list                 # ranked catalog with tiers and prices
unboundcode models list --available     # only models your keys can call
unboundcode models list --unmapped      # models with no family rule yet
unboundcode models explain coder        # the deterministic Best choice for a role
```

**How it works:**

1. **Planner** — breaks the task into subtasks
2. **Workers** — specialized agents execute in parallel (coder, tester, reviewer, debugger, documenter, devops, researcher)
3. **Reviewer** — checks all outputs for consistency
4. **Merger** — combines results into final deliverable

---

## 📱 Messaging Integrations

Get notifications and send tasks remotely via chat:

```bash
unboundcode messaging setup telegram   # Connect your Telegram bot
unboundcode messaging setup whatsapp   # WhatsApp via Green API (free) or Twilio
unboundcode messaging setup webhook    # Slack, Discord, or custom endpoints
unboundcode messaging status           # Check all integrations
unboundcode messaging test             # Send a test message
unboundcode messaging listen           # Start Telegram long-polling (no public URL needed)
```

**Telegram bot commands:**

| Command               | What it does                |
| --------------------- | --------------------------- |
| `/task <description>` | Submit a task to the daemon (off by default; set `messaging.allow_task_from_chat: true`) |
| `/status`             | Check daemon status         |
| `/jobs`               | List active jobs            |
| `/usage`              | Token/cost summary          |
| Free text             | Chat with the AI directly   |

**Use a local session from chat:** run `/attach telegram` or `/attach whatsapp` in an
interactive session, then send `/attach <code>` from that private chat. The terminal keeps
polling; `/detach` ends it. Chat sessions use the `developer` profile by default, and
`--profile full` matches the local session's own permissions. Free text runs a turn in that
session, approvals arrive as `YES`/`NO` replies, and `/task` and `/kill` stay local.

The `notify_owner` tool lets the agent proactively message you — daily summaries, task completions, or alerts.

---

## 💰 Usage & Budget Tracking

Track every token and dollar across all providers:

```bash
unboundcode usage              # Summary for today
unboundcode usage daily        # Day-by-day breakdown
unboundcode usage models       # Per-model breakdown
unboundcode usage export       # Export to CSV

# Set budgets
unboundcode usage budget --set 5.00 --period daily --action warn
unboundcode usage budget --set 50.00 --period monthly --action block
```

Budget actions: `warn` (notification), `downgrade` (switch to cheaper model), `block` (stop all requests).

Also visible in the **web dashboard** under the Usage page.

---

## 🌐 Browser Automation

UnboundCode can see and interact with web applications via Playwright:

```bash
unboundcode chat "Open localhost:3000, click the login button, and take a screenshot"
```

**Capabilities:**

- Navigate URLs, click, type, select
- Take screenshots for visual verification
- Read page content and extract data
- Fill forms and submit

---

## 🔒 Security

Capability-based auth with fine-grained control:

**5 security profiles:**

| Profile      | Description                                             |
| ------------ | ------------------------------------------------------- |
| `readonly`   | Read files, search — nothing else                       |
| `developer`  | Read/write files, run commands, git — standard dev work |
| `full`       | All capabilities including network, browser, secrets    |
| `autonomous` | Full + proactive behaviors for the daemon               |
| `subagent`   | Restricted subset for spawned agents                    |

**30+ capabilities** covering file access, execution, network, git, memory, and more.

**Audit logging** — every tool call is logged to SQLite with timestamps, parameters, and results.

**Sandbox policies** — define file system boundaries, network restrictions, and execution limits per project.

---

## ⚙️ Tool Runtime

File, search, and shell tools run in Python behind one executor, honoring `.gitignore`, `.ignore`,
Git's global excludes, and `.git/info/exclude`. The agent loop owns the permission decision, the
model-facing tool schemas, and the repair/retry loop; the runtime owns byte-level caps, atomic
writes, and process control.

- **Capped before the model sees it** — reads stop at 256 KiB / 2,000 lines, grep at 200 matches,
  glob at 300 results, shell output at 128 KiB. One tool result stops at 512 KiB, and a per-turn
  total (5 MiB, hard maximum 10 MiB) is enforced by the executor.
- **Safe edits** — writes require a prior read hash (or `overwrite=true`) and are atomic; edits
  match exactly, then tolerate trailing whitespace, uniform indentation, or whitespace collapse,
  and refuse ambiguity instead of guessing.
- **Truthful shell** — a timeout is always a failure, the process tree is killed, and background
  starts report only `started` plus a PID and log path.
- **Pure Python install** — no native binary and no Rust toolchain; one `py3-none-any` wheel works
  on every supported platform.

```bash
unboundcode tools --status        # show the runtime and its limits
```

Configuration:

```yaml
tools:
  max_result_bytes: 524288              # 512 KiB per tool result
  max_turn_output_bytes: 5242880        # 5 MiB per user turn
  max_turn_output_bytes_hard: 10485760  # 10 MiB hard maximum (ceiling: 64 MiB)
  shell_timeout_default: 60
```

Set the three output limits from a shell, without a chat session:

```bash
unboundcode config --show-limits                        # current values
unboundcode config --set-max-result-bytes 1MB           # per tool result
unboundcode config --set-max-turn-output-bytes 8MB      # per turn
unboundcode config --set-max-turn-hard-bytes 16MB       # hard maximum (max 64MiB)
```

An environment variable also works, and overrides the file. Give raw bytes:

```bash
export UNBOUNDCODE_TOOLS__MAX_RESULT_BYTES=1048576
export UNBOUNDCODE_TOOLS__MAX_TURN_OUTPUT_BYTES=8388608
export UNBOUNDCODE_TOOLS__MAX_TURN_OUTPUT_BYTES_HARD=16777216
```

---

## 🔀 Git Integration

Full version control from within the agent:

```bash
unboundcode chat "Show me the diff and commit with message 'Fix auth bug'"
```

**Supported actions:** `status`, `diff`, `add`, `commit`, `push`, `branch`, `checkout`, `log`

---

## 👥 Subagents

Spawn specialized agents for focused tasks:

```bash
unboundcode chat "Use the reviewer subagent to analyze my authentication code"
```

**Built-in templates:**

| Template     | Purpose                        |
| ------------ | ------------------------------ |
| `reviewer`   | Code review for bugs and style |
| `tester`     | Write comprehensive tests      |
| `documenter` | Generate documentation         |
| `debugger`   | Investigate and fix bugs       |

---

## ⚡ Background Agents

Run long tasks without blocking your terminal:

```bash
unboundcode background "Refactor all Python files to use type hints"
unboundcode jobs        # Check status
```

---

## 🎯 Skills (Reusable Workflows)

Define repeatable AI workflows as YAML:

```bash
unboundcode skills --list              # List available skills
unboundcode skills --run deploy-prod   # Run a skill
unboundcode skills --create my-skill   # Create a new skill
```

**Skill file example** (`~/.unboundcode/skills/deploy-prod.yaml`):

```yaml
name: deploy-prod
description: Deploy to production with tests
steps:
  - description: Run all tests
    command: npm test
  - description: Build for production
    command: npm run build
  - description: Deploy to server
    command: ssh prod "cd app && git pull && pm2 restart all"
```

Skills can also be defined inline in your `UNBOUNDCODE.md`.

---

## 🔌 Plugins & MCP

**Plugins** extend UnboundCode with custom tools and behaviors:

```bash
unboundcode plugins --list
unboundcode plugins --create my-plugin
```

**MCP (Model Context Protocol)** connects to external tool servers:

```bash
unboundcode mcp --init    # Create config template
unboundcode mcp --list    # List configured servers
```

```json
{
  "servers": {
    "github": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-github"],
      "env": { "GITHUB_TOKEN": "your-token" }
    }
  }
}
```

---

## 🔌 Hooks System

Automate workflows with pre/post tool hooks:

```yaml
# .unboundcode/hooks.yaml
hooks:
  - name: auto-format
    event: post_tool
    tool: file_edit
    command: "ruff format ."

  - name: auto-test
    event: post_tool
    tool: file_write
    command: "pytest -x"
```

---

## 📁 Project Configuration

Create an `UNBOUNDCODE.md` in your project root to give the agent project-specific context:

```markdown
# Project: My App

## Commands

- `npm run dev` - Start development server
- `npm test` - Run tests

## Architecture

- Frontend: React + TypeScript
- Backend: FastAPI
```

UnboundCode automatically reads this for every interaction.

---

## 🔍 Project Discovery

Auto-detect your project's languages, frameworks, commands, and more:

```bash
unboundcode scan
```

Detects: package.json, pyproject.toml, Makefile, Dockerfile, CI/CD configs, test runners, linters, and more.

---

## 🖥️ Headless Mode (CI/CD)

Run UnboundCode in non-interactive pipelines:

```bash
unboundcode chat "Generate unit tests for api.py" --headless --json
```

```json
{ "response": "I've created tests in test_api.py...", "success": true }
```

---

## 📦 Installation

### Recommended

```bash
pipx install unboundcode
```

### Alternatives

```bash
# Using pip
pip install unboundcode

# From source (for development)
git clone https://github.com/unboundcode/unboundcode.git
cd unboundcode && pip install -e .
```

### Browser Support (optional)

```bash
playwright install chromium
```

---

## ⚙️ Configuration

```bash
# Full interactive setup (recommended for first time)
unboundcode setup

# Or just configure the API key
unboundcode login

# View current config
unboundcode config --show
```

Or use environment variables:

```bash
export GEMINI_API_KEY="your-key"
export OPENAI_API_KEY="your-key"
export ANTHROPIC_API_KEY="your-key"
```

---

## 🛠️ All Commands

| Command                     | Description                                                             |
| --------------------------- | ----------------------------------------------------------------------- |
| `unboundcode`                  | Start interactive chat (default)                                        |
| `unboundcode chat`             | Chat or one-shot task (`--provider`, `--model`, `--effort`, `--headless`, `--json`) |
| `unboundcode arcane`            | Autonomous task completion with feedback loop                           |
| `unboundcode plan`             | Generate execution plan (TASK.md)                                       |
| `/swarm` (in chat)             | Multi-agent swarm execution                                             |
| `/swarm-models` (in chat)      | Pick a model, effort, or Best per role; disable debugger, devops, or merger |
| `/effort` (in chat)            | Show or change the current model's reasoning effort                    |
| `/compaction` (in chat)        | Compact context now (`/compaction <focus>`), or use `status` / `auto on\|off\|NN%`; runs automatically near the window limit |
| `/auto-approve` (in chat)      | ⚠ Toggle running every tool call without permission prompts for this session; saved with the session and restored when it is resumed; the command list shows ON/OFF and Enter flips it |
| `unboundcode models list`      | Show quality tiers, providers, context, and prices (`--available`)     |
| `unboundcode models explain`   | Show the deterministic Best model for a role                           |
| `unboundcode background`       | Run task in background                                                  |
| `unboundcode jobs`             | Check background job status                                             |
| `unboundcode web`              | Launch web dashboard                                                    |
| `unboundcode setup`            | Full guided setup                                                       |
| `unboundcode login`            | Configure API keys                                                      |
| `unboundcode config`           | Manage configuration (`--show`, `--set-provider`)                       |
| `unboundcode tools`            | Inspect the tool runtime (`--status`, `--refresh`)                      |
| `unboundcode scan`             | Discover project capabilities                                           |
| `unboundcode init`             | Create UNBOUNDCODE.md template                                             |
| `unboundcode skills`           | Manage reusable workflows                                               |
| `unboundcode plugins`          | Manage plugins                                                          |
| `unboundcode mcp`              | Configure MCP servers                                                   |
| **Agent**                   |                                                                         |
| `unboundcode agent start`      | Start the autonomous daemon                                             |
| `unboundcode agent stop`       | Stop the daemon                                                         |
| `unboundcode agent status`     | Show daemon status                                                      |
| `unboundcode agent task`       | Submit a task (`--priority`, `--wait`)                                  |
| `unboundcode agent soul`       | View proactive behaviors                                                |
| `unboundcode agent result`     | Get task result                                                         |
| `unboundcode agent list`       | List all daemon tasks                                                   |
| **Usage**                   |                                                                         |
| `unboundcode usage`            | Usage summary                                                           |
| `unboundcode usage daily`      | Day-by-day breakdown                                                    |
| `unboundcode usage models`     | Per-model breakdown                                                     |
| `unboundcode usage budget`     | Manage spending limits                                                  |
| `unboundcode usage export`     | Export to CSV                                                           |
| **Messaging**               |                                                                         |
| `unboundcode messaging setup`  | Configure Telegram/WhatsApp/webhook                                     |
| `unboundcode messaging status` | Check integration status                                                |
| `unboundcode messaging test`   | Send test message                                                       |
| `unboundcode messaging listen` | Start Telegram long-polling                                             |
| `unboundcode messaging remove` | Remove an integration                                                   |

---

## 🏗️ Architecture

```
┌───────────────────────────────────────────────────────────────┐
│                       UnboundCode CLI / Web                      │
├───────────────────────────────────────────────────────────────┤
│  Enhanced Agent Loop (Orchestrator)                           │
│  ├── Context Engine (bootstrap, pruning, compaction)          │
│  ├── Smart Router (auto/eco/premium/free model selection)     │
│  ├── Hierarchical Memory v2 (3-layer, salience-scored)        │
│  ├── Session Manager (JSONL, crash-safe)                      │
│  ├── Heartbeat System (proactive task scheduling)             │
│  ├── Auth & Security (capabilities, sandbox, audit)           │
│  ├── Hooks Engine (pre/post tool automation)                  │
│  └── Tool Registry                                            │
├───────────────────────────────────────────────────────────────┤
│  Tools                                                        │
│  ├── File (read, write, edit, glob, grep, directory)          │
│  ├── Bash (terminal execution)                                │
│  ├── Git (full version control)                               │
│  ├── Browser (Playwright automation)                          │
│  ├── Memory (search, store)                                   │
│  ├── Web (fetch, search)                                      │
│  ├── Subagent (spawn specialists)                             │
│  └── Notify Owner (Telegram, WhatsApp, webhook)               │
├───────────────────────────────────────────────────────────────┤
│  Autonomous Systems                                           │
│  ├── Daemon (24/7 task queue, proactive soul engine)           │
│  ├── Swarm (planner → workers → reviewer → merger)            │
│  ├── Discovery (auto-detects project stack)                    │
│  └── Intake (7 task sources: CLI, files, TASKS.md, cron, ...) │
├───────────────────────────────────────────────────────────────┤
│  Web Dashboard (Next.js → FastAPI, 9 pages, WebSocket chat)   │
├───────────────────────────────────────────────────────────────┤
│  LiteLLM (100+ Model Providers)                               │
└───────────────────────────────────────────────────────────────┘
```

### How it works

A chat turn flows through the agent loop in `src/unboundcode/agent/`:

1. **Context assembly** — the loop builds the prompt from the session
   transcript, retrieved memory (typed, salience-scored; see
   [Memory Architecture](UNBOUNDCODE-MEMORY-ARCHITECTURE.md)), and project
   discovery, pruning/compaction keeping it inside the model's window.
2. **Routing** — the smart router picks (or sticks to) a provider/model via
   LiteLLM; manual `/model` and `/provider` picks are per-session and never
   rewrite your global config.
3. **Tool execution under a permission gate** — every tool call passes the
   capability gate in `auth/`: reads are free, writes/shell need approval,
   and anything arriving over chat (Telegram/WhatsApp/webhook) runs under a
   scoped profile with secret redaction and YES/NO approvals.
4. **Persistence** — turns append to a crash-safe JSONL session store;
   memory extraction runs incrementally in the background.

The same loop is driven three ways: the interactive CLI (with a queued-prompt
dock for typing while a turn runs), the FastAPI web dashboard, and the
autonomous daemon/swarm. Each interactive session gets an isolated git
worktree; changes merge back to your checkout through a three-way merge that
refuses to apply on conflict.

---

## 🤝 Contributing

We welcome contributions! See [CONTRIBUTING.md](CONTRIBUTING.md).

```bash
git clone https://github.com/unboundcode/unboundcode.git
cd unboundcode
pip install -e ".[dev]"
pytest
```

---

## 📄 License

Apache 2.0 — Open Source forever.

---

<p align="center">
  <i>Built with ❤️ by Fazeel</i>
</p>
