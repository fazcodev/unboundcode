# UnboundCode ◈

> **A free, open-source AI coding agent that runs on your machine.**
> _Your data. Your models. Your rules._

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](pyproject.toml)
[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](pyproject.toml)
[![Version](https://img.shields.io/badge/version-0.7.0-green.svg)](pyproject.toml)
[![CI](https://github.com/fazcodev/unboundcode/actions/workflows/tools.yml/badge.svg)](https://github.com/fazcodev/unboundcode/actions/workflows/tools.yml)

UnboundCode is an AI coding agent that runs in your terminal and in your browser. It can read code, write files, run commands, and finish long tasks with little help.

It works with many AI providers: Gemini, OpenAI, Claude, DeepSeek, Ollama, and more. You can switch models at any time. It also has a local web dashboard, typed memory, smart routing, chat app support, and a multi-agent swarm. All of it is open source.

---

## 🚀 Quick Start

```bash
# Install (the "web" extra adds the dashboard)
pipx install "unboundcode[web]"

# Full guided setup: provider, messaging, soul, daemon
unboundcode setup

# Start a chat
unboundcode chat "Build a REST API with FastAPI"

# Open the local web dashboard (http://localhost:8765)
unboundcode web

# Or start the background agent
unboundcode agent start
```

The `setup` command has four steps:

1. **Provider** — pick an AI provider and enter your API key. Ollama needs no key.
2. **Messaging** — connect Telegram, WhatsApp, or a webhook. You can skip this.
3. **Soul** — describe what the agent should do on its own, or pick preset behaviors. You can skip this.
4. **Daemon** — start the background agent. You can skip this.

In a new folder, the first interactive chat asks if you trust the folder. A trusted folder can load its `UNBOUNDCODE.md`, skills, repo memory, hooks, and language servers. The answer defaults to No. See [Trusted folders](#trusted-folders).

---

## ✨ Features at a Glance

| Feature | What it does |
| --- | --- |
| **Model freedom** | Use Gemini, OpenAI, Claude, DeepSeek, Ollama, or any provider that LiteLLM supports. |
| **Typed memory** | Stores facts in global, project, and file scopes. Finds them with full-text and local semantic search. |
| **Web dashboard** | A local 9-page app for chat, memory, jobs, settings, usage, and more. |
| ∞ **Autonomous daemon** | Runs 24/7. Works through a task queue and scheduled proactive behaviors. |
| **Agent soul** | A YAML file that defines the agent's identity, rules, and scheduled behaviors. |
| **Smart routing** | Picks a model for each request by task complexity to balance cost and quality. |
| **Multi-agent swarm** | Splits a task across planner, coder, tester, reviewer, and other agents. |
| **Messaging** | Telegram, WhatsApp, and webhooks for alerts and remote tasks. |
| **Usage tracking** | Tracks tokens and cost. Supports budgets and CSV/JSON export. |
| **Security** | Permission profiles, folder trust, approval prompts, sandbox, path and domain rules, audit log, and secret redaction. |
| **Browser automation** | Opens pages, clicks, types, and takes screenshots with Playwright. |
| **Extensions** | Adds plugins, skills, hooks, and MCP servers. |

---

## 🖥️ Web Dashboard

```bash
unboundcode web              # Opens the dashboard on http://localhost:8765
unboundcode web --port 9000  # Use another port
```

The dashboard listens on localhost only. Network clients cannot connect.

**9 pages:**

| Page | What it does |
| --- | --- |
| 💬 **Chat** | Chat with the agent. Replies stream as they are written. Shows a Trust button for the current folder. |
| 🧠 **Memory** | Browse, search, and manage facts. |
| ✦ **Arcane Mode** | Start autonomous coding jobs. |
| 📋 **Jobs** | Start and monitor background jobs. |
| 📊 **Usage** | See token counts, cost, daily and model totals, and budgets. |
| 📱 **Messaging** | Set up and test Telegram, WhatsApp, and webhook integrations. |
| 🎯 **Skills** | View and run skills. A dialog shows every step and command before a skill runs. |
| 🔌 **Plugins** | View installed plugins and create a plugin template. |
| ⚙️ **Settings** | Set providers and models, manage the soul, view skills, and open the setup wizard. |

The Settings page has full **soul management**: view the YAML, edit it, generate a soul from a description, or generate it from presets.

The Skills page shows project skills only when the folder is trusted.

---

## 🌟 Model Independence

Use any provider without lock-in. Switch providers per chat:

```bash
unboundcode chat --provider gemini "Draft this function"
unboundcode chat --provider openai "Review and improve it"
unboundcode chat --provider ollama "Use a local model"
```

Providers in setup: Google Gemini, OpenAI, Anthropic Claude, OpenRouter, DeepSeek, xAI, Groq, Mistral AI, Together AI, Fireworks AI, Perplexity, Cerebras, and Ollama. You can also add a custom OpenAI-compatible provider with `/provider custom`. LiteLLM adds support for 100+ models.

Inside a chat:

- `/provider` switches the provider.
- `/models` picks any model for the current provider.
- `/key` changes the API key.
- A manual model pick pauses auto-routing so your pick stays for the session. `/provider`, `/models`, and `/effort` also save your pick as the default for new sessions.

---

## 🔀 Smart Routing

UnboundCode can pick a model for each request. The router runs on your machine and needs no extra API call. It checks 7 signals: length, code, reasoning words, task words, math, conversation depth, and whether the request is simple.

**4 routing profiles:**

| Profile | Behavior |
| --- | --- |
| `auto` | Balance cost and quality. This is the default. |
| `eco` | Prefer cheaper models. |
| `premium` | Prefer the strongest models. |
| `free` | Use only free or local models. |

Set the profile with `routing.profile` in `~/.unboundcode/config.yaml`.

### Reasoning effort

Some models accept a reasoning effort level. Use `--effort <level>` at startup or `/effort` in a chat. Each model accepts its own levels (for example `low`, `medium`, `high`, and sometimes `xhigh` or `max`).

If you ask for a level the model does not accept, UnboundCode shows the valid levels. Telegram and WhatsApp chats keep their `/effort` setting. Changing `/model` clears it.

---

## 🧠 Typed Memory

UnboundCode stores useful facts in a local memory. It recalls them in later chats.

Memory v3 uses a local SQLite database (`~/.unboundcode/memory_v3.db`) and a small local search model. Search runs on your machine. It combines full-text search (SQLite FTS5) with semantic vectors and ranks the results in one list.

Each fact has:

- a **type**: `decision`, `convention`, `gotcha`, `fact`, or `preference`
- a **scope**: `global` (all projects), `project` (this project), or `file` (one file)
- importance, confidence, sources, and links to other facts

Project facts can live in the repo at `.unboundcode/memory/facts/<uid>.md`. Your team can share them with git. Run `unboundcode memory init --repo` to turn this on. The folder must be trusted before repo memory loads.

Background extraction finds facts in your chats. Use `memory facts --status needs_review` to find facts that need a look.

```bash
unboundcode chat "Remember: production deploys need the --prod flag"
unboundcode chat "What do I need to remember about deployments?"
```

**Memory commands:**

```bash
unboundcode memory status        # Show index, counts, and repo state
unboundcode memory facts         # List facts
unboundcode memory show <uid>    # Show one fact with sources and history
unboundcode memory confirm <uid> # Confirm a fact or promote a pending one
unboundcode memory supersede <uid>  # Add a replacement and keep the old fact as history
unboundcode memory forget <uid>  # Archive a fact (--hard deletes it after confirmation)
unboundcode memory init --repo   # Keep project facts in this repository
unboundcode memory sync          # Sync repo fact files with the local index
unboundcode memory prune         # Archive unused, low-value facts
unboundcode memory export out.jsonl  # Export facts as JSONL
unboundcode memory import out.jsonl --apply  # Import facts (dry run by default)
unboundcode memory doctor        # Check database health
```

---

## ∞ Autonomous Daemon

The daemon runs all the time in the background. It works through a task queue and runs proactive behaviors on a schedule.

```bash
unboundcode agent start               # Start the daemon in the background
unboundcode agent start --foreground  # Run in the foreground to see logs
unboundcode agent stop                # Stop the daemon
unboundcode agent status              # Show state, PID, log path, and last error
unboundcode agent task "Fix the login bug"           # Submit a task
unboundcode agent task "Deploy to staging" --priority high
unboundcode agent list                # List tasks in the queue
unboundcode agent result <id>         # Show the result of a task
unboundcode agent soul                # Show soul identity and proactive behaviors
```

**Task priorities:** `critical`, `high`, `normal`, `low`, `background`.

**What can start tasks:**

- `unboundcode agent task` from the terminal.
- Soul behaviors from `~/.unboundcode/proactive.yaml`. Each behavior has an interval and optional active hours.
- File drop. Set `daemon.watch_task_files: true` in config to turn it on. The daemon then watches `.unboundcode/tasks/*.md` and new `- [ ]` items in `TASKS.md`. It skips items that exist at startup. The watcher is off by default.
- Telegram `/task`, only when `messaging.allow_task_from_chat: true`. This is off by default.

**Approvals for unattended tasks:**

A task you submit by hand (`agent task`) can auto-approve its tools. Other sources can write files, but shell and network calls ask for approval. With no person present, an ask is a deny.

To allow full unattended runs for a source, add its name to `daemon.auto_approve_sources` in config. For example: `["file_watch"]` or `["proactive"]`. Tasks from a paired chat send their asks to that chat and wait for `YES` or `NO`.

---

## 🧬 Agent Soul (Proactive Autonomy)

UnboundCode does not only wait for commands. Its **soul** defines who it is and what it does on its own. The file is `~/.unboundcode/proactive.yaml`.

```yaml
identity:
  name: UnboundCode
  tagline: "Open-source AI agent that does things"
  personality:
    - "curious - I explore before I ask"
    - "honest - I report what I did and why"

drives:
  - Be useful even when nobody asks
  - Keep the owner informed

boundaries:
  - Never push to git without owner approval
  - Never run destructive commands (rm -rf, DROP TABLE, and similar)

behaviors:
  - name: check_owner_projects
    interval: "6h"
    task: "Check for TODOs, failing tests, and outdated dependencies..."

  - name: daily_summary
    interval: "1d"
    active_hours: [20, 21]
    notify: true
    task: "Review the day and send the owner a short summary..."

  - name: memory_reflect
    interval: "12h"
    task: "Review memories and merge duplicates..."
```

**Ways to make or edit a soul:**

- `unboundcode setup` — answer questions to generate it.
- Dashboard Settings → Agent soul — edit the YAML, generate from a description, or pick presets.
- Edit `~/.unboundcode/proactive.yaml` by hand.

The daemon reloads `proactive.yaml` on each cycle, so changes apply without a restart. The daemon waits until no task is running before it starts a proactive behavior.

---

## ✦ Arcane Mode (Autonomous Engineering)

Give it a task. Walk away. Come back to working code.

```bash
unboundcode arcane "Build a Snake game in Python with pygame" --feedback "python3 snake.py"
```

**What Arcane Mode does:**

1. **Plans** — if `TASK.md` is missing, the planner writes a plan in `TASK.md`.
2. **Codes** — the agent writes code across files.
3. **Tests** — runs your `--feedback` commands (tests, linters, or the app). The default is `npm test`.
4. **Fixes** — reads the failures, changes the code, and tries again.

It stops when every feedback command passes, or when it reaches `--max-iterations` or `--max-cost`.

---

## 👥 Multi-Agent Swarm

Run `/swarm <task>` inside an interactive chat. UnboundCode splits the task across specialist agents:

```text
/swarm Build a full-stack dashboard with auth, API, and tests
```

**Roles:** planner, coder, tester, reviewer, documenter, and researcher always run. Debugger, devops, and merger are optional.

Use `/swarm-models` to set a model and reasoning effort for each role. You can also:

- pick **Best** and let UnboundCode choose at run time
- choose a model from a searchable list of all models your keys can call
- type a model ID that is not in the list
- disable debugger, devops, or merger

Your picks are saved in config and used in later sessions.

**Best** means no fixed model. Planner and researcher use one available Tier 1 model. The planner picks the other Best roles from the models your keys can call. An explicit pick never changes. Before planning starts, `/swarm` prints a **Model plan** table: role, model, provider, tier, effort, and source.

**Model tiers:**

- Tier 1: frontier reasoning
- Tier 2: strong generalists
- Tier 3: fast workhorses
- Tier 4: small, local, or free models

Tiers live in `src/unboundcode/model_tiers/families.py`. Model IDs come from the installed LiteLLM table, so a LiteLLM upgrade adds new models.

```bash
unboundcode models list             # Ranked list with tiers and prices
unboundcode models list --available # Only models your keys can call
unboundcode models list --unmapped  # Models with no tier rule yet
unboundcode models explain coder    # The default Best pick for a role
```

**How the swarm works:**

1. **Planner** breaks the task into subtasks.
2. **Workers** run in parallel: coder, tester, reviewer, debugger, documenter, devops, researcher.
3. **Reviewer** checks all results for consistency.
4. **Merger** combines the results. If you disabled it, this step is skipped.

A disabled role is left out of the next `/swarm` run. The planner folds that work into another role.

---

## 📱 Messaging Integrations

```bash
unboundcode messaging setup telegram           # Connect a Telegram bot
unboundcode messaging setup whatsapp           # WhatsApp via Green API or Twilio
unboundcode messaging setup webhook            # Slack, Discord, or a custom endpoint
unboundcode messaging pair                     # Print a one-time pairing code
unboundcode messaging status                   # Check all integrations
unboundcode messaging test telegram <chat_id>  # Send a test message
unboundcode messaging listen                   # Start Telegram long-polling
unboundcode messaging remove telegram          # Remove an integration
```

**Pair a chat first.** Run `unboundcode messaging pair`, then send `/pair <code>` to the bot from that chat. The first paired chat on a platform becomes its owner.

**Telegram commands:**

| Command | What it does |
| --- | --- |
| `/task <description>` | Submit a task to the daemon. Off by default. Set `messaging.allow_task_from_chat: true` to enable it. |
| `/status` | Show daemon status. |
| `/jobs` | List recent tasks. |
| `/usage` | Show today's tokens and cost. |
| `/budget` | Show the budget status. |
| `/models` | Show configured models. |
| `/model` | Choose a chat model. |
| `/effort` | Set reasoning effort for the chat model. |
| `/help` | Show all commands. |
| Any other text | Chat with the AI. |

**Use a local session from chat:**

1. In a terminal chat, run `/attach telegram` or `/attach whatsapp`. UnboundCode prints a one-time code that expires in 10 minutes.
2. Send `/attach <code>` from that private chat.
3. Keep the terminal open. Free text runs a turn in your local session. Approvals arrive as `YES` or `NO` replies.
4. Run `/detach` to end it.

Chat sessions use the `developer` profile by default. Use `/attach telegram --profile full` to match your local session's permissions. `/task` and `/kill` stay local.

The `notify_owner` tool lets the agent send you a message. Use it for summaries, task results, and alerts.

---

## 💰 Usage & Budget Tracking

```bash
unboundcode usage              # Summary for today
unboundcode usage daily        # Day-by-day breakdown
unboundcode usage models       # Per-model breakdown
unboundcode usage export       # Export to CSV or JSON
unboundcode usage budget --set 5.00 --period daily --action warn
unboundcode usage budget --set 50.00 --period monthly --action block
```

**Budget periods:** `daily`, `weekly`, `monthly`, `total`.

**Budget actions:** `warn` (send a warning), `downgrade` (switch to a cheaper model), `block` (stop requests).

The Usage page in the dashboard shows the same data.

---

## 🌐 Browser Automation

UnboundCode can see and use web apps through Playwright:

```bash
unboundcode chat "Open localhost:3000, click the login button, and take a screenshot"
```

**What it can do:**

- Open URLs, click, type, and select
- Take screenshots
- Read page content and extract data
- Fill forms and submit them

**Install browser support first:**

```bash
pip install playwright
playwright install chromium
```

If you install with pip, `pip install "unboundcode[browser]"` also installs Playwright.

---

## 🔒 Security

UnboundCode asks before it changes your system. It also limits what the agent can do and keeps a record of its actions.

### Trusted folders

Project files can contain instructions. A new folder starts **untrusted**.

In a trusted folder, UnboundCode loads:

- `UNBOUNDCODE.md`
- project skills in `.unboundcode/skills/`
- repo memory in `.unboundcode/memory/`
- project hooks in `.unboundcode/hooks.yaml`
- language servers (LSP) for code checks

In an untrusted folder, it skips all of these. The agent can still read the files with the `file_read` tool.

The first interactive chat in a folder asks once: "Trust this folder?" The default answer is No.

Other ways to trust a folder:

- `/trust` in a chat toggles trust. `/trust on` and `/trust off` set it directly.
- `unboundcode trust [path]` trusts a folder. Add `--off` to remove trust.
- `--trust` on the command line trusts the folder for one run. `UNBOUNDCODE_TRUST_FOLDER=1` does the same for scripts and CI.
- Dashboard: the Chat page shows a notice and a Trust button when the folder is untrusted. Click it to trust the folder. Click again to remove trust.

Daemon and web runs treat an unknown folder as untrusted.

### Security profiles

Every tool call needs a permission. A profile is a named set of permissions. There are 33 permissions across files, shell, network, git, memory, subagents, MCP, browser, system config, and checkpoints.

| Profile | Allows |
| --- | --- |
| `readonly` | Read files, list folders, search, and read git, memory, and checkpoints. |
| `developer` | Work in files (deletes go to a trash folder), run shell commands, read and write git (no push), use the web and browser, write memory, spawn subagents, and create or restore checkpoints. This is the default. |
| `full` | Nearly all permissions. Adds git push, MCP tools, background agents, websockets, and system config. Hard memory delete stays behind its own confirmation. |
| `autonomous` | For Arcane Mode and the daemon. Files, shell, network, browser, memory write, subagents, and checkpoints. No git push, memory delete, or checkpoint restore. |
| `subagent` | A small set for child agents. Child agents can never get more permissions than their parent. |

Swarm workers use a stricter internal profile. Change the profile with `security.profile` in `~/.unboundcode/config.yaml`.

### Approval prompts

By default, UnboundCode asks before it writes or deletes files, runs shell commands, or calls tools that need approval. Read tools run without a prompt.

For each prompt:

- `y` allows this call once.
- `n` or Enter denies it. Enter does not mean yes.
- `a` allows the rest of the tool calls in this session. It prints a warning.
- `t` allows this tool for the rest of the session. For a simple shell command, it saves the command prefix for this project (for example `npm test`). `t` does not work for compound shell commands.

The prompt shows the full command and any file paths. Hidden control characters are shown as text, not run.

`/auto-approve` turns auto-approval on or off for the session. Turning it on prints a warning. The setting is saved with the session. When you resume that session, UnboundCode asks once (default No) before it turns auto-approval on again.

`/permissions` lists or removes saved shell prefix rules.

### Sandbox and rules

Shell commands can run in an OS sandbox:

- Linux uses bubblewrap (`bwrap`) when available.
- macOS uses `sandbox-exec`.
- Windows has no supported OS sandbox backend at this time. UnboundCode prints one warning and uses the normal permission gate.

The sandbox makes the workspace and common caches writable. Toolchains are read-only. It hides other home files (like SSH keys and `~/.unboundcode/.credentials`) from the shell.

Add path exceptions for a project with `/sandbox allow <path>` or `/sandbox allow-read <path>`. These rules live in `~/.unboundcode/sandbox.json`, not in the repo. Set `UNBOUNDCODE_DISABLE_SANDBOX=1` to turn the OS sandbox off.

**Path and network rules:**

- `/allow <path>`, `/deny <glob>`, `/paths`: file path rules. With no allow roots, only the launch folder is allowed. Deny rules win.
- `/allow-domain <host>`, `/deny-domain <host>`, `/domains`: web domain rules for fetch, search, and browser. Deny rules win. When an allow list exists, only matching hosts pass. Local and private addresses stay blocked by default.

Add `--global` to apply a rule to all projects. Rules are saved to `~/.unboundcode/config.yaml` and apply at once. The repo cannot add its own rules.

### Secrets and keys

API keys are stored in `~/.unboundcode/.credentials`. The file is created owner-only and replaced in one step. Keys are not written to `config.yaml`. Old keys found in `config.yaml` move to the credentials file on first load.

Model-started shell commands, background processes, and MCP servers get a cleaned copy of the environment. Provider keys and common secrets (tokens, passwords, private keys) are removed. If a shell command needs a specific variable, ask for it with the tool's `env` option. That needs your approval for the exact name. It is never auto-approved.

Tool output, chat replies, and messages are scrubbed for secret patterns. `/reveal-secrets [seconds]` can show vendor keys to the model for a short time. Storage and outbound redaction stay on.

### Audit log

Tool requests, results, permission decisions, and denials go to a local SQLite audit log. It is on by default (`security.enable_audit: true`).

---

## ⚙️ Tool Runtime

File, search, and shell tools run in Python behind one executor. They follow `.gitignore`, `.ignore`, Git's global excludes, and `.git/info/exclude`. The agent loop handles permissions. The runtime handles limits, safe writes, and process control.

- **Caps before the model sees output** — reads stop at 256 KiB or 2,000 lines. Grep stops at 200 matches. Glob stops at 300 results. Shell output stops at 128 KiB. One tool result stops at 512 KiB. One user turn stops at 5 MiB, with a default hard maximum of 10 MiB and an absolute ceiling of 64 MiB.
- **Safe edits** — writes need a prior read hash, unless you pass `overwrite=true`. Writes are atomic. Edits match exact text first, then tolerate small whitespace differences, and refuse ambiguous matches.
- **Shell timeouts** — a timeout counts as a failure. The process tree is killed. A background start returns `started`, a PID, and a log path.
- **Pure Python runtime** — the tool runtime needs no native binary and no Rust toolchain. It ships in a `py3-none-any` wheel.

```bash
unboundcode tools --status  # Show the runtime and its limits
```

**Configuration:**

```yaml
tools:
  max_result_bytes: 524288              # 512 KiB per tool result
  max_turn_output_bytes: 5242880        # 5 MiB per user turn
  max_turn_output_bytes_hard: 10485760  # 10 MiB hard maximum (ceiling: 64 MiB)
  shell_timeout_default: 60
```

Set the output limits from a shell, without a chat session:

```bash
unboundcode config --show-limits                     # Current values
unboundcode config --set-max-result-bytes 1MB        # Per tool result
unboundcode config --set-max-turn-output-bytes 8MB   # Per turn
unboundcode config --set-max-turn-hard-bytes 16MB    # Hard maximum (max 64MiB)
```

Environment variables also work and override the file. Use raw bytes:

```bash
export UNBOUNDCODE_TOOLS__MAX_RESULT_BYTES=1048576
export UNBOUNDCODE_TOOLS__MAX_TURN_OUTPUT_BYTES=8388608
export UNBOUNDCODE_TOOLS__MAX_TURN_OUTPUT_BYTES_HARD=16777216
```

---

## 🔀 Git Integration

```bash
unboundcode chat "Show the diff and commit with message 'Fix auth bug'"
```

**Git actions:** `status`, `diff`, `log`, `show`, `blame`, `add`, `commit`, `pull`, `branch`, `checkout`, and `push`.

`push` needs the `full` profile and always asks for approval.

---

## 👥 Subagents

Spawn specialist agents for focused tasks:

```bash
unboundcode chat "Use the reviewer subagent to analyze my authentication code"
```

**Built-in templates:**

| Template | Purpose |
| --- | --- |
| `reviewer` | Code review for bugs and style |
| `tester` | Write tests |
| `documenter` | Write documentation |
| `debugger` | Find and fix bugs |

Child agents get only a subset of your permissions. They can never get more than the parent.

---

## ⚡ Background Agents

Run long tasks without blocking your terminal:

```bash
unboundcode background "Refactor all Python files to use type hints"
unboundcode jobs            # List jobs
unboundcode jobs <job_id>   # Show one job
```

---

## 🎯 Skills (Reusable Workflows)

Skills are reusable workflows in YAML or Markdown. Global skills live in `~/.unboundcode/skills/`. Project skills live in `.unboundcode/skills/` and load only in a trusted folder. You can also define skills inside `UNBOUNDCODE.md`.

```bash
unboundcode skills --list              # List available skills
unboundcode skills --run deploy-prod   # Run a skill
unboundcode skills --create my-skill   # Create a new skill template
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

In the dashboard, the Skills page opens a confirmation dialog that shows every step and command before it runs a skill. Project skills appear after you trust the folder.

---

## 🔌 Plugins & MCP

**Plugins** add custom tools and hooks:

```bash
unboundcode plugins --list
unboundcode plugins --create my-plugin
```

**MCP (Model Context Protocol)** connects UnboundCode to external tool servers. The config file is `~/.unboundcode/mcp.yaml`.

```bash
unboundcode mcp --init    # Create a config template
unboundcode mcp --list    # List configured servers
unboundcode mcp --confirm github  # Confirm a server's exact command
unboundcode mcp --remove github   # Remove a server
```

```yaml
# ~/.unboundcode/mcp.yaml
servers:
  filesystem:
    command: npx
    args: ["-y", "@modelcontextprotocol/server-filesystem@1.2.3", "/path/to/allowed/dir"]
```

Add an `env:` block when a server needs environment variables. Provider API keys are always removed from MCP server environments.

Each MCP server must be confirmed before it can start. `unboundcode mcp --confirm github` shows the exact command, arguments, and environment variable names, then asks one question. The default is No. A server runs only for that exact command. Editing the command or arguments needs a new confirmation. Pin package versions in `npx` commands to avoid surprise updates.

Use `unboundcode mcp --add` to add a server entry and `--arg` / `--env` to set its arguments and environment values.

---

## 🪝 Hooks System

Automate workflows with pre-tool and post-tool hooks in `.unboundcode/hooks.yaml`:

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

Hooks use `pre_tool` or `post_tool`. A hook can use `command` or `script` (a Python file in the repo).

Hooks run only in a trusted folder, and only for the exact hook definitions and scripts you trusted. If you edit a hook, UnboundCode skips it until you trust it again.

---

## 📁 Project Configuration

Create an `UNBOUNDCODE.md` in your project root to give the agent project context. Run `unboundcode init` to make a template.

```markdown
# Project: My App

## Commands

- `npm run dev` - Start development server
- `npm test` - Run tests

## Architecture

- Frontend: React + TypeScript
- Backend: FastAPI
```

UnboundCode reads this file only in a trusted folder.

---

## 🔍 Project Discovery

Auto-detect your project's languages, frameworks, commands, and more:

```bash
unboundcode scan
```

It finds `package.json`, `pyproject.toml`, `Makefile`, `Dockerfile`, CI/CD configs, test runners, linters, and more.

---

## 🖥️ Headless Mode (CI/CD)

Run UnboundCode without prompts:

```bash
unboundcode chat "Generate unit tests for api.py" --headless --json
```

```json
{ "response": "I've created tests in test_api.py...", "success": true }
```

On error, `--json` prints `{"error": "...", "success": false}`.

---

## 📦 Installation

### Recommended

```bash
pipx install "unboundcode[web]"
```

Requires Python 3.11 or newer. The `web` extra adds the dashboard dependencies.

### Alternatives

```bash
# Using pip
pip install "unboundcode[web]"

# From source (for development)
git clone https://github.com/fazcodev/unboundcode.git
cd unboundcode
pip install -e ".[dev,web]"
```

### Browser support (optional)

```bash
pip install playwright
playwright install chromium
```

`pip install "unboundcode[browser]"` also installs Playwright.

---

## ⚙️ Configuration

```bash
unboundcode setup          # Full guided setup
unboundcode login          # Set provider API keys only
unboundcode config --show  # Show the default provider and config location
```

Or use environment variables. A saved key wins over a shell variable:

```bash
export GEMINI_API_KEY="your-key"
export OPENAI_API_KEY="your-key"
export ANTHROPIC_API_KEY="your-key"
```

The main config file is `~/.unboundcode/config.yaml`. API keys live in `~/.unboundcode/.credentials`.

---

## 🛠️ Command Reference

### Start and chat

| Command | What it does |
| --- | --- |
| `unboundcode` | Start interactive chat (default) |
| `unboundcode chat [message]` | Chat or run a one-shot task. Flags: `--provider`, `--model`, `--effort`, `--headless`, `--json`, `--session`, `--worktree/--no-worktree`, `--classic`, `--max-iterations` |
| `unboundcode plan "task"` | Write a step-by-step plan to `TASK.md` |
| `unboundcode arcane "task"` | Run the autonomous loop (`--feedback`, `--max-iterations`, `--max-cost`) |
| `unboundcode background "task"` | Run a task in the background |
| `unboundcode jobs [job_id]` | List jobs or show one job |
| `unboundcode sessions` | Browse saved sessions (`--limit`, `--json`) |
| `unboundcode scan` | Detect project languages, frameworks, and commands |
| `unboundcode init [path]` | Create an `UNBOUNDCODE.md` template |
| `unboundcode trust [path]` | Trust a folder. Add `--off` to remove trust |
| `unboundcode version` | Show the version |

### Setup, dashboard, and config

| Command | What it does |
| --- | --- |
| `unboundcode web` | Start the local dashboard (`--port`, `--no-browser`, `--print-url`, `--host`, `--dev`) |
| `unboundcode setup` | Full guided setup: provider, messaging, soul, daemon |
| `unboundcode login` | Set provider API keys |
| `unboundcode config` | Manage config (`--show`, `--set-provider`, `--show-limits`, `--set-max-*`) |
| `unboundcode tools --status` | Show tool runtime limits |

### Agent

| Command | What it does |
| --- | --- |
| `unboundcode agent start` | Start the daemon (`--foreground` to see logs) |
| `unboundcode agent stop` | Stop the daemon |
| `unboundcode agent status` | Show daemon state, PID, log path, and last error |
| `unboundcode agent task "task"` | Submit a task (`--priority`, `--wait`) |
| `unboundcode agent soul` | Show soul identity and proactive behaviors |
| `unboundcode agent result [id]` | Show a task result |
| `unboundcode agent list` | List tasks in the queue |

### Usage and messaging

| Command | What it does |
| --- | --- |
| `unboundcode usage` | Today's usage summary |
| `unboundcode usage daily` | Day-by-day breakdown |
| `unboundcode usage models` | Per-model breakdown |
| `unboundcode usage budget` | Manage spending limits (`--set`, `--period`, `--action`, `--clear`) |
| `unboundcode usage export` | Export to CSV or JSON |
| `unboundcode messaging setup <platform>` | Configure Telegram, WhatsApp, or webhook |
| `unboundcode messaging pair` | Print a one-time pairing code |
| `unboundcode messaging status` | Check integration status |
| `unboundcode messaging test <platform> <chat_id>` | Send a test message |
| `unboundcode messaging listen` | Start Telegram long-polling |
| `unboundcode messaging remove <platform>` | Remove an integration |

### Memory, safety, and models

| Command | What it does |
| --- | --- |
| `unboundcode memory <command>` | `status`, `facts`, `show`, `confirm`, `supersede`, `forget`, `init --repo`, `sync`, `prune`, `export`, `import`, `doctor`, `stats`, `extraction`, `promote`, `jobs` |
| `unboundcode checkpoint` | `list`, `show`, `prune`, and `restore` file checkpoints |
| `unboundcode worktree` | `list`, `remove`, and `prune` managed git worktrees |
| `unboundcode models list` | Show model tiers, providers, context, and prices (`--available`, `--unmapped`, `--tier`) |
| `unboundcode models explain <role>` | Show the default Best model for a role |

### Extensions

| Command | What it does |
| --- | --- |
| `unboundcode skills --list` | List skills (`--run`, `--create`) |
| `unboundcode plugins --list` | List plugins (`--create`) |
| `unboundcode mcp` | Manage MCP servers (`--init`, `--list`, `--add`, `--confirm`, `--remove`) |

### In-chat commands

| Command | What it does |
| --- | --- |
| `/help`, `/clear` | Show the command list, or clear this session's history |
| `/provider`, `/models`, `/key` | Switch provider, pick a model, or change the API key |
| `/effort [level]` | Show or set reasoning effort for the current model |
| `/swarm <task>`, `/swarm-models` | Run the multi-agent swarm, or pick models and roles |
| `/auto-approve [on\|off]` | Toggle running tool calls without prompts for this session |
| `/trust [on\|off]` | Toggle folder trust for this project |
| `/worktree [on\|off\|status\|sync\|merge\|resolve\|abort]` | Use or manage an isolated session workspace |
| `/compaction [focus\|status\|auto on\|off]` | Compact context now, show token use, or change auto-compaction |
| `/sessions`, `/status` | Browse saved sessions, or show session info |
| `/permissions`, `/sandbox` | List saved shell prefix rules, or manage sandbox path exceptions |
| `/allow`, `/deny`, `/paths` | Manage file path rules |
| `/allow-domain`, `/deny-domain`, `/domains` | Manage web domain rules |
| `/attach <platform>`, `/attachments`, `/detach` | Connect or disconnect a Telegram or WhatsApp chat |
| `/forget <uid> [--hard]`, `/memory-models` | Archive or delete a fact, or change memory models |
| `/reveal-secrets [seconds]` | Show vendor secrets to the model for a short time |

---

## 🏗️ Architecture

```text
┌───────────────────────────────────────────────────────────────┐
│                      UnboundCode CLI / Web                    │
├───────────────────────────────────────────────────────────────┤
│  Agent Loop (Orchestrator)                                    │
│  ├── Context Engine (bootstrap, pruning, compaction)          │
│  ├── Smart Router (auto / eco / premium / free)               │
│  ├── Memory v3 (typed facts, SQLite + local embeddings)       │
│  ├── Session Manager (JSONL, crash-safe)                      │
│  ├── Auth & Security (profiles, trust, sandbox, audit)        │
│  ├── Hooks Engine (pre/post tool automation)                  │
│  └── Tool Registry                                            │
├───────────────────────────────────────────────────────────────┤
│  Tools                                                        │
│  ├── File (read, write, edit, glob, grep, directory)          │
│  ├── Shell (commands, background processes)                   │
│  ├── Git (status, diff, commit, push, branch, ...)            │
│  ├── Browser (Playwright automation)                          │
│  ├── Memory (search, store)                                   │
│  ├── Web (fetch, search)                                      │
│  ├── Subagent (spawn specialists)                             │
│  └── Notify Owner (Telegram, WhatsApp, webhook)               │
├───────────────────────────────────────────────────────────────┤
│  Automation                                                   │
│  ├── Daemon (task queue, proactive soul, optional file watch) │
│  ├── Swarm (planner → workers → reviewer → merger)            │
│  ├── Arcane Mode (plan, code, test, fix loop)                 │
│  └── Discovery (detect project stack and commands)            │
├───────────────────────────────────────────────────────────────┤
│  Web Dashboard (Next.js → FastAPI, 9 pages, WebSocket chat)   │
├───────────────────────────────────────────────────────────────┤
│  LiteLLM (AI model providers)                                 │
└───────────────────────────────────────────────────────────────┘
```

### How it works

A chat turn flows through the agent loop in `src/unboundcode/agent/`:

1. **Context assembly** — the loop builds the prompt from the session transcript, relevant memory, and project discovery. It prunes and compacts old content to stay inside the model's context window (the amount of text the model can read at once).
2. **Routing** — the smart router picks a provider and model through LiteLLM. Manual `/models` and `/provider` picks apply at once and are saved as the default for new sessions.
3. **Tool execution with permissions** — every tool call passes the permission gate. Read tools run freely. Tools that need approval stop and ask. Anything from Telegram, WhatsApp, or a webhook runs with a smaller permission set, secret redaction, and YES/NO approvals.
4. **Saving** — turns go into a crash-safe JSONL session file. Memory extraction runs in the background.

The same loop runs in the CLI, the web dashboard, the daemon, and the swarm. Each interactive chat has a prompt queue, so you can type the next message while a turn runs.

### Workspaces

By default, a session works directly in your checkout. To isolate a session, start it with `--worktree`, run `/worktree on` in chat, or set `workspace.default_mode: isolated` in config.

UnboundCode then makes a hidden git workspace on an internal branch. Clean changes merge back at the end of a turn. Conflicts stop and wait for your choice for each file. `unboundcode worktree list|remove|prune` manages these workspaces.

### Sessions

`/sessions` or `unboundcode sessions` browses saved sessions by project. `unboundcode chat --session <id>` resumes one.

---

## 🤝 Contributing

We welcome contributions. See [CONTRIBUTING.md](CONTRIBUTING.md).

```bash
git clone https://github.com/fazcodev/unboundcode.git
cd unboundcode
pip install -e ".[dev,web]"
pytest tests
```

---

## 📄 License

Apache 2.0 — Open Source forever. The license is declared in [pyproject.toml](pyproject.toml).

---

<p align="center">
  <i>Built with ❤️ by Fazeel</i>
</p>
