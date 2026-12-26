# Benchpress Walkthrough Guide

Welcome to Benchpress. This guide explains what Benchpress does, how every feature works, and how to use it from start to finish in plain English. There are no code blocks in this document, and every abbreviation is written out in full the first time it appears.

---

## 1. What Benchpress Does (and Why It Exists)

When you build software that talks to an Artificial Intelligence (AI, software that can read and write human-like text) or a Large Language Model (LLM, a big text-prediction model such as GPT, Claude, or Gemini), small wording changes in your instructions can quietly break your app. A single sentence tweak might stop the model from replying in the format your app expects, cause it to pick the wrong tool, or double your bill.

Most developers test those changes by hand, running two or three examples and eyeballing the answers. Benchpress replaces that guesswork with repeatable, automatic checks that live right inside your project folder.

You run Benchpress from your Command-Line Interface (CLI, the text window also called a terminal or command prompt where you type commands). It reads your test files, sends your prompts to the model you chose, runs automatic pass-or-fail checks on every reply, compares the results to your last approved run, and prints a clear summary.

Think of it as a quality gate for your AI prompts:

- Did the reply keep the exact structure your app needs?
- Did the model stay under your word, speed, and dollar limits?
- Did it call the right helper tool with the right details?
- Did anything get worse compared to the last time you approved the results?

---

## 2. Privacy First (Local-First and Zero Telemetry)

Many testing platforms are Software as a Service (SaaS, paid web apps hosted on someone else's computers) that ask you to upload your private prompts and company data to a dashboard.

Benchpress is **local-first** and has **zero telemetry** (meaning it collects no usage tracking, sends no analytics, and phones home to nobody). Every test file, cached reply, and saved comparison file stays on your own computer inside your project folder. Your prompts are sent only to the AI provider endpoint (the web address of the model service you personally chose to call).

---

## 3. Getting Started From Scratch

Follow these steps in order to run your first check.

### Step 1: Install Benchpress

You need Python (a widely used programming language), version 3.11 or newer. On the Python Package Index (PyPI, the official public directory for Python software), the package is named **benchpress-ai**, while the command you type in your terminal is **benchpress**. You can install it with pip (Python's built-in package installer) or run it directly with uv (a fast modern Python package and tool manager). Developers working on Benchpress itself can install it from their local project folder in editable mode alongside the development extras.

### Step 2: Create Starter Files

Open your terminal inside any project folder and run the Benchpress **init** (short for initialize, meaning set up for the first time) command. You can optionally choose a default provider (the AI service you want to test):

- **openai** (OpenAI, defaults to the gpt-4o-mini model)
- **ollama** (Ollama, a free program that runs models locally on your own computer, defaults to llama3.2 and needs no secret key)
- **anthropic** (Anthropic, defaults to the claude-3-5-haiku-latest model)
- **gemini** (Google Gemini, defaults to the gemini-3.5-flash-lite model)

Benchpress automatically creates three starter files for you: a sample test suite file inside an **evals** (short for evaluations, meaning tests) folder, a system prompt file inside a **prompts** folder, and a structure rules file inside a **schemas** folder. If those files already exist, Benchpress refuses to overwrite them unless you explicitly pass the force option.

### Step 3: Set Your Secret Key

If you are using a cloud AI provider rather than local Ollama, set your Application Programming Interface (API, the doorway two software programs use to talk to each other) key as an environment variable (env, a named setting stored temporarily in your operating system that keeps secret passwords out of your project files) or paste it into a local, Git-ignored dot-env file (a plain-text settings file named `.env` sitting in your project folder). Benchpress automatically loads non-empty keys from that local `.env` file whenever you run tests, while any key already set in your terminal window still takes priority. Never share or commit your `.env` file to Git.

| Provider | Environment Variable Name | Notes |
| --- | --- | --- |
| OpenAI (or any OpenAI-compatible service) | OPENAI_API_KEY | Required unless you point to a custom environment variable name |
| Ollama (local on your computer) | None required | Connects to localhost (your own machine) on port 11434 by default |
| Anthropic | ANTHROPIC_API_KEY | Required for native Anthropic calls |
| Google Gemini | GEMINI_API_KEY or GOOGLE_API_KEY | Benchpress checks the first name and falls back to the second |

If you ever need to connect to a custom server address, also called a Uniform Resource Locator (URL, a web address), or use a differently named environment variable, you can override both right inside your test suite file.

### Step 4: Run Your First Test Suite

Run the Benchpress **run** command and point it at your test suite file (or at a folder containing several test suite files). If you do not specify a path, Benchpress automatically looks inside the **evals** folder.

Benchpress prints a clean report showing each test case as **PASS** or **FAIL**, how many tokens (small word pieces that AI models read and write, usually about three-quarters of a word each) were used, how many milliseconds (ms, thousandths of a second) the reply took, the estimated cost in United States Dollars (USD), and how many replies came from your local cache instead of calling the AI again.

---

## 4. Understanding the Three Files in a Test Suite

A Benchpress setup splits cleanly into three plain-text files so each piece is easy to read and track in Git (a version control system that records changes to files over time).

1. **Test Suite File:** Written in Yet Another Markup Language (YAML, a clean indented text format) or Tom's Obvious Minimal Language (TOML, another simple configuration text format). This file names the suite, selects the provider and model, sets the temperature (a randomness setting where zero means repeatable, focused answers and higher numbers mean more creative, varied answers), points to the prompt file, and lists each test case along with its input message and pass-or-fail checks.
2. **System Prompt File:** Usually a Markdown file (a plain-text document with simple formatting). This holds the hidden background instructions that tell the AI how to behave, such as its role, rules, and tone. Benchpress reads the exact contents of this file whenever you run tests, and resolves its location relative to the suite file so everything works no matter which folder you run the command from.
3. **Schema File:** Written in JavaScript Object Notation (JSON, a strict text format made of labeled pairs and lists that software programs easily exchange). This file acts like a blueprint describing which field names must appear in the AI's reply, what type of data each field must hold (such as text, a number, or a true-or-false value), and whether extra unexpected fields are allowed.

---

## 5. Every Check Explained in Plain English

In Benchpress, each pass-or-fail rule is called an **assertion** (a statement that must be true for a test to pass). You can combine as many assertions as you like on a single test case.

| Check Name | Plain-English Meaning |
| --- | --- |
| **json_schema** (JSON Schema) | Confirms the reply is valid JSON and follows every rule in your blueprint file (or an inline blueprint inside the suite). By default, it checks the raw reply strictly so that accidental formatting wrappers like markdown fences are caught as failures. You can explicitly opt in to stripping those wrappers if you prefer. |
| **json_path** (JSON Path) | Reaches inside a JSON reply to inspect one specific field (for example, the intent label). You can verify that the field exists, matches an exact value, contains or avoids certain words, or matches a text pattern. |
| **regex** (Regular Expression) | Searches the reply for a flexible text pattern, such as an order number, date, or email format, with optional case-insensitive and multi-line matching. |
| **contains** | Passes only if the reply includes a specific word or phrase. You can choose whether uppercase and lowercase letters must match. |
| **not_contains** | Passes only if the reply avoids a forbidden word or phrase, such as an unwanted disclaimer or a leaked internal note. |
| **max_tokens** (Maximum Tokens) | Fails if the total token count (input tokens plus output tokens) goes over your limit, protecting you from bloated responses and runaway bills. |
| **max_latency_ms** (Maximum Latency in Milliseconds) | Fails if the AI takes longer than your allowed number of milliseconds to answer, catching slowdowns early. |
| **max_cost_usd** (Maximum Cost in United States Dollars) | Fails if the estimated price of the call exceeds your dollar budget. If a custom model is not in the built-in local price table, Benchpress tells you the cost is unknown rather than guessing. |
| **tool_called** | Checks whether an AI agent (an AI model allowed to call helper actions) called a specific tool name, or correctly avoided calling it. You can also check the minimum and maximum call counts, require exact tool inputs, or confirm that a required subset of inputs is present. |
| **python** (Custom Python Check) | Runs a small Python function from a file sitting beside your suite when you need logic the built-in checks cannot express. Your function receives the reply object (and optional settings from the suite) and returns a simple true-or-false result, a true-or-false result paired with a plain-English reason, or a full structured result object. If your custom check crashes with an error, Benchpress reports the error cleanly without stopping the rest of the suite. |
| **llm_judge** (Large Language Model Judge) | Uses a second AI call (optionally on a different provider or model) to grade subjective qualities like politeness, accuracy, or tone against a plain-English rubric (a grading checklist). Judge decisions are saved in your local cache just like regular replies, so repeated offline runs still cost zero dollars. |

---

## 6. Saving Money and Working Offline with the Local Cache

Calling cloud AI models costs money and takes time. Benchpress includes a built-in local cache (a temporary storage box on your computer) powered by SQLite (a lightweight database stored in a single local file inside your hidden `.benchpress` folder).

### How Digital Fingerprinting Works

For every request, Benchpress builds a **SHA-256** fingerprint (Secure Hash Algorithm 256-bit, a unique scrambled summary string calculated from the provider, server address, model, temperature, exact system prompt text, input message, tools, and token cap).

- If every detail is identical to a previous run, Benchpress reuses the saved answer immediately at zero cost.
- If you edit even **one single character** in your system prompt file, the fingerprint changes completely and Benchpress automatically calls the AI again so you never read stale results.

### Useful Cache Options and Commands

- **Offline cached mode** (the cached flag): Forces Benchpress to read strictly from your local cache and make zero network requests. This is ideal when tweaking your pass-or-fail checks on an airplane or in automated tests. If a reply is missing from the cache, that test fails clearly instead of secretly calling the AI.
- **Skip the cache** (the no-cache flag): Ignores the local cache completely and calls the AI fresh every time.
- **Parallel jobs** (the jobs flag): Controls how many test cases run at the same time (5 by default) so large suites finish faster without overwhelming your provider.
- **Cache statistics** (cache stats): Shows whether the cache file exists, how many replies are stored, how much disk space they use, and how many entries belong to each model. It never creates an empty file when one does not exist.
- **Clear the cache** (cache clear): Empties all saved replies and shrinks the database file back down.

Remember that the cache database file is automatically ignored by Git so your private cached outputs stay local on your machine.

---

## 7. Catching Silent Regressions with Golden Baselines

A **golden baseline** is an approved snapshot of how your suite behaved when you knew it was working well. Unlike the temporary cache, baseline files are saved as clean, sorted JSON files inside the `.benchpress/baselines/` folder and are meant to be saved right inside Git alongside your code.

1. **Save a baseline** (the update-baseline flag): After reviewing a run and confirming the results look good, pass this flag to record each test case's pass-or-fail state, reply text, tool calls, token count, latency, and fingerprint.
2. **Compare against the baseline** (the diff flag, short for difference): On your next run (for example, after editing a prompt or upgrading a model), Benchpress compares every new answer to the saved snapshot.
3. **Read the changes**:
   - **Token delta** (token difference): Shows whether a reply got longer or shorter, such as 12 more tokens than the baseline.
   - **REGRESSION marker**: Appears in bright warnings whenever a case that previously passed now fails.
   - **Unified diff** (line-by-line text comparison): Shows removed lines with a minus sign and added lines with a plus sign so you can immediately see how the wording shifted.

---

## 8. Comparing Multiple AI Models Side-by-Side (Matrix Testing)

Sometimes you want to know whether a cheaper or faster model can pass the same tests as an expensive one. Instead of maintaining duplicate test files, you can list several models inside a single suite's **models** section. This is called **matrix testing**.

When you run a matrix suite, Benchpress executes your test cases against every listed model in parallel, prints each model's full results, and finishes with a side-by-side comparison table showing:

- **Model**: Provider and model name
- **Pass Rate**: Number and percentage of passing cases
- **Avg Latency** (average response time in milliseconds)
- **Total Tokens**: Combined input and output tokens used
- **Est. Cost** (estimated cost in United States Dollars)
- **Cache Hits**: How many replies came from your local cache

If you combine matrix testing with saving or comparing baselines, Benchpress automatically stores a separate baseline file for each model so their snapshots never overwrite one another.

---

## 9. Using Benchpress in Automated Workflows

**Continuous Integration** (CI, automatic checks that run on every code change or Pull Request, abbreviated PR, which is a proposed change waiting for review on GitHub) is where Benchpress shines.

### Exit Codes

Every time Benchpress finishes, it sends back a single number called an **exit code** so automated tools know what happened:

| Exit Code | Meaning |
| --- | --- |
| **0** | Every single test case passed |
| **1** | At least one test case failed (including assertion failures, runtime provider errors, or cache misses in offline mode) |
| **2** | Configuration or setup error (such as a missing file, invalid suite format, conflicting flags, or missing secret key) |

### GitHub Actions Summary Tables

When you run Benchpress inside GitHub Actions (GitHub's built-in automation service), pass the **github-summary** option pointing to your summary file path (such as GitHub's built-in step summary setting). Benchpress generates a neat Markdown report table showing pass-or-fail badges, token counts, latency, baseline changes, regression warnings, and failure details right inside your pull request page. When pointing at GitHub's step summary file, it appends cleanly so multiple steps can share the same report.

### Machine-Readable Output for Scripts and AI Agents

If a script or an Artificial Intelligence coding agent wants to read Benchpress results directly instead of reading styled terminal text, pass the **format json** option. Benchpress then prints one clean JavaScript Object Notation (JSON) summary containing every suite total, every pass-or-fail assertion, and every baseline change without decorative colors or tables.

---

## 10. Common Problems and Quick Fixes

- **Missing secret key error**: Double-check that you set the right environment variable (for example, OPENAI_API_KEY, ANTHROPIC_API_KEY, or GEMINI_API_KEY) in the exact same terminal window where you run Benchpress. Local Ollama does not need a key.
- **Cache miss in offline mode**: You asked Benchpress to run strictly offline, but a test case has no saved reply yet (or you edited the prompt file, which changes its fingerprint). Run once without the offline flag to populate the cache, then switch back to offline mode.
- **JSON check failed because of backticks**: The model wrapped its JSON reply in markdown formatting fences. By default Benchpress catches that as a failure on purpose. Either instruct the model not to wrap its reply, or opt in to stripping markdown fences on that check.
- **Relative file not found**: Paths to prompt files, schema files, tool files, and custom Python check files are always resolved relative to the folder containing the test suite file itself, not the folder where your terminal happens to sit.
- **Estimated cost says unknown**: Benchpress ships with a built-in static price table for common models and makes zero network calls to fetch prices. For local Ollama models the cost is always zero. For brand-new or private custom models, cost is marked unavailable.
- **Existing files refused during initialization**: The init command protects your work by refusing to overwrite existing starter files unless you explicitly add the force flag.
- **Command not found**: Make sure your Python virtual environment (an isolated folder holding project packages) is activated, or invoke the Benchpress executable from inside that environment's scripts folder.

---

## License and Transparency

Benchpress is open-source software released under the **Massachusetts Institute of Technology (MIT) License**, meaning you are free to use, modify, and share it in both personal and commercial projects. Every automated test in Benchpress's own repository runs offline using simulated Hypertext Transfer Protocol (HTTP, the standard web communication protocol) responses, so checking the project itself costs nothing.
