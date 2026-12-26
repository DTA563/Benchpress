# Security Policy

## Local-First & Zero-Telemetry Guarantee

Benchpress is designed so your prompts, schemas, outputs, and API keys stay under your control:

- **Zero telemetry:** Benchpress sends no analytics, crash reports, or usage pings anywhere.
- **Direct HTTP only:** All provider calls use `httpx` directly against the endpoint you configure (no heavy vendor SDK telemetry layers).
- **Local storage:** Cached responses live locally in `.benchpress/cache.db` (ignored by Git by default).
- **Secret handling:** `.env` files are loaded locally on `benchpress run`, never logged or echoed, and ignored by `.gitignore`. Explicit shell environment variables always take precedence.
- **Auditable codebase:** The core runtime is compact, readable Python with automated offline tests (`respx` strict mode asserting zero unexpected outbound HTTP requests).

## Supply Chain & PyPI Provenance

Releases of `benchpress-ai` are built and published directly from GitHub Actions using **PyPI Trusted Publishing (OIDC)** without long-lived API tokens. Every published wheel and source distribution maps transparently to a tagged commit in this public repository.

## Note on Custom Python Assertion Plugins

Assertions with `type: "python"` dynamically import and execute Python files that you configure in your suite YAML/TOML. Only run Benchpress suites from repositories you trust, just as you would with `pytest`.

## Reporting a Vulnerability

Please do not open a public issue for security vulnerabilities.

Instead, report vulnerabilities privately through GitHub Security Advisories at:
https://github.com/DTA563/Benchpress/security/advisories/new

Include steps to reproduce, affected version, and impact if known.
