# Working on the code

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

Run these before every commit; all must pass:
```bash
.venv/bin/pytest tests/ -m "not integration" -v
.venv/bin/ruff check .
.venv/bin/mypy monkey_core openwebui webapp scripts gateway
.venv/bin/lint-imports
.venv/bin/python scripts/export_provenance_schema.py --check
```

The tests use fakes for the language model and Open WebUI, so they need no GPU. To run them in the image:
```bash
docker build --target dev -t monkeyng-dev . && docker run --rm -w /app/monkeyNG --entrypoint pytest monkeyng-dev -m "not integration"
```

## Layout

| Folder | Content |
| --- | --- |
| `monkey_core/` | Analysis engine. No Open WebUI, web server or page code; `lint-imports` enforces this |
| `openwebui/` | Chat tool, "Analysis Running" filter, page script and optional skills |
| `webapp/` | Report page, job queue, provenance view and the link to Notes |
| `gateway/` | Chat queue and job lease in front of Ollama |
| `scripts/` | `admin.py` and what it uses: backup, update, settings |

## Rules worth knowing

- A report type is an entry in `webapp/pipeline.py`. A new way of processing text gets its own path in `monkey_core/processing.py`.
- Text that does not fit in one request is read in parts. Anything that still has to be cut is flagged in the report and its provenance.
- After changing `monkey_core/provenance.py`, regenerate `docs/provenance.schema.json` with `scripts/export_provenance_schema.py`.
- The base image is pinned, and monkeyNG relies on Open WebUI's internals: test a new version on a throwaway copy first.
- Never commit `.env`, research documents, or text from them, including in tests.
- Develop, test and write examples only with the made-up interviews in `tests/fixtures/interviews/`. Everything in them is invented, and `answers.json` says
  what an analysis should find. To check the real model against it (about 15 minutes):
  `MONKEY_RUN_LIVE_OLLAMA=1 .venv/bin/pytest tests/test_made_up_interviews.py -m integration`
