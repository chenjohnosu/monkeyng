# CogArc extension: planning note

**Status (2026-12-17): paused.** Nothing is built. Work resumes when both are done:

1. The stability check of the platform is complete.
2. The pages run over HTTPS with an SSL certificate.

This is the planned content of version 1.20 in the [roadmap](roadmap.md): new cognitive architectures, defined by the researcher.

## Goal

The general CogArc provides the basics. Researchers should be able to design their own qualitative technique: a point of view, procedures
before or after CogArc, or a technique that bypasses CogArc completely. One idea is a language model "filter": the researcher describes it
in a prompt, and it changes the data before CogArc, after it, or both.

## What the code does today (version 1.05)

- **CogArc's output is barely used by later steps.** Only the printed summaries and "Groups of codes" use it in reports. The codebook,
  interpretation, quotes and most other analyses read the original text. An "after" filter would change almost nothing in an Interview study
  unless later steps also receive its result.
- **A "before" filter that rewrites text would defeat the quote check.** The check compares quotes with `ParsedDocument.markdown`. If a filter
  replaced that text, the model's own words would pass as exact quotes.
- **There is a place to plug this in.** `process_documents` in `monkey_core/processing.py` takes a path name. Only `general` exists, and only the
  summaries step calls it.
- **Cache fingerprints are fixed when the program starts** (`STAGE_FINGERPRINTS` in `monkey_core/cogarc.py`). They would have to include the
  researcher's prompts.

## Options

| Option | Researcher writes | Good for | Main limit |
| --- | --- | --- | --- |
| **A. Lens** | One point of view, added to every model call | "Attend to power" | Cannot add procedures |
| **B. Before/after filters** | One prompt for before, after or both | Removing small talk, adding memos, seeking negative cases | One step on each side |
| **C. Method** | Ordered steps: own prompts, CogArc or both | Full techniques; bypass means leaving CogArc out | More design and interface work |
| **D. Autonomous agent** | A goal; the model picks the steps | Open exploration | Steps vary between runs; hard to defend in a methods section |
| **E. Python plugin** | Code | Anything | Needs a programmer; runs code on the server, so administrators only |

## Proposal (not yet approved)

Store every technique as a **method** (option C), but start with a short form that covers A and B:

1. Point of view (optional)
2. "Before" prompt (optional)
3. CogArc on or off
4. "After" prompt (optional)

A multi-step editor can follow without a redesign. D and E are left out for now.

### What a filter may do

| Action | Example | Risk |
| --- | --- | --- |
| **Annotate** | Add a memo to each passage | Low: the original is untouched |
| **Select** | Keep only passages about trust | Medium: report what was dropped |
| **Rewrite** | Simplify, translate or replace names | High: no longer the participant's words |
| **Synthesize** | Combine all memos into a finding | Low: clearly the model's interpretation |

### Rules

- The original text is never overwritten, and quotes are always checked against it.
- For Select, the model returns passage numbers and our code copies the text.
- The method's exact prompts and version go into the report and the provenance.
- The cache depends on the method's prompts, so a lens never reuses results made without it.

### Practical points

- A filter that runs on every passage costs roughly as much as one of CogArc's passage stages. Jobs stop at 2 hours by default.
- The first version needs "try on one document", showing before and after, because researchers will revise prompts many times.

## Open decisions

1. **May filters rewrite text?** Suggested: only Annotate, Select and Synthesize at first. If Rewrite comes later, label its output as altered.
2. **Do a method's results feed the existing analyses, or get their own report section?** Suggested: both. Dropped passages stay out of later
   steps, memos are passed along, and "after" gets its own section.
3. **Are methods private or shareable?** Suggested: private first, with export to a file for sharing or a paper's appendix.
4. **Which real technique do we design against?** Needed from the researcher, step by step.

## When work resumes

Start with decision 4. Work that technique through on the made-up interviews in `tests/fixtures/interviews/`, see whether the short form is
enough, then settle the other decisions and write the specs.
