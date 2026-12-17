<p align="center">
  <img src="docs/images/monkey-round.png" alt="Monkey 4: a smiling monkey with round glasses, a red bow tie and a pencil behind its ear" width="96">
</p>

# Monkey NG - A Qualitative Research Workbench

Monkey NG is a workbench for qualitative researchers. It helps you explore a large body of text, such as interviews, field notes, articles or
policy documents, and mine it for the latent structures and ideas that are hard to see when reading one document at a time: recurring themes,
how concepts connect, groups of meaning, contrasts between voices, and the outliers that do not fit.

It suggests patterns and shows you the passages behind them; the interpretation stays yours. It works in English and Chinese, and runs on your own
hardware with local language models.

It is the next generation of [Monkey](https://github.com/chenjohnosu/monkey) and serves the same purpose. Monkey is a command-line tool for one
person. **Monkey NG is a web application for a small research team**, built on [Open WebUI](https://github.com/open-webui/open-webui) and
[Ollama](https://ollama.com), and it keeps a record of how every report was made.

**Version 1.01.** See the [changes](CHANGELOG.md) and the [roadmap](docs/roadmap.md).

## What is different from Monkey

| | Monkey | Monkey NG |
| --- | --- | --- |
| **How you use it** | Typed commands (`/run themes`) | A web browser: chat, or choose a report and click Submit |
| **Who uses it** | One person | A small team, each with an account and private document collections |
| **Asking questions** | `/run query` | Chat with your documents and see the source passages |
| **Analysis** | Themes, topics, sentiment | Also codebooks, personas, quotes, timelines, stance and guided interpretation |
| **Long collections** | Retrieves the most relevant passages | Also reads whole documents, part by part, for conclusions about the full collection |
| **Trusting the result** | Output logs | Quotes checked against the source text, and a provenance file for every report |
| **Sharing one GPU** | Not needed | Chat goes first; reports wait in a queue |
| **Building blocks** | LlamaIndex and Haystack | Open WebUI for chat, accounts and search; its own analysis engine, `monkey_core` |

## What you can explore

- **Structure across the collection**: keyword networks show which concepts appear together; topic maps group passages by meaning and flag unusual ones
- **Codes and categories**: open coding, codebooks, groups of related codes, or your own categories applied to the text
- **Voices and viewpoints**: personas, tone, stance toward people or organizations, and comparison of two collections
- **Evidence**: quotes on a topic, timelines, and the names that appear
- **Interpretation**: a synthesis across all documents, guided by your research question
- **Conversation**: ask questions in chat and follow them back to the source passages

Three reports combine these in one step:
- *Quick look*: main themes and overall tone
- *Interview study*: summaries, themes, codebook, interpretation and quotes for a research question
- *Market research*: summaries, personas, quotes, and opinions about brands or products

## How it supports your research

- **Whole documents**: a method called Cognitive Architect splits interviews into questions and answers, codes them openly, and summarizes every
  document before drawing conclusions
- **Quote check**: the quotes listed in reports are compared with the source text, without a language model; any that are not word for word are marked
  with the original wording
- **Provenance**: each report comes with a JSON record of versions, models, settings, prompts, answers and checksums, and a zip of the sources
- **English and Chinese**: language-aware tokenization, stop words and prompts, including mixed collections
- **Local inference**: documents and questions stay on your PC; there are no API costs
- **Common formats**: PDF, DOCX, PPTX, HTML, Markdown and plain text
- **Run by one administrator**: accounts, backups, restore, updates and rollback from the command line

## Architecture

```text
Browser ── Open WebUI (chat, accounts, documents) ──┐
   │                                                ├── gateway (queue) ── Ollama (GPU)
   └────── Report page and job service ─────────────┘
                     └── monkey_core (analysis engine)
```

- **Open WebUI** provides chat, accounts, document collections, search and notes.
- **`monkey_core`** holds all analysis and does not depend on Open WebUI, so it can be used and tested on its own.
- **The job service** runs reports in the background, one at a time, and stores them with their provenance.
- **The gateway** lets chat go before reports on a shared GPU.
- **Caddy** encrypts the traffic between browsers and both pages.

More in [ARCH.md](ARCH.md).

## Installation

### Prerequisites

- A Windows PC with WSL 2 and an NVIDIA GPU (tested on an RTX 4090 with 24 GB)
- [Ollama](https://ollama.com) with a model such as `gemma4:31b-it-qat`
- Docker with Compose, and Python 3.11 or later, in WSL

### Setup

```bash
git clone https://github.com/chenjohnosu/monkeyng.git
cd monkeyng
```

Then follow [INSTALL.md](INSTALL.md). It covers the model, accounts, network, daily backups and updates.

> Traffic to the pages is encrypted (HTTPS) unless you turn that off, but the system is meant for an organization's own network, not for the open internet.

## Getting Started

1. Sign in at `https://<pc-name>:3000`.
2. Under **Workspace → Knowledge**, create a knowledge base and upload your documents.
3. Click **Open Monkey Reports**, choose the knowledge base and a report type, and click **Submit report**.
4. Collect the finished report on the same page or in your **Notes**.
5. To ask questions, start a chat with **Monkey Analyst**, type `#`, choose your knowledge base, and ask.

The [illustrated guide](docs/user_guide/Monkey_Analyst_Getting_Started.pdf) shows every step.

## Good Research Practice

Language models make mistakes. Monkey NG helps you check them, but it does not replace reading your material:

- The quote check covers the codebook, sentiment, stance, quotes and personas sections, not quotes inside summaries or interpretations.
- Analyses read every document in full, in parts. Joining the parts still condenses, so a minor point can drop out.
- The same analysis can give slightly different results when it is run again.
- Administrators can see every report and the documents it used. Tell participants and reviewers what they need to know.
- Deleting a report also deletes its provenance. Keep the zip file for anything you publish.

## Documentation

- [User guide](docs/user_guide/): getting started, and adding team members
- [INSTALL.md](INSTALL.md): install, administer, update, back up and restore
- [ARCH.md](ARCH.md): how it is built, and how Monkey became Monkey NG
- [DEV.md](DEV.md): working on the code
- [Roadmap](docs/roadmap.md)

## Acknowledgments

Monkey NG builds upon several excellent open-source projects, among them:
- [Open WebUI](https://github.com/open-webui/open-webui)
- [Ollama](https://ollama.com)
- [Caddy](https://caddyserver.com) for HTTPS
- [Docling](https://github.com/docling-project/docling) for reading documents
- [BERTopic](https://github.com/MaartenGr/BERTopic) for topic maps
- [Sentence Transformers](https://www.sbert.net/), [scikit-learn](https://scikit-learn.org/), [NetworkX](https://networkx.org/) and [Plotly](https://plotly.com/python/)
- [Jieba](https://github.com/fxsjy/jieba) for Chinese word segmentation

## License

Copyright (c) 2026 Johnny Chen. Licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE).

You may use, change and share Monkey NG for any noncommercial purpose. Universities, public research organizations, charities and government
institutions may use it whatever their funding. Commercial use needs permission: please open an issue on GitHub. The source is public, but because of
this limit the license is "source-available" rather than open source in the strict sense.

Open WebUI and the other projects above have their own licenses.
