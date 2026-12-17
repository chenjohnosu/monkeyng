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

**Version 1.05.** See the [changes](CHANGELOG.md) and the [roadmap](docs/roadmap.md).

## Why Monkey NG

### The problem

Interviews, field notes and ethnographic observations are rich, and slow to work through. Reading and coding dozens of transcripts by hand takes weeks, and it is
hard to keep every voice in mind at once. AI language models can help with a first pass, but the usual way of using them creates new problems for research:

| Problem | Why it matters in research |
| --- | --- |
| **Cloud AI sends participants' words to an outside company** | It may conflict with the consent form, the IRB protocol or a data agreement |
| **A cloud model can change or disappear** | The second half of a study may be analyzed differently from the first, and the researcher cannot prevent it |
| **The steps in between are hidden** | It is difficult to explain in a paper or to a reviewer how a finding came about |
| **Any AI, also a local one, can invent quotes or skip parts of a text** | A convincing result may not be in the data |

Established tools for qualitative analysis are strong at coding by hand. Their AI functions mostly use cloud services, although some now offer local models.

### What Monkey NG does about it

Monkey NG gives researchers AI help with qualitative data **without giving up control of the data, the model or the method**. Everything runs on your own
PC and changes only when you change it.

- **Private:** interviews are analyzed on your PC and are not sent to a cloud AI service.
- **Stable:** the model is a file. It stays the same for the whole study unless you replace it.
- **Traceable:** every report records the exact model, settings, prompts, answers and sources, so a finding can be followed back to the text.
- **Repeatable later:** one command archives the model and the software version with your study. Years later you can restore them and analyze old or new data under
  the same conditions. Expect comparable results, not identical wording.
- **Checked:** analyses read documents to the end, and listed quotes are compared with the source text. Any that differ are marked.

It does not replace reading or judgment. Monkey NG suggests and shows its evidence; the interpretation is yours to make and document. You can examine how
the model was used, but not everything it was trained on.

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
- **Local inference**: documents and questions are analyzed on your PC, and there are no API costs; see
  [Built for research with people](#built-for-research-with-people)
- **Common formats**: PDF, DOCX, PPTX, HTML, Markdown and plain text
- **Run by one administrator**: accounts, backups, restore, updates and rollback from the command line

## Built for research with people

Monkey NG was designed with ethics review (IRB) in mind. Interviews and other participant data are analyzed by **language models that run on your own
PC**. No document, question or report is sent to a cloud AI service.

We audited the code and the settings for anything that could send data out. The project did this itself; it was not an outside audit. For version 1.03:

- Every network call in our own code goes to another part of the system. The only outside address is the link to this repository.
- The full test suite passes on a machine with no network.
- A report opened in a browser was recorded making no outside connection. The audit found that charts used to load their drawing library from a
  website. The library is now part of the report, and the browser is told to block every outside connection.

### Settings that enforce it

| Setting | What it prevents | Where |
| --- | --- | --- |
| Models run in Ollama on the PC, reached through the gateway | Text going to a cloud model | `docker-compose.yml`, `setup` |
| Report pages may not connect anywhere, even after download (Content Security Policy) | A report loading or sending anything | `webapp/pipeline.py` |
| `ENABLE_COMMUNITY_SHARING=false` | Uploading a chat to Open WebUI's public website | `docker-compose.yml`, `setup` |
| `ENABLE_VERSION_UPDATE_CHECK=false` | Open WebUI contacting its maker's website for updates | `docker-compose.yml` |
| `RAG_EMBEDDING_MODEL_AUTO_UPDATE=false`, `RAG_RERANKING_MODEL_AUTO_UPDATE=false` | Looking for newer search models at every start | `docker-compose.yml` |
| Usage statistics off | Open WebUI's libraries reporting how they are used | Open WebUI's image |
| Warnings about web search, cloud models, cloud drives, and outside speech, image, document or tool services | Someone turning one on unnoticed | `setup --check` |
| Sign-up and API keys off; new accounts wait for approval | Unknown people or programs getting in | `docker-compose.yml`, `setup` |
| Collections private to their owner; sharing only with chosen people | Colleagues seeing data by accident | `setup` |
| Web pages, web search, speech, images, code and public sharing off for members | A researcher reaching an outside service by accident | `setup` |
| HTTPS for both pages | Others on the network reading the traffic | `Caddyfile` |

### Who does what

**Researchers have nothing to configure or check.** With an ordinary account they can:

- upload research documents to their own private collections, and share a collection with colleagues they choose
- ask questions about those documents in chat
- request reports, and read, download or delete their own

They cannot change settings, turn on an outside service, or see another person's documents or reports unless these are shared with them. Attaching web
pages, web search, speech, image tools, running code and public sharing are turned off for them. A document is visible to the person who uploaded it, the
colleagues they chose, and the administrators.

**The administrator looks after the system.** This is the person who installed it and can use `sudo` on the PC. Administrators can see all reports and
the documents used in them, and the limits above do not apply to their accounts. Give this role to as few people as possible, and use an ordinary account for research.

### What the administrator has to do

- **Check the settings after changing the system.** Uploading documents, chatting and running reports are not changes. These are:
  - updating Monkey NG, Open WebUI or Ollama
  - restoring a backup
  - changing anything in Open WebUI's **Admin Settings**, or in `.env` or `docker-compose.yml`

  Then run `sudo scripts/admin.py setup --check`. It takes a few seconds, changes nothing, and does not open any documents. It compares the settings with
  the list above and answers "Everything is already set", or names what differs. `sudo scripts/admin.py setup` puts back the settings that differ. A
  warning about an outside service has to be dealt with by hand, in Admin Settings.
- **Keep HTTPS on** when anyone connects from another computer.
- **Encrypt the disk**, and keep the backup folder out of folders that sync to a cloud. Backups contain participant data and are not encrypted.
- **Expect some downloads.** Installing, updating and the first use of some features fetch programs and models. They send no documents.
- **Know the limit.** An administrator can still turn outside services on, and the containers can reach the internet. If your rules require a hard
  barrier, block their outgoing traffic.

**The principal investigator gets the approval.** These measures support an IRB application; they do not replace one. [Text for an IRB
application](docs/irb/Monkey_NG_IRB_Text.docx) has short descriptions to paste into your form.

### Participant data and the development of this software

Cloud AI assistants help write this software, so development has its own rules, in force since December 16, 2026:

- **Made-up interviews only.** Development, tests, demonstrations and screenshots use the invented interviews in
  [`tests/fixtures/interviews`](tests/fixtures/interviews/).
- **A proxy instead of access.** When a real report has to be checked, the researcher runs `sudo scripts/admin.py check-report N`. The local model
  checks it on the PC. The command prints only fixed sentences and numbers, which can be given to a developer or an AI assistant. The quotes go to a
  private page for the researcher.
- **Errors without content.** For a failed report, the same command gives only the type of error and the place in the code.
- **Blocked commands.** On the development PC, the AI assistant's tool refuses commands that would open live containers, reports or backups. This
  prevents accidents. A separate development computer is the stronger choice.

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

To try it without your own data, use the knowledge base **Example interviews (made up)**. Every member can read it.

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
- [Text for an IRB application](docs/irb/Monkey_NG_IRB_Text.docx): descriptions of the system to paste into your form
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
