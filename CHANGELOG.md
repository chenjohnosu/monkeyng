# Changes

## 1.02 (2026-12-16)

**Fixed: a label could contradict its quote.** Stance could call "it would be the first thing to go" supportive, because the model chose the label
before it wrote down the evidence. Stance, Sentiment and Sort into categories now take the evidence first and the label last. In older reports, compare
these labels with the quotes next to them: the quote check only confirms the words.

- **New command:** `sudo scripts/admin.py check-report N` checks a finished report on this PC. It prints only counts, which are safe to share, and adds
  a private review page to the report.
- **Nothing leaves the PC by accident:** `setup` turns off Open WebUI's button that uploads a chat to its public website, and warns when web search,
  models of another provider or another outside service is turned on.
- Development and tests use only made-up interviews.

## 1.01 (2026-12-16)

**Fixed: six analyses worked only from summaries.** Codebook, Interpretation, Personas, Stance, Timeline and Comparison read a summary of
3 to 5 sentences per document instead of the document itself. Anything the summary left out could not appear in the result, and quotes could be
invented. They now read the full text of every document, in parts that fit the model, and join the results. If you used one of these six in
version 1.00, run it again.

- **Codebook:** prints one example quote per code and checks it word for word against the documents.
- **Timeline:** joins the events of all documents by date in the program, without another model request.
- **Comparison:** compares the full texts. If a group is too long for one request, it compares notes made from all of its text.
- These analyses take longer, in proportion to the length of the documents. Run on their own, they no longer make summaries first.
- Reports no longer warn that the Quotes section may have ignored text. It already read everything.
- A test now runs every analysis on long documents and fails if any part of the text is not read.
- **New option:** plain HTTP for a trusted internal network (see INSTALL.md). HTTPS stays the default.

## 1.00 (2026-12-16)

First public version: team accounts, chat with documents, and queued reports with provenance and a quote check, in English and Chinese.
