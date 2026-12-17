# Changes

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
