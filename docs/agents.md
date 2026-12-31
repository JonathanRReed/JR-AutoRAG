# Search for agents

An agent such as Claude Code or Codex can search the documents in JR AutoRAG, quote them word for word and check its own quotes. There are two ways in, a command line called `jr-autorag` and an MCP server, and both give the same results. No language model is involved, so the agent does the thinking and JR AutoRAG only finds and quotes.

## Set it up

`bun run api:sync` installs the command at `api/.venv/bin/jr-autorag`. It uses the same data folder as the app, unless you name another one with `--data-dir` or `JR_DATA_DIR`.

The app doesn't have to run. If it does, it answers. If it doesn't, the first call starts a small service on your computer, which ends after ten minutes without a question.

For an MCP client, add this server with the full path on your computer:

```json
{
  "mcpServers": {
    "jr-autorag": { "command": "/path/to/JR-AutoRAG/api/.venv/bin/jr-autorag", "args": ["mcp"] }
  }
}
```

The agent gets `search`, `find`, `read`, `verify`, `cite` and `status`. All of them only read. With `"args": ["mcp", "--allow-index"]` it can also add files.

## What it can see

**The tool shows an agent everything that the local user's index holds.** It doesn't know which rights a file had on a file server or in SharePoint. If somebody shouldn't see a document, keep it out of the index they use. With [shelves](shelves.md) you can make one index for each group of people.

Documents that the app holds back stay held back here. If the app asks for a key, put it in `JR_AUTORAG_API_KEY`. The key then decides what the agent sees and counts, and which documents `index` may replace.

When redaction is on, personal data is masked in the text and in the names of files, sheets and sections. A search for a masked value gives the same answer as one for a value that isn't there. A passage with a masked value is found by its other words, but not by meaning. After a start, the first search looks through all texts for personal data, which can take a while in a large index.

JR AutoRAG sends nothing to another computer for these commands. The agent itself may well do that with what it reads, so check which model your agent uses.

## An example

Let's say the index holds a lease, and you want to know how much notice the tenant has to give.

```bash
jr-autorag search "How much notice does the tenant give to end the lease?" -n 1
```

When the output goes to a program, it's one line of JSON. Here it is with line breaks and fewer fields:

```json
{
  "schema_version": 1, "command": "search", "ok": true, "exit_code": 0,
  "index": {"id": "16k9", "version": "3c28ff55e435", "documents": 6, "waiting": 0, "complete": true},
  "ranking": {"profile": "best", "used": "words"},
  "evidence": {"label": "weak", "calibrated": false},
  "results": [{
    "rank": 1, "evidence": "weak", "title": "Büro Süd/Mietvertrag Müller.pdf",
    "page": 1, "page_end": 3, "page_label": "i", "page_label_end": "12", "start": 0, "end": 149,
    "citation": "16k9grrkw122p6ykew0y-0-45",
    "quote": "The lease begins in March.\nThe tenant may end the lease with a notice period of three months. ..."
  }],
  "warnings": ["The profile best was asked for, but words was used: a model is missing or not ready. See status."]
}
```

The agent now checks the words it wants to quote.

```bash
jr-autorag verify 16k9grrkw122p6ykew0y-0-45 --quote "notice period of three months"
```

The answer says `"status": "exact"`, and `actual` gives the exact place, which is page 2 of the file with the number 11 printed on it. If the agent had written `two months`, the status would be `not_found` with exit code 1, and `nearest` would show the real words next to the wrong ones:

```json
"nearest": {"page": 2, "text": "notice period of three months", "differences": [{"yours": "two", "original": "three"}]}
```

A quote that's found stands in the document. Whether it supports the claim is for the reader to judge.

`cite` then makes a line for people, with a link that opens the document in the console and marks the place:

```bash
jr-autorag cite 16k9grrkw122p6ykew9b-1r-t --style markdown
```

The line ends with the citation id, so `verify` can check an answer that uses it.

## How quotes are checked

`verify --answer -` reads a whole answer from stdin. Write each quote as `"quote" [id]`, or as `"quote"[^1]` with the id in a Markdown footnote. If several ids follow a quote, it has to stand at every one of them.

Double quotation marks and block quotes with `>` count as quotes. Single marks, italics, code and HTML can hold a quote too, but `verify` can't be sure of it. It lists them as `unclear_quote`, and then `all_found` is `false`.

A quote has to stand at the cited place as a whole. It can't begin or end inside a word or a number, so `3 months` isn't a quote from `13 months`. It also can't leave out a "not", a minus, a currency or a unit right beside it: `redundancies are planned` isn't a quote from `No redundancies are planned`. The check is strict here and sometimes refuses a harmless quote. `outside` then names what's missing, and a longer quote passes.

| Status | Meaning | Found |
| --- | --- | --- |
| `exact` | Every sign is the same | Yes |
| `same_words` | The words are the same, and `differences` says what isn't, such as `blanks` or `quotation_marks` | Yes |
| `found_in_text_read_from_a_picture` | The words are there, but a program read them from a scanned page and can have misread a letter or a number. Compare the quote with the page | Yes |
| `with_gap` | The quote has an ellipsis, and `left_out` shows the words it stands for. Quote them too, or make two quotes | No |
| `cut_short` | The words are there, but something beside them belongs to the quote. `nearest` shows the words around it | No |
| `elsewhere` | The quote stands at another place in the document, which `actual` names | No |
| `not_found` | The quote wasn't found, and `nearest` shows the closest text | No |
| `changed_document` | The file was replaced after the citation was made | No |
| `document_missing` | The document was deleted, or this key may not read it | No |

`all_found` is `true` only if every quote and every id in the answer was checked and found. A quote without an id, an id without a quote or an unclear quote makes it `false`. So does every check after the first 200, and each one is listed. `jr-autorag schema` has all the statuses.

## The commands

| Command | Use |
| --- | --- |
| `search` | The passages that answer a question, best first |
| `find` | Every place with these words, with a total count |
| `read` | The text around a citation id, or a page, slide or sheet of a document |
| `verify` | Whether quotes stand in the documents they name |
| `cite` | A line for people, as plain text, Markdown or a footnote |
| `status` | What is ready, waiting, failed or held back |
| `index` | Add files or folders. Files that didn't change are skipped |
| `schema` | All commands, fields and error forms as JSON |
| `shelf` | Make and update [shelves](shelves.md), which are for large collections |

`search` has three profiles. `words` looks for the words only and needs no model. `fast` also searches by meaning, and `best` lets a second model put the results in order. If a model is missing, `ranking.used` names the profile that was used and a warning says so.

Add `--explain` to a search to see what each score is made of.

`search --batch` reads one question per line, which saves the start of the program for each one.

| Exit code | Meaning |
| --- | --- |
| 0 | Found, or done |
| 1 | Nothing good enough was found, or a quote didn't hold |
| 2 | The request is wrong |
| 3 | The index or the service isn't ready |
| 4 | This document or command is held back |

Every error has a `hint` with the next step and an `example` that works. New versions may add fields, so ignore the ones you don't know. `schema_version` goes up when an old field changes its meaning.

## Same question, same answer

The same question on the same index with the same settings gives the same bytes, also after a restart. `index.version` names the state of the index and `ranking` the models and settings. While `complete` is `false`, documents are still being read and results can change. When a new index is made from nothing, `search` and `find` end with exit code 3 until its words are in, and `preparing` says how many documents are `done` of the `total`, or with access keys a rounded `percent`.

On shelves, passages with the same score come in the order of their file names, then of the folders above them from the inside out, then of the shelf's name, then of their place in the file. So it doesn't matter whether a folder is a shelf of its own or a part of a larger one, but when more than 3,520 passages fit equally well, a shelf that was built anew can show other ones of them.

That holds for one computer. Another type of processor can round a model's scores differently. For shelves we compared an x86 processor with an emulated ARM one. The vectors of a shelf stay the same wherever you copy it, so only the question and the scores of `best` are worked out anew. A shelf that is built on the other type of processor can get slightly different vectors: for five texts, 11 of their 1,920 stored numbers differed. Their signs were the same, and those pick the excerpts for a closer look. Those scores differed by 0.000005 at most, and they are rounded to three decimals before they count.

## Citation ids

An id such as `16k9grrkw122p6ykew0y-0-45` names the index, the document, the version of its text and the place, and it has two letters against typing errors. It belongs to that one document and stays valid as long as that version exists. The letters are made with a random secret that the index keeps in its database, so they say nothing about the text. A copy of the data folder has the same secret, and its ids stay valid. After the file is replaced, `verify` answers `changed_document` and says whether the quote is still there. If another document has the same text, `same_text_in` names it, but the old id never counts for it.

PDFs give the page in the file and, if there is one, the number printed on it. PowerPoint gives the slide and Excel the sheet. Word has no fixed pages, so you get the section and the characters. Documents added before this version have no slides, sheets or printed numbers until you delete them and add them again.

## How evidence is judged

Each result is `strong`, `weak` or `none`. The tool counts how many of the question's words stand in the passage, its title and its section, and rare words count more.

- `strong` means 70% or more.
- `weak` means 25% or more, or a score above 0 from the reranking model.
- On [shelves](shelves.md), the score of the reranking model has to be 7 or more. Without that model, a similarity of 0.5 is enough. A passage that's only close in meaning is never `strong`.
- `none` is anything else. Those passages are left out and counted in `left_out`.

**These limits are a rule of thumb that nobody has measured yet**, so the output says `"calibrated": false`. A good passage that uses other words than the question can end up as `weak`, like the lease above.

To calibrate them, we'd need questions with passages that people have judged, including questions that the documents can't answer. For each profile, one part of the questions would set the limits, and other files would test them. We'd report how often `strong` is wrong and how often `none` hides a good passage. `calibrated` turns `true` for a profile only after that.

## A folder that can't be written to

The index can lie in a folder that is read-only, on a computer without a network. The service then works on a private copy in its own folder and deletes it when it ends. `JR_AGENT_RUN_DIR` chooses that folder, and `JR_AGENT_IDLE_SECONDS` how long the service waits for the next question.

Open the index once with this version before you make it read-only. Otherwise it has no secret yet, and its citation ids are only valid until the service ends.

## Who can open the data folder

At every start, the app and the service take the rights to the data folder and its document database away from all other accounts on the computer. That also happens to folders from older versions. If another account or a backup program needs to read them, run it as the owner. Nothing changes on Windows, in a folder that belongs to somebody else or on a disk that is read-only.
