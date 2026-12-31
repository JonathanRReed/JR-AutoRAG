# Shelves for large collections

A shelf is an index of one folder. It's made for a file server with hundreds of gigabytes, where many people ask and one job keeps the index up to date. The console and its own index stay as they are, and an agent can use both.

Agents search a shelf with the same commands as [the app's index](agents.md), and they get the same citations and the same strict `verify`. A shelf is searched by words, and also by meaning when the search model is on the computer.

## Make one and ask it

```bash
jr-autorag shelf build "/srv/files/Contracts" --name contracts
jr-autorag --shelf contracts search "notice period for the lease"
```

`--shelf` works with `search`, `find`, `read`, `verify`, `cite`, `status` and `mcp`. Give it several times to ask several shelves at once, or write `--shelf '*'` for all of them. If one of those was made by an older version or is damaged, it's left out, and each answer names it. The results come back in one list, and each one names its shelf.

Building works on Linux and macOS. It reads PDF, Word, Excel, PowerPoint, email, web pages, CSV, JSON, Markdown and text, and it never changes your folder. You can search what's been read while the rest is still being read. If the job is stopped, start it again and it goes on from there.

| Command | Use |
| --- | --- |
| `shelf build PATH --name NAME` | Make a shelf from a folder |
| `shelf update NAME` | Read new and changed files, and drop deleted ones |
| `shelf status` | How far each shelf is, and what couldn't be read, by cause |
| `shelf remove-file NAME FILE` | Take a file out of every answer at once |
| `shelf held NAME` | List the files that screening holds back, and [look at one](#files-that-are-held-back). Only at a terminal |
| `shelf hold-file NAME FILE` | Take the release of a file back. Only at a terminal |
| `shelf clean NAME` | Take the text of removed, deleted and replaced files off the disk now |

Shelves lie in the folder `shelves` of the data folder, or in the one that `JR_SHELVES_DIR` names. Only the account that made a shelf can open it. A shelf holds the full text of its files, so back it up and protect it like the files themselves.

## Search by meaning

Somebody asks when workers get their wages, and the file says that employees receive their salary on the last working day. Those two sentences have no word in common, so a search by words can't find the file. For that, a small model turns up to six excerpts of each file into vectors, and the ones closest to the question come up too.

Get the two models once, on the computer that builds the shelves and on the one that searches them. Nothing is downloaded before you ask for it:

```bash
bun run models:get hotchpotch/bekko-embedding-v1-a25m cross-encoder/ettin-reranker-32m-v1-full
```

The next `shelf build` or `shelf update` then makes the vectors by itself, also for a shelf that you already have. A file can be found by its words first, and by its meaning a bit later. `shelf status` and every answer count both.

| Profile | What it does | What it needs |
| --- | --- | --- |
| `words` | Compares words only | Nothing |
| `fast` | Compares words and meaning, and both count the same | The search model |
| `best` | Takes the best files of `fast` and has a second model read each passage together with the question | Both models |

`best` is what you get without asking for one. If a model isn't there, the search uses the next profile down, and `ranking.used` in the answer names it. The same happens to `best` when a question is so long that the second model has no room left for a passage, which starts at about 750 words.

`status` calls a model `unchecked` until a question needs it. Only then are its files compared with their checksums.

A file that was found by meaning is shown with the passage that fits best, and its citation works like any other. It never gets more than `weak` as evidence for that alone, so read the passage before you use it.

The shelf remembers which version of the model made its vectors. If you search with another version, that shelf is only searched by words, and the answer says so. The next `shelf update` makes the vectors again.

Only text that has been screened and masked gets a vector. When a file changes, its vectors are made again, and when it's removed, they stop counting at the same moment as its words.

### How much it finds, and what it costs

We made four shelves from 207 GB of public files, 267,000 of them, and asked 119 questions in other words than the documents use. This is how often the right file came up, with `--min-evidence` as it is when you don't set it:

| Profile | In first place | Among the first ten | Median time |
| --- | --- | --- | --- |
| `words` | 31 of 119 | 54 of 119 | 95 ms |
| `fast` | 40 of 119 | 77 of 119 | 122 ms |
| `best` | 48 of 119 | 84 of 119 | 664 ms |

A better profile can also lose a file. `fast` brought 27 files into the first ten that `words` had missed, and lost 4 that `words` had. `best` gained 9 more and lost 2. None of the settings were chosen on these questions, but we had used them once before, to compare earlier methods.

We also asked 30 questions that no file answers. All of them got passages in every profile, 29 of them only `weak` ones and one a `strong` one, because it shared enough words with the file. So a result alone doesn't mean that the answer is there.

The times are from a computer with 4 processors, on 120 other questions. For the size of 2 TB we searched ten copies of these shelves together with 60 of those questions. There the median was 271 ms for `words`, 357 ms for `fast` and 878 ms for `best`.

Building took 3 hours and 45 minutes on 4 processors, one shelf after the other. The shelves have 11.3 GB together, and 1.2 GB of that is for the search by meaning.

## Ask before it's done

With `--as-you-go` you can point at a folder and ask right away:

```bash
jr-autorag shelf build "/srv/files/Contracts" --name contracts --as-you-go
```

The names and dates of all files can be searched first, then their first pages, then the whole text. The first pages of a PDF are screened for hidden orders before you see them, but its later pages haven't been looked at by then. If one of those holds an order, the whole file disappears from the answers. If a question fits the name of a file that hasn't been read yet, that file moves to the front. Until everything has been read, each answer says how many files are waiting and that it can still change.

## Read scanned pages

A scanned page is a picture, and without `--scans` a shelf only lists it. With `--scans`, JR AutoRAG reads the words from the picture:

```bash
jr-autorag shelf build "/srv/files/Contracts" --name contracts --scans
jr-autorag shelf update contracts --scans     # or later, for a shelf you already have
```

There are two ways:

- `--scans careful` uses [Darkline](https://github.com/anomalyco/darkline). It gets far more numbers right, so take it for contracts, invoices and court files. `bun run pdf:sync --scans` fetches Darkline and its models.
- `--scans quick` uses [Tesseract](https://github.com/tesseract-ocr/tesseract), which you install yourself. It takes about a third of the time.

We tried both on 50 scanned pages from GovDocs1 and Common Crawl that no setting was chosen on, with 4,501 words typed off by eye. The speed is from a shelf with 2,903 such pages, on a rented Linux server with 4 processors, on December 30, 2026:

| | Careful | Quick |
| --- | --- | --- |
| Words found | 97.1% | 90.6% |
| Numbers found | 86.6% | 62.9% |
| Wrong words | 109 | 406 |
| Pages in an hour | 4,300 | 13,500 |

So even the careful way misses more than one number in eight. Neither could read one of the 50 pages.

Finding a page is easier than reading every word on it. Of 30 questions written before the test, the quick way had the right page among the first ten results for all 30, the careful way for 29. Of 10 more that ask for a number or a date, both found the page and read the answer on it for all 10.

`--scans` without a word behind it is careful where Darkline is installed, and quick otherwise. The output and `shelf status` say which one it is. JR AutoRAG downloads neither program by itself, and the Docker images have neither. Both run on your computer and send nothing out. Darkline may be used under the MIT or the Apache-2.0 license, its models and Tesseract under Apache-2.0.

You can begin quickly and be careful later. The shelf remembers which program read each page, and `shelf update --scans careful` reads the quick ones again. It begins with the pages that Tesseract was least sure of, and what was read quickly can be found until then. In the careful way Tesseract still helps, if it's there, with a page that Darkline can't read or isn't sure of.

The way stays on for that shelf until you choose another one or say `--scans off`. What was read stays then.

The pictures come last, when all other text can be found already. `shelf status` says how many pages are still waiting and about how long each way takes, also before you turn it on. A stopped run goes on with the next page when you start it again. A file gets its new text when all its pages are read, the files with the fewest pages first. If a question fits a file that's still waiting, that file moves to the front.

Pages with only a stamp or a header above the picture are read too, and so are pages where another program left a broken text behind the picture. The typed text always stays as it is, and `verify` can still call it `exact`. What was read comes after it, without the lines that are typed there too. A shelf from an older version finds such pages at its next `shelf update` and reads only those files again.

If a page can't be read, it keeps the text it had and is tried again at the next update. After three runs `shelf status` counts it as failed and says why. If 20 pages fail in a row and the program seems to be the cause, the reading stops, and all pages that are left wait. A picture on which no words were found is named with its page.

**What a program reads from a picture can be wrong.** So every answer says it:

- Results and `read` have the mark `scanned`, which program read it (`read_by`), how sure it was (`certainty`, from 0 to 1) and where the lines stand on the page (`area`). If it wasn't sure enough there's also `low_certainty`, and many of the words may be wrong.
- `verify` says `found_in_text_read_from_a_picture`, never `exact`. That means the program saw these words there. Compare them with the page before you rely on them, numbers most of all.

Darkline's models are made for Chinese, Japanese and languages in Latin letters, and need no setting. Tesseract is set to English. For other languages, install their data and name them, for example `JR_SCAN_LANGUAGES=deu+eng`. That takes more time. `shelf status` and `read` name the language, and say when a page looks like another one. After you've changed `JR_SCAN_LANGUAGES`, `shelf update --scans quick` reads the pages again that Tesseract read in the old language. For Russian or Greek, say, use the quick way. Most of the pages we measured were English.

## How long it takes

We built a shelf from 38 archives of [GovDocs1](https://digitalcorpora.org/corpora/file-corpora/files/), a public collection of files from US government websites. That's 21.4 GB with 32,005 files that JR AutoRAG can read, among them 4.9 GB of plain text. On a rented Linux server with 4 processors, on December 29, 2026:

| What | Result |
| --- | --- |
| Building the shelf | 27 minutes |
| Size of the shelf | 2.9 GB |
| Memory of the main process, at most | 2.4 GB |
| A search with its answer, for 250 questions | 75 ms for a typical one, up to 185 ms for 95 of 100 |
| An update when nothing changed | 1 second |
| Screening the whole shelf again after a change of the rules | 13 minutes |

Most of the time goes into looking for hidden orders and personal data, and that depends on how much text the files hold. Your own files can take a lot longer or shorter than these.

With `--as-you-go` on 2.1 GB of the same collection, 63 of 84 questions had their file in the first ten results after 33 seconds. The whole folder took 2 minutes and 18 seconds. The questions were first lines and sentences taken from the PDFs, so they share more words with the files than a person's question would.

## What isn't in the answers

`shelf status` counts these files, so nobody takes a missing answer for a "no":

- Scans, unless you [let them be read](#read-scanned-pages). A PDF without text is listed as a scan. The same goes for single pages without text in other files.
- Files that couldn't be read, counted by cause, for example a password or a damaged file.
- Files that hold hidden orders to an AI model. They're held back by the same rules as in the app, and a person can [look at them](#files-that-are-held-back).
- Files of other kinds, such as pictures and Outlook `.msg` files.

Three kinds of files are in the answers and still need care, so every result from them has a mark:

- `read_in_part` says what's missing, for example the rows behind the 10,000th of an Excel sheet, a chart, an attachment or a page that is a picture. `shelf status` lists these files too. Pictures in a web page or a Word file aren't mentioned.
- `changed_since` means that somebody changed the file after it was read. You see the old text until the running `shelf update` gets to it, and the file counts as waiting. A change is only noticed when an update starts.
- `released_by_person` means that screening held the file back, and a person looked at it and released it.

When a new version of JR AutoRAG has other rules for hidden orders, `shelf status` says how many files were screened with the old ones. The next `shelf update` screens their text again. It only opens those files again that were held back before or that hold a phrase the new rules take out.

A new version can also have other rules for personal data. A shelf that was masked with older ones is held back: `search`, `find`, `read`, `verify` and `cite` show nothing of it, and `shelf status` counts its files. The next `shelf update` masks the stored text again before it does anything else, and then the shelf is back. A file in which the new rules hide more is read again and gets new vectors. For 1.1 GB of public files with 408 million letters of text, that took 26 seconds on 4 processors. A program that was started before the update has to be started again with the new version.

Email addresses, phone numbers and similar personal data are masked in the text and in names. `--keep-personal-data` at `shelf build` turns that off for this shelf.

On scanned pages a misread letter can hide such a number from the rules, so they also look for numbers with letters or blanks in them, and mask long numbers that the program was unsure of. On bad scans some still get through, email addresses most of all. We printed 180 made-up values on a bad scan, 60 of each kind. With the careful way 4 phone numbers, no social security number and 21 email addresses could still be recognized, with the quick way 0, 2 and 1. On a clean scan none could. Of 9,687 words on 74 other public pages the added rules masked 13 with the quick way, and 6 of 9,921 with the careful way.

Each file is read in a process of its own, without a network and with limits on time and memory. A damaged file can end that process, but the job goes on with the next one.

## Files that are held back

Screening also holds back some harmless files, such as an article about AI models. `shelf status` counts them. To see which ones they are, open a terminal:

```bash
jr-autorag shelf held contracts                # the list
jr-autorag shelf held contracts 1a2b3c4d5e6f   # one file from it
```

The second command reads the file again and shows its name, each sentence that holds it back and the text around it. That includes the title inside the file and the names of its sheets and attachments. It waits for Enter whenever the screen is full. Lines from the file begin with `|` or `>`, and `>` marks what was found. Signs that could steer your terminal are written out, such as `<U+001B>`. Personal data is masked if the shelf masks it, and what is masked there is masked in every answer. Only a later version with other rules for personal data can change that.

Then it asks whether you release this one file, and you type the number it shows. There's no way to release several files at once. Screening can miss things, so if you don't know the file, open it and read it first.

Some files can't be released: those with more than 1,000 such sentences, with one that goes on for thousands of letters, or where screening still finds something without the sentences you were shown. Then the command says so and doesn't ask.

After the release the file can be found like any other, and every result, `read` and `verify` from it has the mark `released_by_person`. If an update is running, that one or the next one puts the file on the shelf. Phrases that JR AutoRAG replaces by `[FILTERED]` in every file stay replaced.

**A release is for the file as you saw it.** The file is held back again, and the list says why, when:

- the file changes, or is renamed or copied. Then the new name isn't released.
- its text is read differently than before, for example because more of its scanned pages were read.
- a new version of JR AutoRAG finds another sentence in it. If it finds the same ones or fewer, the release stays.

To take a release back:

```bash
jr-autorag shelf hold-file contracts 1a2b3c4d5e6f
```

The file is gone from searches, `read` and old citations when the command ends. If an update is running, the file comes back to the list of held files with the next one. On a full disk the command can fail. Then it says that the file is still in the answers: make room and run it again.

A file beside the shelf, such as `contracts.releases.log`, notes each release and each time one was taken back: the account, the time, the file with its SHA-256, and the version of the screening. If a release is cut off in the middle, there can be a line for one that didn't happen. Taking a release back also works when the note can't be written, and the command says that the line is missing. The list shows how things stand.

Releases outlast updates and `shelf clean`. If you delete the folder of a shelf and build it again, they're gone, because the new shelf has a new key and knows nothing of the old one. Look at those files again then.

**Use the same version of JR AutoRAG everywhere.** An older version that can't release files opens the same shelf, but shows released files without the mark `released_by_person`. If it updates the shelf, all releases are gone, and the next update with a newer version holds those files back again.

**What this protects against, and what not.** Agents get no tool for this, and the two commands only exist at a terminal. They take no answer from a pipe, a file, an option or an environment variable. But a program that has a full shell under your account can open a terminal of its own and do whatever you can. So give an agent the MCP server or a [container that can only search](#one-server-two-people-three-shelves), not a shell with the account that keeps the shelves. Releasing a file needs the right to write to the shelf, so nobody can do it from such a container.

## Who may read what

**JR AutoRAG doesn't take over the rights from your file server or SharePoint.** You decide them when you make the shelves. Make one shelf for each group of people who may read the same files, and give each person only their own shelves.

A person's answers come from those shelves alone. The names, counts and scores don't depend on what other shelves hold, and they don't say that there are others.

When somebody loses the right to a file, take it out with `shelf remove-file`, or move it to another folder and run `shelf update` on both shelves.

A removed file is in no answer from the moment the command ends, not even in an MCP server or container that was started before. It has no influence on scores and counts either. It also stays out when it's renamed or copied, as long as nothing in it has changed. An edited copy under another name is a new file. The text of a removed file is on the disk until the next clean-up, which an update does by itself after a day. `shelf clean` does it now.

## One server, two people, three shelves

Let's say a law firm has three folders on its server. Everybody may read `office`. Anna works on family law and Ben on tax law, and neither may see the other's files.

One account makes the shelves and keeps them up to date. It's called `shelves` here, and it's the only one with the right to read all three folders. Run these as that account:

```bash
export JR_SHELVES_DIR=/srv/shelves
jr-autorag shelf build /srv/files/office --name office
jr-autorag shelf build /srv/files/family --name family
jr-autorag shelf build /srv/files/tax --name tax
```

A nightly job then runs `jr-autorag shelf update` for each of them.

People don't get that account. Each of them gets a container that can only search. Build the image once:

```bash
docker build -t jr-shelf-reader -f api/Dockerfile.reader api
```

That one is 263 MB and searches by words. To search by meaning as well, build the larger one with 535 MB:

```bash
docker build -t jr-shelf-reader --build-arg PACKAGES=reader-models -f api/Dockerfile.reader api
```

The models aren't in the image. Put them in a folder of the server that the `shelves` account can read, and add `-v /srv/models:/models:ro` when you start a container. `JR_MODEL_DIR=/srv/models` in front of `bun run models:get` puts them there.

This starts Anna's container with their two shelves:

```bash
docker run --rm -i --read-only --network none --tmpfs /tmp \
  --cap-drop ALL --security-opt no-new-privileges \
  --user "$(id -u shelves):$(id -g shelves)" \
  -v /srv/shelves/office:/shelves/office:ro \
  -v /srv/shelves/family:/shelves/family:ro \
  jr-shelf-reader
```

Ben's is the same with `tax` in place of `family`. The container is an MCP server on stdin and stdout, and it's gone when the connection ends. It has no network and can't write to a shelf, and Ben's shelf isn't there at all. `--user` is needed because only the account that made the shelves can open them.

To ask one question from the command line, put it at the end:

```bash
docker run ... jr-shelf-reader search "notice period for the lease"
```

A few things to get right on the server:

- Mount single shelves, never the whole folder `/srv/shelves`.
- Don't let people start containers themselves. Whoever may use Docker can mount any folder. Let a service that knows who is signed in start the container and choose the shelves.
- Your agent needs a network to reach its model, so it runs outside this container. What it reads here goes to that model.
- In a container a question can't move files to the front while a shelf is being read with `--as-you-go`, because that would mean writing to the shelf.

An update reaches a running container by itself. The next question sees the new state, and never half of it. If the update takes out or replaces a file while a question is being answered, the search begins again, and after three times it says that the shelf isn't ready. If you delete the folder of a shelf and build it again, start the containers again too. Until then they answer that the shelf isn't there.
