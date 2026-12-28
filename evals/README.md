# How good is it?

Two questions: does the search put the right file first, and does that help an agent?

## The search

### Questions

[questions.jsonl](questions.jsonl) holds 114 questions about four projects at fixed commits.

- **24 written by hand** about cocode 0.1, such as "merge overlapping line ranges". Each has one
  right function.
- **90 commit messages** from Scrapy (Python), Caddy (Go) and Vue (TypeScript), 30 each. All were
  committed after the snapshot that is searched, and the right files are those the commit changed.
  They are asked twice: as written, and without names from the code. "caddyhttp: Reject repeated
  expression matchers in a matcher set" becomes "Reject repeated expression matchers in a matcher
  set". [mine.py](mine.py) picks them by fixed rules.

Half of the questions were used for tuning. The other half was only looked at to check the result.

Two sets came later and are counted on their own: 30 commit messages from Kingfisher (Swift), picked by
the same rules, and [six questions with several steps](flows.jsonl).

An answer has 8 files. MRR is the average of 1 for a right file in first place, 1/2 for second, 1/3
for third, and so on.

### Results

| | MRR | Right file first | In the first 5 |
|---|---|---|---|
| **Written by hand** | | | |
| 0.1.2 | 0.47 | 21% | 100% |
| 0.1.2 with its reranker | 0.77 | 67% | 100% |
| 0.2, only words | 0.84 | 75% | 100% |
| 0.2, only meaning | 0.89 | 79% | 100% |
| **0.2** | **0.91** | **83%** | **100%** |
| 0.2 with the reranker | 0.91 | 83% | 100% |
| **Commit messages** | | | |
| 0.1.2 | 0.69 | 56% | 90% |
| 0.1.2 with its reranker | 0.72 | 62% | 90% |
| 0.2, only words | 0.70 | 59% | 83% |
| 0.2, only meaning | 0.79 | 69% | 93% |
| **0.2** | **0.83** | **74%** | **94%** |
| 0.2 with the reranker | 0.85 | 78% | 96% |
| **Commit messages without names** | | | |
| 0.1.2 | 0.57 | 46% | 71% |
| 0.1.2 with its reranker | 0.62 | 54% | 77% |
| 0.2, only words | 0.59 | 46% | 77% |
| 0.2, only meaning | 0.61 | 51% | 76% |
| **0.2** | **0.66** | **56%** | **81%** |
| 0.2 with the reranker | 0.68 | 58% | 82% |

0.1.2 is the published package, asked through its own tool. It used Mistral's `codestral-embed`, and
Cohere's `rerank-v3.5` where it says reranker. 0.2 used its defaults.

Per question, 0.2 is ahead of 0.1.2 by 0.19 MRR (95% interval 0.13 to 0.25), and of 0.1.2 with its
reranker by 0.09 (0.04 to 0.14). On the questions that were not used for tuning, it is 0.15 (0.06 to
0.24) and 0.08 (0.01 to 0.15). With the same embedding model as 0.1.2, the lead is as large.

### Swift

Version 0.2.0 split Swift at blank lines, so no piece had a name. Now it is split by function, like the
other languages. 30 commit messages from Kingfisher:

| | MRR | Right file first | In the first 5 |
|---|---|---|---|
| 0.2.0 | 0.67 | 60% | 73% |
| **By function** | 0.70 | 63% | 87% |
| 0.2.0, messages without names | 0.53 | 47% | 57% |
| **By function**, messages without names | 0.50 | 37% | 70% |

The right file is among the first five more often. Which file comes first did not change by more than
chance: the 95% intervals for the difference in MRR are -0.04 to 0.12, and -0.10 to 0.05. The larger
gain is in the answer itself, which now names functions where it used to show `import Foundation`.

### Questions with several steps

"How does an image get from a URL to the screen: an image view starts loading it, the caches are
checked, it is downloaded, ..." Six questions like this one name 4 to 6 steps each, and 27 files carry
them out. [flows.py](flows.py) asks them in different ways:

| | Right files found | Characters to read |
|---|---|---|
| One question, 8 files | 56% | 11,000 |
| One question, 15 files | 67% | 13,000 |
| One question, 30 files | 74% | 16,000 |
| **A question per step, 5 files each** | **85%** | 35,000 |
| A question per step, 8 files each | 85% | 38,000 |
| A question per step, joined to 15 files | 67% | 10,000 |

One question about everything becomes one vector, which is mostly about the main topic. So the tool
tells agents to make a call per step. Claude Haiku 5.5 got the six questions three times with that
advice and three times without. It found 75 of 81 files either way, because it looks for the rest with
grep. With the advice it searched twice instead of once, and opened 1.8 files instead of 2.9.

### Embedding models

MRR, averaged over the three sets:

| | Numbers per vector | MRR |
|---|---|---|
| Google `gemini-embedding-2` | 768 (default) | 0.80 |
| | 1,536 | 0.81 |
| | 3,072 | 0.81 |
| Mistral `codestral-embed` | 1,024 (default) | 0.80 |
| | 3,072 | 0.81 |
| Cohere `embed-v5.0-pro` | 1,024 (default) | 0.78 |
| OpenAI `text-embedding-3-small` | 768 (default) | 0.80 |
| | 1,536 | 0.80 |
| OpenAI `text-embedding-3-large` | 1,024 | 0.79 |

None of these differences is larger than the margin of error. OpenAI's small model costs less than a
sixth of the large one, so it is the default for that service.

### What was tuned

- **No correction for length in BM25.** The usual one favours short pieces. The less of it, the
  better the results were, in all four projects.
- **Later matches in a file count 0.3 of the one before.** With 0, only the best piece of a file
  counts.

Each was worth about 0.03 on the tuning half. To avoid picking a lucky value, both were averaged over
36 or more variations of the other settings. On the other half, the two together raised the average of
the sets from 0.82 to 0.84.

### What did not help

- Longer vectors, more candidates per search, and other weights for names and paths.
- Leaving out import blocks and other small pieces.
- Splitting long pieces with a grammar of the language instead of at blank lines. There was no
  difference, and CocoIndex's grammar for Ruby ended the whole process on some files.
- PostgreSQL's `ts_rank` instead of BM25: 0.01 worse. `ts_rank_cd` with one word at a time gives
  BM25's counts at the same speed.
- Letting the reranker decide the order. As a third vote it adds 0.02, and it moved 15 answers up and
  2 down.
- Naming files that several results use, but that are not among them. With the best of 13 rules, 1 in
  80 of those was right on the tuning half. The last file of an answer is right in 1 of 22.
- Joining the answers to several questions in one, as the table above shows.
- An approximate index for vectors (HNSW). For 43,000 pieces it saves 20 ms per search and needs a
  minute to build.

### Speed

Django: 3,025 files, 43,199 pieces, on a laptop with an Apple M2 Pro, without the time the embedding
service takes.

| | |
|---|---|
| First index | 5.0 s |
| Rebuilding it with vectors from the cache | 3.7 s |
| Checking for changes | 0.1 s |
| Update after one file was edited | 0.2 s |
| Search | 30 ms, 95% under 108 ms |
| From an edit to the answer, if the service takes 0.43 s per request | 0.8 s |

Where the time went before, and what was not worth it:

- **Vectors as text.** CocoIndex's connector for PostgreSQL writes them number by number, which took
  12 of 22 seconds. As binary, all vectors of Django take half a second.
- **Working out who imports what.** This took 0.9 s after every edit, most of it in `pathlib`. With
  plain strings it takes 0.06 s.
- **Rewriting our own code in C.** Reading and splitting all of Django takes 2.5 s, and 1.7 s of that
  is spent in tree-sitter, which is C already. So this would save less than a second, once.
- **More requests at once.** Google embedded 239 pieces per second with 4 requests at a time and 164
  with 8. With 16, half of them failed. Other connections may allow more.

## The agent

[agents.py](agents.py) gives Claude Haiku 5.5 the 42 commit messages of the untuned half, without
names. It has to say which files to change. It can always read files and use grep and glob. In half of
the runs it also has cocode, and nobody tells it to use it. It did in 41 of 42.

| Average of 42 tasks | Without cocode | With cocode |
|---|---|---|
| A right file among the answers | 83% | 88% |
| A right file named first | 79% | 76% |
| Steps | 6.0 | 4.0 |
| Time | 16 s | 11 s |
| Tokens | 43,700 | 34,900 |
| Cost | 0.28 cents | 0.25 cents |

The effort is clearly lower. The differences in what it found are not larger than chance: an earlier
run with vectors of 3,072 numbers gave 90% and 90% for the first line, and 71% and 79% for the second.

## Limits

- The questions written by hand come from the author of the search.
- A commit's files are not the only useful answer to its message.
- The commit messages only ask about implementation code, so they say nothing about how tests, docs
  and configuration should rank.
- The agent was only tested with a small model. In a trial with three tasks, Claude Sonnet 5.6 used
  cocode in two of them. It solved all three with and without it.
- Scrapy, Caddy, Vue and Kingfisher are well known, and their names are good. Both help grep.
- There are only six questions with several steps. The author wrote them, and looked up the right files
  with grep before the first search.

## Run it

You need a PostgreSQL database and a key for the embedding service. The first run indexes all five
projects, which costs about $0.75 with Google. After that, only the questions are sent.

```bash
createdb cocode_evals
uv run python evals/run.py --methods words meaning hybrid
uv run python evals/run.py --half tuning          # while you change something
uv run python evals/run.py --half held-out        # once, at the end
uv run python evals/flows.py                      # questions with several steps
uv run python evals/agents.py --limit 2           # needs Claude Code. About 1 cent
```
