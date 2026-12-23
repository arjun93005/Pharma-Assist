# Pharma Assist

**A drug safety investigator built around an evidence graph.** Ask "Can this medicine cause this side effect?" and AI agents gather FDA reports, the official label and published studies. They link everything in one graph, look for gaps and contradictions, and write a report. A person makes the final decision.

The project also includes an assistant that answers questions about a company's documents and sales.

> For research and learning only, not medical advice. The investigator uses real public data. The company in the assistant, with its products and figures, is fictional.

## The investigator

```mermaid
flowchart LR
    Q[Question] --> P[Plan]
    P --> A[FDA reports] & B[Drug label] & C[Studies]
    A & B & C --> G[(Evidence graph)]
    G --> K{Critic: gaps or conflicts?}
    K -->|yes, search again| A & C
    K -->|no| V[Verdict by fixed rules] --> W[Report] --> H{Person decides}
    H -->|look further| K
    H --> D[Approved or rejected]
```

**The graph is the shared memory.** There is no manager agent passing messages. Each specialist adds evidence that supports the claim, contradicts it or is unclear, and always keeps its source. What is missing from the graph decides what happens next.

**Models read, code decides.** This is the main design rule:

| Done by a model | Done by code |
| --- | --- |
| Choosing search terms | Counting reports and computing PRR, ROR and chi-squared |
| Reading what a study measured and found | Deciding whether that supports the claim, rules out the risk or is inconclusive |
| Copying a quote as proof | Checking that every quote really appears in the source |
| Suggesting other explanations | Finding gaps in the graph |
| Writing the report | The verdict, and removing statements without evidence |

**A person has the last word.** The workflow saves its state and stops until someone approves, rejects or asks for more. It can wait for days and survives a restart.

### It learns from its mistakes

```
find mistakes -> propose one change -> test it -> test on hidden cases -> a person activates it
```

`uv run pharma-assist improve` studies the cases it got wrong and proposes changes to its **playbook**: thresholds, weights and advice for each agent. It cannot edit code. A change is kept only if it helps on the practice cases and does no harm on hidden cases the improver never sees. Advice that names a test medicine is refused, because that would be memorising the answers. Every version is a file in [`playbooks/`](playbooks), so any change can be read and undone.

### How it is scored

`uv run pharma-assist benchmark` runs pairs of medicines and side effects at two levels. Half of each level are real links, and half of each are kept hidden from the improver.

- **Standard:** 24 pairs, either well known or with no accepted link.
- **Hard:** 28 pairs chosen to mislead. Some are real but rare, slow or small. Others are false alarms from early studies, publicity or a sister drug. Each lists its trap, its evidence and a source in [`evals/safety-hard.jsonl`](evals/safety-hard.jsonl).

Run one level with `--level hard`. **The label is hidden from the agents**, because it would give the answer away. Results are saved in `evals/results/`, next to the score that FDA report counts reach on their own.

The standard level:

| `gpt-oss-20b`, label hidden | Right | Real links found | False links ruled out |
| --- | --- | --- | --- |
| Practice cases | 12 of 12 | 6 of 6 | 6 of 6 |
| Hidden cases | 12 of 12 | 6 of 6 | 6 of 6 |

An earlier version got 22 of 24. It missed canagliflozin and diabetic ketoacidosis, and ibuprofen and gastrointestinal bleeding. The ibuprofen miss came from searching FDA reports with American spelling and reading inconclusive studies as proof of safety. Read the new score with care: each case was scored once, model answers vary between runs, and the hidden cases had also been run on the earlier version.

On this level, report counts alone get 21 of 24, so it leaves the agents little to add.

The hard level, practice cases only:

| `gpt-oss-20b`, label hidden | Right | Real links found | False links ruled out |
| --- | --- | --- | --- |
| The agents | 13 of 14 | 7 of 7 | 6 of 7 |
| FDA report counts alone | 10 of 14 | | |

The miss is empagliflozin and lower limb amputation, a false alarm that it called a possible signal. Two problems found while running these cases were fixed before the final score: one unusable reply from the critic stopped an investigation, and FDA reports were searched for "amputation of toe" when they say "toe amputation".

The 14 hidden hard cases:

| Hidden hard cases | Right | Wrong | No verdict |
| --- | --- | --- | --- |
| First run of each case | 11 | 0 | 3 |
| After fixing the causes | 13 | 0 | 1, not rerun yet |

Report counts alone also got those 13 right, so on this set the agents added no accuracy. The three without a verdict ended in "not enough data". For citalopram and QT prolongation, and minocycline and drug-induced lupus, the model chose reaction names that no FDA report uses. For semaglutide and suicidal ideation, openFDA gives the drug's reports no standard name. The app now falls back on the FDA's own reaction names and on the active substance in the report. Those fixes were made after seeing the failures, so only the first row is a hidden result.

The name lookup matches words, so it cannot link "kidney stones" to "nephrolithiasis". It also starts only when none of the chosen names exist. For clopidogrel and cancer the names existed but are rarely used, so that right answer rests on only 4 reports.

### What its verdicts mean

- **Known risk:** the official label already warns about it.
- **Possible signal:** report counts and studies together pass the limit in the playbook.
- **Weak evidence** or **no signal:** they do not.
- **Not enough data:** a source failed, or the search terms match no FDA report for any medicine. The system never treats missing data as good news.

"No difference was found" is not the same as "it is safe". A study counts against a link only if it measured that reaction with that medicine, and its whole 95% confidence interval lies below 1.3.

FDA reports are voluntary, name several medicines at once and can be wrong. They can show that something deserves a closer look. They cannot prove that a medicine caused it.

## The assistant

| Question | How it is answered |
| --- | --- |
| "What is the maximum dose of Velortin?" | Searches documents and cites the passages |
| "Which region sold the most Dermovair in 2025?" | Writes SQL, runs it and shows the query |
| "What reactions are reported most for metformin?" | Calls the live openFDA API |
| "What is the half-life of Velortin?" | Says it cannot find a supported answer |

It also extracts structured adverse event reports from free text (`POST /v1/extract`).

### How it works

```mermaid
flowchart LR
    Q[Question] --> R{Route}
    R -->|documents| S[Hybrid search] --> G{Relevant?}
    G -->|no| W[Rewrite query] --> S
    G -->|yes| A[Write answer]
    R -->|tools| T[Agent] <--> M[MCP tools]
    R -->|out of scope| F[Reply]
    A --> V{Supported by evidence?}
    T --> V
    V -->|no, once| A
    V -->|no, once| T
    V -->|yes, or refuse| F
```

- **Workflow:** a LangGraph `StateGraph` with loops for rewriting a failed search and correcting an unsupported answer. Both loops have limits.
- **Retrieval:** Markdown is split by heading, then by length. Qdrant (vectors) and BM25 (keywords) each search, and reciprocal rank fusion combines the results.
- **Tools:** three MCP servers. `analytics` offers SQL and exact arithmetic, `openfda` offers FDA labels and report statistics, and `pubmed` finds studies. The app starts them by itself. `openfda` can also run on its own over HTTP, as it does in Docker.
- **API:** async FastAPI with validation, streaming progress, time and concurrency limits, one error format and an optional API key.
- **Models:** set as `provider:model`, so switching between Groq, OpenAI, Anthropic, Gemini or Ollama needs no code change.

## Run it

**On Windows**, double-click `setup.cmd`. It installs what is missing, checks every part and starts the app. The steps below do the same by hand.

You need [uv](https://docs.astral.sh/uv/) and a [Groq API key](https://console.groq.com/keys).

1. Copy `.env.example` to `.env` and add your key.
2. Install and start:

   ```
   uv sync
   uv run pharma-assist serve
   ```

3. Open <http://localhost:8000>. The API documentation is at <http://localhost:8000/docs>.

The first start downloads a small embedding model.

To run everything with Redis, a Qdrant server and a background worker instead: `docker compose up --build`.

| Command | Purpose |
| --- | --- |
| `uv run pharma-assist investigate "..."` | Investigate a possible side effect in the terminal |
| `uv run pharma-assist benchmark` | Score the investigator on known cases |
| `uv run pharma-assist improve` | Learn from mistakes and propose a new playbook |
| `uv run pharma-assist playbook` | List playbook versions, or switch with `--use 2` |
| `uv run pharma-assist ask "..."` | Answer one question in the terminal |
| `uv run pharma-assist eval retrieval` | Measure search quality, no API key needed |
| `uv run pharma-assist eval answers` | Run the full workflow and grade it with an LLM judge |
| `uv run pharma-assist export` | Write a sales summary to Excel, with live formulas and a chart |
| `uv run pytest` | Run the tests, no API key needed |

The server also writes its log to `data/state/app.log`. Stop the server before using `ask` or `eval answers`, because the local index allows one process at a time.

## API

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/investigations` | Start an investigation |
| `GET /v1/investigations/{id}` | Progress, evidence graph and report |
| `POST /v1/investigations/{id}/review` | Approve, reject or look further |
| `POST /v1/ask` | Answer a question. Send back `thread_id` to ask a follow-up |
| `POST /v1/ask/stream` | The same, with each step sent as a server-sent event |
| `POST /v1/extract` | Extract an adverse event from free text |
| `POST /v1/extract/jobs` | Queue a report and return at once (needs Redis) |
| `GET /v1/extract/jobs/{id}` | State and result of a queued report |
| `POST /v1/documents` | Add or replace a Markdown document |
| `GET /v1/metrics` | Answer counts, cache hit rate, p50 and p95 latency |
| `GET /health` | Status, model and connected tools |

## Batch work

**Extraction queue.** A batch of safety reports would hold requests open for minutes, so the API puts each one on a Redis Stream and a worker processes it. A job is removed only after its result is saved, so another worker can take over if one crashes. Failed jobs are retried twice, and report text is deleted afterwards.

**PySpark trends.** [`pipelines/sales_trends.py`](pipelines/sales_trends.py) cleans raw sales rows, then computes the 3-month average, monthly growth and region share, and writes Parquet partitioned by product. Docker supplies Java and works the same on Windows:

```
docker compose run --rm --build spark
```

## Deployment

- **CI** ([`ci.yml`](.github/workflows/ci.yml)) checks style, runs all tests, gates on retrieval quality, validates the Kubernetes files, then builds the images and starts the full stack.
- **Release** ([`release.yml`](.github/workflows/release.yml)) publishes the image to GitHub Container Registry when a tag such as `v1.0.0` is pushed.
- **Kubernetes** ([`k8s/`](k8s)) describes the API, workers, FDA server, Redis and Qdrant with standard resources, so it suits any cluster.

To deploy, put your image name in `k8s/kustomization.yaml`, then:

```
kubectl create namespace pharma-assist
kubectl -n pharma-assist create secret generic pharma-assist --from-literal=GROQ_API_KEY=... --from-literal=APP_API_KEY=...
kubectl apply -k k8s
kubectl -n pharma-assist port-forward service/api 8000:80
```

Workers scale with `kubectl -n pharma-assist scale deployment/worker --replicas=4`. The API stays at one copy, for the reason given under Limits.

## Evaluating the assistant

**Retrieval** is measured on 32 questions with hit rate, MRR and nDCG. Many are worded differently from the documents on purpose, such as "kidneys are failing" for "renal impairment". The run compares keyword, vector and hybrid search, with sections kept whole or split.

The table below uses the offline `hash` embedding that CI uses. It matches spelling, not meaning, so treat it as a baseline.

| Whole sections | hit@5 | hit@1 | MRR | nDCG@5 |
| --- | --- | --- | --- | --- |
| Keyword | 0.812 | 0.594 | 0.681 | 0.706 |
| Vector | 0.875 | 0.531 | 0.664 | 0.705 |
| Hybrid | **0.875** | **0.594** | **0.708** | **0.749** |

**Answers** are graded on 16 questions for routing, tool use, refusals, faithfulness, relevance and correctness. A larger model acts as the judge. For sales questions, the correct value comes from a reference SQL query.

Each run saves its report in [`evals/results`](evals/results). CI fails if hybrid hit@5 falls below 0.85.

## Design decisions

- **Answers are checked before they are shown.** This costs one extra model call and rules out word-by-word streaming, so the API streams progress instead. In this field a wrong dose is worse than a short wait.
- **SQL written by the model is untrusted.** SQLite enforces the limits: a read-only file, an authoriser that allows only reads, a time limit and a row limit.
- **The cache does not rely on similarity alone.** "Maximum dose of Velortin" and "maximum dose of Corvantel" look almost the same to an embedding model. Product names, numbers and words like "minimum" must match exactly.
- **The investigator is a graph, not a hierarchy.** A manager agent would add calls and lose detail in every handover. Gaps in shared evidence are a clearer reason to keep searching.
- **The improver changes settings, not code.** Each change is small, readable and limited, which matters where decisions are audited.
- **Failures stay contained.** If the FDA server or the cache is down, the rest keeps working. A failed tool call goes back to the agent so it can correct itself.
- **Indexing is incremental.** Only new or changed documents are embedded again.

## Limits

- If a question uses a brand or foreign name, the investigator checks in FDA reports that it means the medicine the model chose, and refuses if it cannot tell. Many brands sold only outside the US are refused, and so are some misspellings. The active ingredient always works best.
- A drug can have hundreds of labels. The investigator searches the safety sections of all of them, then reads one that matches, preferring tablets and injections over eye drops, creams and mixtures. If only mixtures with other medicines warn about the reaction, the label counts as unclear, because it does not say which medicine is to blame.
- The benchmark has 52 pairs, chosen from published evidence but not reviewed by a clinician. It is too small to prove a small improvement. Some hard cases rest on studies of a whole drug class or have wide ranges, as their entries say.
- Pairs on which good studies disagree were left out, such as ranitidine and cancer.
- The documents and question sets are small, so scores show relative quality only.
- Investigations are saved, but conversations with the assistant are lost on restart.
- One API process serves all requests. To run several, use Qdrant and Redis servers and a shared LangGraph checkpointer.
- The API key check is a single shared key, not user accounts.

## Project layout

```
src/pharma_assist/
  investigator/
    workflow.py    LangGraph workflow: specialists, critic, report, human review
    evidence.py    the evidence graph, its gaps and the verdict rules
    statistics.py  PRR, ROR and chi-squared
    benchmark.py   scoring on known cases
    improver.py    the self-improvement loop
    playbook.py    versioned settings the improver may change
    service.py     background runs that survive a restart
  graph.py         LangGraph workflow of the assistant
  assistant.py     connects the parts; used by the API, terminal and evaluation
  api.py           FastAPI service
  rag/             chunking, embeddings, hybrid index
  mcp_servers/     analytics, openFDA and PubMed
  database.py      schema, demo data, safe queries
  cache.py         exact and semantic cache, in memory or Redis
  extraction.py    adverse event extraction
  jobs.py          extraction queue and worker
  excel.py         Excel export
  evaluation.py    retrieval metrics and LLM judge
  prompts.py       every prompt
pipelines/         PySpark job
k8s/               Kubernetes files
playbooks/         versions of the investigator's settings
data/corpus/       fictional documents
evals/             question sets and results
tests/             unit and end-to-end tests
```
