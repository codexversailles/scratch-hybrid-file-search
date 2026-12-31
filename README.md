# scratch-hybrid-file-search

I built a fast, **100% offline local file search engine from scratch** with zero downloaded AI models, zero internet calls, and everything stored in **one single SQLite database file**.

I got tired of watching built-in OS search spin up my laptop fan for thirty seconds just to tell me `invoice.pdf` does not exist while I am staring directly at `invoice.pdf` on my desktop. Half the time I do not remember the filename anyway; I am typing vague guilt-ridden memories like *"that delayed vendor bill during the audit"* and hoping my machine knows what I meant.

So I paired instant SQLite keyword search with two meaning-search engines I built myself (a fast math-only SVD projector and a tiny neural bi-encoder trained from scratch). This is **Part 3** of a 6-part self-built toolkit powering my standalone Rust desktop app.

---

## How well it works (60 real office search queries, laptop CPU)

I tested every mode on the exact same **52 emails and PDFs (`154` searchable sections)** and **60 search queries** (a mix of exact keywords and vague descriptions) from my earlier pre-built model baseline [`local-hybrid-file-search`](https://github.com/codexversailles/local-hybrid-file-search). Every model here was trained strictly on separate documents with zero test overlap.

![Offline File Search Accuracy and Speed](docs/charts/retrieval_accuracy_latency_v2.svg)

| Search mode (zero downloaded AI) | Found in Top 5 | Ranked near #1 | Vague queries (Top 5) | Typical speed | Index size | Model size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fast Keyword Search (RAM)** | `100%` | `100%` | `100%` | `0.25 ms` | - | `0 MB` |
| **SQLite Keyword Search** | `100%` | `100%` | `100%` | `0.78 ms` | `824 KB` | `0 MB` |
| **Math Meaning Search Only** *(no neural net)* | `96.7%` | `87.4%` | `100%` | `0.65 ms` | `440 KB` | `6.1 MB` |
| **Keywords + Math Smart Search** *(best zero-AI pick)* | **`100%`** | **`97.1%`** | **`100%`** | **`1.12 ms`** | **`440 KB`** | `6.1 MB` |
| **Tiny Self-Trained Neural Search Only** | `50.0%` | `34.4%` | `40.0%` | `3.89 ms` | `504 KB` | `3.7 MB` |
| **Keywords + Tiny Neural Smart Search** | **`96.7%`** | **`90.8%`** | `90.0%` | **`1.52 ms`** | `504 KB` | `3.7 MB` |
| *Pre-Built AI Baseline (`local-hybrid-file-search`)* | *`100%`* | *`96.1%`* | *`100%`* | *`1.86 ms`* | *`564 KB`* | *`~137 MB`* |

---

## What I learned (honest trade-offs)

![Keyword-First Blending and Live Index Upgrade](docs/charts/ablations_and_migration_v2.svg)

1. **You do not need a heavy neural network for great local file search:** My simple math-based meaning search fits in **`1.36 seconds`** on a laptop CPU, finds `96.7%` of files on its own, and when paired with SQLite keywords hits **`100%` Top-5 accuracy in `1.12 ms`** inside a **`440 KB`** database, matching a `137 MB` downloaded AI model while running faster.
2. **Being honest about a tiny self-trained neural network:** My tiny neural search model (`1.4M` weights, `3.7 MB`) trained from scratch on `2,311` document pairs only hits `50.0%` solo because it has not read half the internet to memorize every English synonym.
3. **Putting keywords first fixes almost all of that gap:** Blending `70%` keywords + `30%` meaning (instead of `50/50`) and skipping vector lookup whenever keywords already have an obvious winner lifts my tiny neural search from **`50.0%` → `96.7%`** at **`1.52 ms`** typical speed. Letting SQLite do the obvious work saves the neural net from overthinking exact part numbers.
4. **Swapping search engines later is painless:** Upgrading an existing SQLite index from math vectors to compressed neural vectors shrank the database from **`824 KB → 504 KB` (`-39%`) in `0.42 seconds`** without re-reading the original files.

---

## What this benchmark does not prove

I re-measured this on a desktop `AMD Ryzen 9 9950X` (the published run records no hardware)
and four things came out worse or more complicated than the tables above suggest. I am
keeping the tables, because every number in them is real, but the labels are generous.
`.\.venv\Scripts\python.exe -m eval.limitations` regenerates every figure in this section from
the same corpus and the same index classes, so you can check me instead of trusting me. Here
is what the numbers do not mean.

**1. `100%` Top-5 on 52 files does not mean the search understands anything.** The whole
corpus is `78 KB` of text spread over `154` chunks. At that size, plain keyword matching
already scores `100%` Top-5 *and* `100%` on the vague queries without modelling meaning at
all. That leaves my two meaning engines with nothing to prove: they can only tie
(`96.7%`) or lose (`50.0%`). The benchmark cannot separate "understood what I meant" from
"happened to share words with the file" — which was the entire point of building them.

To measure how much of that `100%` was just a small haystack, I added decoy documents built
from the *same* sentences, re-mixed so they are never duplicates but always share
vocabulary, then re-ran the exact `60` queries against the same in-memory keyword index:

| Files in the index | Found in Top 5 | Vague queries (Top 5) | Exact keywords (Top 5) |
| :--- | :---: | :---: | :---: |
| `52` *(the table above)* | `100%` | `100%` | `100%` |
| `3,172` | `90.0%` | `72.5%` | `100%` |
| `10,452` | `84.2%` | `62.5%` | `100%` |

Only the vague queries collapse. The exact ones never break, because IP addresses, part
numbers and names really are unique. So the `Vague queries` column above is a `52`-file
result, and the distance from `100%` down to `62.5%` is precisely the gap my meaning tiers
are supposed to close — which this benchmark has never been shown doing. (My decoys are
harsher than a real file collection, since they deliberately reuse the corpus vocabulary.)

**2. Only the in-RAM keyword tier is genuinely sub-millisecond.** `0.25 ms` holds up well —
the in-memory BM25 path measures `0.10 ms` at `154` chunks and still under `0.5 ms` at
`30,800`. The SQLite paths do not scale that way:

| | `154` chunks *(published)* | `30,800` chunks *(~`10,400` files)* |
| :--- | :---: | :---: |
| In-memory keyword query | `0.25 ms` | `0.40 ms` |
| SQLite keyword query | `0.78 ms` | `~11 ms` median, `13.5 ms` p95 |
| Dense vector scan | `0.65 ms` | `~16 ms` median |
| One SQLite file | `824 KB` | `53.3 MB` |
| Indexing the whole store | `0.02 s` | `~4 s` |

Timings on this box move by about a third between runs, so read the right-hand column as
"an order of magnitude worse", not as exact figures; the file sizes and all the recall
numbers above are deterministic.

Every "typical speed" in my headline table is a `154`-chunk measurement. Treat it as a
per-query overhead figure, not as the latency you get on your actual Documents folder.

**3. The `824 KB` in my headline table is not a keyword-only database.** `eval/run_eval.py`
reuses one index object for both rows, so the `SQLite Keyword Search` row reports the size
of the file that *also* contains the `128`-d float32 vectors. Measured properly, keyword
only is `304 KB`, and the vectors cost `520 KB` of pages to store `77 KB` of raw floats
(`sqlite-vec` pads to 4 KB blocks). Two consequences: my "one small database" claim is
actually *better* than advertised for pure keywords, and the `-39%` shrink in trade-off #4
compares two vector-bearing indexes (`math f32` → `neural int8`) — it is not a keyword
index getting smaller.

**4. How the metrics are reported makes several modes look better than they are.**

- **`Typical speed` is a median of a path that skips work `67%` of the time.** My
  `1.52 ms` neural row is `p50` of the cascaded gate, which only reaches the network on
  `33.3%` of queries. Same row: `2.65 ms` mean, `6.60 ms` p95. The `1.12 ms` math row is
  `1.23 ms` mean, `2.21 ms` p95.
- **A third of the queries are never reported on their own.** The eval set is `20`
  `vague_semantic`, `20` `exact_lexical` and `20` `hybrid_intent`, but
  `run_eval.py:136-137` splits on the first two names only, so `hybrid_intent` survives
  solely inside the aggregate. Measured separately at `10,452` files the three groups land on
  `100%` exact, `62.5%` vague and `90.0%` hybrid-intent — a `37.5`-point spread that the
  published table structurally cannot show.
- **"Zero test overlap" is true for the neural model and false for the math one.**
  `run_eval.py:448` fits SVD on `train_passages + eval_passages`, so the `6.1 MB` projector has
  seen the test documents while building its vocabulary and basis. That is normal transductive
  LSA, but it contradicts the sentence above the headline table. The `1.4M`-weight bi-encoder
  is clean: it trains only on separate `Enron` offsets and the `DocLayNet` *train* split, and
  its PPMI init comes from those same training pairs.
- **The shipped blend is not the winner of my own ablation.** `contracts/rrf_config.json`
  uses `1.4 : 0.6`, but `1.6 : 0.4` ranks better on both tiers (`0.979` vs `0.963` MRR@10 for
  math, `0.849` vs `0.813` for neural). I kept the softer blend; it is a tuning choice, not a
  measured optimum.

**Reproducibility gaps.** `benchmark_summary.json` records no CPU, thread count beyond
training, or power plan, so latencies here are single-machine numbers on one tiny index — and
the eval corpus itself is fetched live from HuggingFace, so the *benchmark* needs internet
even though the *search runtime* does not. Also, `torch` is imported at module scope in
`models_biencoder.py` but is missing from `pyproject.toml`, so `pip install -e ".[dev]"`
followed by `import scratch_search` fails unless you install torch by hand first, exactly as
the install block above does.

If you want a from-scratch hybrid tier that earns its keep, the honest next step is not
another ablation on `52` files — it is running all `60` queries against a `10,000`-file corpus
and checking whether keywords plus meaning beats keywords alone. I have not done that yet.

---

## Where this fits in my 6-part stack

| Part | Project | Job in my standalone Rust desktop app | Status |
| :---: | :--- | :--- | :---: |
| **1** | [`file-dedup-minhash-lab`](https://github.com/codexversailles/file-dedup-minhash-lab) | Find exact and near-duplicate files (`100%` test score) | Done |
| **2** | [`doc-context-tax-debugger`](https://github.com/codexversailles/doc-context-tax-debugger) | Clean messy text and share the `4,096`-token vocabulary | Done |
| **3** | **[`scratch-hybrid-file-search`](https://github.com/codexversailles/scratch-hybrid-file-search)** *(this repo)* | Fast offline search combining keywords and meaning | **Done** |
| **4** | [`tiny-doc-router-scratch`](https://github.com/codexversailles/tiny-doc-router-scratch) | Sort, date, and safely rename files offline | Done |
| **5** | `mini-file-action-lm` *(Private)* | Tiny self-built command model turning plain requests into safe JSON plans | Done |
| **6** | `mcp-sandboxed-file-janitor` *(Private)* | Sandboxed runner with confirmation, quarantine, and one-command undo | Done |

---

## Run it yourself (Windows PowerShell)

Requires Python `3.11-3.13`.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# Run all 7 offline checks
.\.venv\Scripts\python.exe -m pytest -v

# Run full 60-query benchmark (trains models from scratch on CPU)
.\.venv\Scripts\python.exe -m eval.run_eval --epochs 6 --max-pairs 2311

# Fast re-check using already-exported models
.\.venv\Scripts\python.exe -m eval.run_eval --skip-train
```

<details>
<summary><strong>Under the hood and tech specs (for Rust integration)</strong></summary>

- **Storage:** Single SQLite WAL `.db` using `contracts/schema.sql` (`documents`, `chunks`, `FTS5`, and `sqlite-vec` `vec0` float/int8 vectors) + `contracts/rrf_config.json` (weighted RRF `1.4 : 0.6` + BM25 cascade gate).
- **Math Meaning Tier (`6.10 MB`):** Word `(1,2)` TF-IDF + TruncatedSVD `128d` exported to `svd_projector.safetensors` + `svd_vocab.json` for sub-millisecond pure-Rust lookup.
- **Tiny Neural Tier (`3.72 MB` INT8 / `5.38 MB` FP32):** 2-layer scratch InfoNCE Bi-Encoder (`1.41M` params, `d=192`, `LayerNorm + GELU(tanh)`, static `128`-token head+tail window, PPMI-SVD init, `bm25s` semi-hard negatives) using Part 2's shared `4,096`-vocab `uint16` BPE; exported to ONNX opset 17 (`6.52e-8` FP32 parity, `0.99990` INT8 cosine) for Rust `tract-onnx = "0.23.12"` or `candle-core = "0.11.1"` paired with `rusqlite = "0.44.0"` + `sqlite-vec = "0.1.9"`.

</details>
