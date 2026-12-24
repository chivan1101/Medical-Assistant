# Medical Assistant

A local medical assistant: BioMistral-7B answers from an indexed corpus of product
leaflets via LlamaIndex. Nothing is sent off the machine.

**Model:** [`BioMistral/BioMistral-7B`](https://huggingface.co/BioMistral/BioMistral-7B) —
Mistral-7B-Instruct further pre-trained on PubMed Central, **Apache 2.0**, public, no
gating. Served from a Q4_K_M GGUF via **llama.cpp**.

```
app.py (Streamlit)  ── in-process ──▶  backend.pipeline  ──▶  BioMistral-7B Q4_K_M + LlamaIndex
                                          answer, chat        over data/product
```

One process: the Streamlit app calls the pipeline directly — no separate API server.
On a low-memory host it switches to **extractive mode** (quotes the leaflet instead of
running the 7B); see below.

## Two answering modes

| Mode (sidebar)            | Grounding                                                   | What you get                               |
| ------------------------- | ----------------------------------------------------------- | ------------------------------------------ |
| **Product docs (grounded)** | **yes** — LlamaIndex retrieves from the product index (`data/index`) | answer + the passages used + `abstained` |
| **Model only**            | no                                                          | answer from weights alone                  |

Product docs mode is **conversational**: previous questions are sent as `history`, so a
follow-up like "what is the composition" keeps the product from the previous turn. Without
it, the question is retrieved literally and lands on whichever leaflet scores best —
which is how a Boska question once answered with Cefratram's text.

Every grounded answer also carries `corrections`: brand names the model drifted on and
that were restored to the spelling in the index. Asked about "Disolf" it once wrote
"Disulf" — a one-character tokeniser artefact, which for a drug name is not cosmetic.
The fix is deterministic (edit distance ≤ 1, names of five characters or more) and it
leaves genuinely different names alone: "Disulfiram" is untouched.

Every grounded answer also carries `unsupported`: sentences in the answer that the
retrieved passages do not support. The model cannot be trusted to admit "the leaflet
does not state that" — asked for Boska's mechanism of action it produced a textbook
answer, uncited — so attribution is checked after generation. The UI shows a warning and
lists those sentences.

The web UI has a **mode switch in the sidebar**, and it defaults to *Product docs
(grounded)*. If product questions are coming back wrong, check that mode first: *Model
only* answers confidently from weights and has nothing to verify against. The prompt also
prints each passage's product name above it, because with many similar leaflets a model
will otherwise mix ingredients between them.

**Low-memory hosts switch to extractive mode automatically.** BioMistral-7B Q4_K_M needs
~5 GB of RAM; free Streamlit Community Cloud instances get roughly 1–3 GB and no GPU.
When the host is too small (`ANSWER_MODE=auto`, the default), *Product docs* answers are
**quoted from the retrieved leaflet** instead of generated, with the same sources, anchors,
catalogue/availability handling and guards — and a note that the language model is not
loaded. *Model only* is hidden in that mode. Set `ANSWER_MODE=full` to force the model
(e.g. on a larger instance) or `ANSWER_MODE=extractive` to preview the cloud behaviour
locally. `./run.sh check` and `pipeline.health()` report the effective mode.

**Where the weights come from.** Nothing large is stored in the repo: on first use,
`llama-cpp-python`'s `Llama.from_pretrained` downloads the GGUF **directly from Hugging
Face** (`BioMistral/BioMistral-7B-GGUF` → `.hf/`, 4.4 GB; `bge-small-en-v1.5`, 67 MB for
embeddings), not into the git tree. The download is not the blocker on Cloud — the **~5 GB
of RAM** needed after loading is, so free Streamlit Community Cloud stays in extractive
mode. To force the model, set `ANSWER_MODE=full` (locally in `.env`, or on Cloud under
**Settings → Secrets**; `app.py` mirrors `ANSWER_MODE`, `MODEL_ID`, `MODEL_FILE`,
`HF_TOKEN`, `N_CTX`, … from `st.secrets` into the environment before the pipeline starts).
On a larger instance that works; on the free tier it gets OOM-killed.

**The app is BioMistral-only.** There is no alternate-model fallback: when the host cannot
hold BioMistral-7B, the low-memory mode quotes the leaflet instead of silently calling a
different model. For a smaller *BioMistral* quant on a bigger host, point `MODEL_FILE` at
`ggml-model-Q2_K.gguf` (2.72 GB — the smallest valid file in the official GGUF repo; the
`Q3_K_L` and `Q4_0` uploads there are zero-filled and unusable); the free Cloud tier still
cannot fit it reliably. Full-quality BioMistral runs locally on a machine with ≥8 GB RAM
(or a GPU); the deployment target for this project is Streamlit Community Cloud from GitHub,
which stays in extractive mode on the free tier.

Use *Product docs* for product questions. Build the index once:

```bash
# put product files in data/product (.md, .txt, .pdf), then:
./run.sh index
```

The raw product PDFs live in `data/product/` locally and are **gitignored** (the published
repo carries no third-party leaflets); the built `data/index/` is committed so the app and
Streamlit Cloud work without rebuilding. To rebuild, put the 68 Dexa leaflets back in
`data/product/` (public pages from dexagroup.com) and run `./run.sh index`.

**Uncovered questions fall back to general knowledge — labelled.** Greetings ("hi") get a
guidance reply without touching the index. Anything whose best similarity falls below
`RAG_MIN_SCORE` (0.55 — out-of-scope questions score ≤0.50 here, legitimate vague ones
≥0.61) is answered by BioMistral from its own weights, and the response says so:
`grounded: false`, `general_knowledge: true`, no sources, and a note that it was not found
in the indexed documents. The UI shows a distinct warning for those answers. So the
distinction is visible: a grounded answer cites passages; a general-knowledge answer has
none and is marked unverified.

**Catalogue and availability questions are answered from the index, not generated.**
"how many SKU do we have" once came back as "Eyboost has 1 SKU with one dose and
strength" — a 7B model cannot count 68 leaflets, and similarity retrieval handed it one
arbitrary leaflet. Questions about the catalogue ("how many SKU", "what products do you
have", "how many products mention diabetes") and membership ("do we have meformin",
"which product contains caffeine", "does Boska contain caffeine") are now computed
directly from the index metadata and leaflet text: it reports 68 product leaflets across
51 brands, lists the matching products, counts brands when asked, and says "I couldn't
find X" when nothing matches instead of guessing. Misspelled subjects are repaired
against the corpus vocabulary before matching ("meformin" → "metformin", shown as a
note), so a typo no longer slips through to a similarity guess. Sources are merged per
product, so two chunks of one leaflet read as one source. The model is still used for
explanatory questions; it is simply not asked to do arithmetic or look up membership.

**Combination products.** Composition bullets are parsed **per product** (`rag/composition.py`) — pooling them
attributed Boska's paracetamol and caffeine to Orixa 120, which is etoricoxib — so a
two-ingredient leaflet is handled as a combination: the prompt asks how the components
relate, and the response lists `ingredients` plus `relationship_stated` — a check of
whether any retrieved passage actually describes the interaction. For Boska the answer is
the ingredient list, with the note *"the indexed leaflet does not describe how these
ingredients relate to each other"* rather than a guessed synergy. Index a monograph that
states the relationship and the note disappears.

Mechanism questions need a source that states mechanisms — the leaflets do not. Drop a
monograph or SmPC into `data/product/` as well; it is indexed like any other file. When
the conversation's subject came from an **ingredient** ("do you have gliclazide"), a
document about that ingredient is included alongside the brand's leaflet, which is how a
grounded mechanism answer becomes possible at all.

PDFs are converted to Markdown with MarkItDown before chunking (`pypdf` is the
fallback). A scanned PDF has no text layer and yields nothing — the indexer prints a
warning naming the file rather than silently indexing an empty document.

Indexing needs only the ~67 MB GGUF embedder (`bge-small-en-v1.5`), not the 7B
generator, so it is fast and works before the big download. Chunks are 300 tokens,
top-k defaults to 3, and if retrieval finds nothing the pipeline answers from the model's
general knowledge and marks the reply as unverified.

## Making the model "know" a product: index it, don't fine-tune it

This is the important design point. Fine-tuning writes facts into weights, which is a
poor fit for product knowledge:

|                                     | RAG (Product docs) | Fine-tuning                     |
| ----------------------------------- | ----------------- | -------------------------------- |
| Add or change a product detail      | re-index, seconds | retrain, plus a GPU              |
| Answer cites its source             | yes, structurally | no                               |
| Forgets other things while learning | no                | yes — catastrophic forgetting   |
| Stops when it doesn't know          | yes, abstains     | no, it still generates           |
| Cost on this machine                | CPU, minutes      | no GPU here; a rented 24 GB card |

Fine-tuning is the right tool for *behaviour* — output format, tone, refusal style.
It is the wrong tool for *facts*, especially facts that change per product. So: product
knowledge goes in the index, not in the weights.

## Read this before you trust an answer

*Model only* has no retrieval layer, and that has a specific cost:

| Missing              | Consequence                                                |
| -------------------- | ---------------------------------------------------------- |
| corpus               | answers come from model weights, not your documents        |
| similarity threshold | **no abstention** — it always produces something    |
| verbatim extraction  | **no citations** — nothing to check a claim against |
| ambiguity gate       | no measurement of wrong-but-plausible answers              |

A 7B medical model answering from memory has a much better prior than the 0.8B it
replaces, and Apache 2.0 removes the licensing problem entirely — but neither fact makes
an answer auditable. Treat replies as drafts.

## Evaluation

`scripts/evaluate.py` writes `data/eval_results.json`; the deck reports the same numbers.

| Benchmark | Metric | Baseline | Ours |
| --- | --- | --- | --- |
| 24 held-out questions | correct product in sources (hit@1 / hit@3) | 91.7% / 95.8% | 100% / 100% |
| | clean top-3 (no wrong product) | 33.3% | 100% |
| | on-subject chunk purity | 68.1% | 100% |
| 12 guard checks | counts, availability, typo, unknown, greeting, source | — | 12/12 |
| 6 questions, BioMistral-7B | product / brand named | 33% | 83% |
| | expected fact present | 33% | 100% |
| | cites a source | 0% | 83% |

Baselines are deliberately simple: **plain top-3 embedding similarity** (no anchors, product
filter or guards) for retrieval, and **Model only** (weights alone) for generation. The
generation run also showed *why* the guards exist — model-only called Boska an oral
rehydration solution and refused the SKU question as "confidential"; RAG answered from the
Boska leaflet and counted 68 leaflets from the index. The retrieval run is fast (no 7B);
`--generation` adds the slow CPU comparison.

```bash
python scripts/evaluate.py                # retrieval + guards, seconds
python scripts/evaluate.py --generation   # adds model-only vs RAG (CPU, minutes)
```

The presentation (`slide.odp`, exported as `slide.pdf`) follows the final-project rubric:
problem and dataset, model and code, results and evaluation, what we learned, and the list
of pretrained models / open-source libraries / AI tools used.

## GPU (optional)

**Prerequisite: the NVIDIA driver must be installed and loaded.** A CUDA build of
llama.cpp needs `/dev/nvidia*` and `libcuda.so.1` from the driver; without them the
GPU sits on `nouveau` and every CUDA wheel fails with `libcudart.so.12: cannot open
shared object file`. Check with `nvidia-smi` — if it is missing, install the driver
first (Debian 13 example: add `contrib non-free non-free-firmware` to
`/etc/apt/sources.list`, `sudo apt update && sudo apt install nvidia-driver
linux-headers-$(uname -r)`, reboot).

```bash
./run.sh setup --gpu     # CUDA wheel + pip CUDA runtime libs (nvidia-cuda-runtime-cu12, nvidia-cublas-cu12)
./run.sh check           # should say "GPU offload compiled in" and show the GPU
./run.sh up
```

`setup --gpu` refuses to touch the environment when the driver is missing, and rolls
back to the CPU build if the CUDA build still cannot load. `N_GPU_LAYERS` is auto:
with a GPU-enabled build every layer is offloaded (set `0` to force CPU, or a layer
count to offload some). The UI runs `.venv/bin/streamlit` directly, so serving cannot
revert the CUDA wheel; a later plain `./run.sh setup` (or `uv sync`) restores the CPU
build.

For an RTX 4060 (8 GB, sm_89): the pinned llama-cpp-python 0.3.37 has a prebuilt
`cu124` wheel; the source fallback targets `CMAKE_CUDA_ARCHITECTURES=89`. Q4_K_M
(~4.4 GB) plus a 4k context (~0.5 GB) fits 8 GB; use `N_CTX=2048` if other
applications hold VRAM. The sidebar's **Check model** button (or
`pipeline.health()`) reports `gpu_offload_supported`, `gpu_driver_present` and
`n_gpu_layers`. On Apple Silicon, llama.cpp builds Metal
support from source; skip the CUDA step. The cached GGUF under `.hf/` is reused, so
GPU mode does not download the weights again.

## Why llama.cpp and not transformers

BioMistral-7B is ~14.5 GB in fp16. This machine has ~15 GB of RAM with roughly 8 GB free,
so transformers cannot hold it. `llama-cpp-python` runs a **~4.4 GB Q4_K_M** GGUF from
RAM via mmap, which does fit — with about 5 GB total once the 4k context cache is counted.

## Quick start

```bash
cp .env.example .env
./run.sh setup       # uv sync — builds llama-cpp-python, which takes a few minutes
./run.sh check       # model cached? enough RAM? port free?
./run.sh up          # Streamlit UI http://127.0.0.1:8501 — one process, one port
```

`run.sh` is a **local convenience launcher and is gitignored**, as are `PROJECT_PLAN.md`
and the slides (`slide.*`). On a fresh clone without `run.sh`, use the same steps directly:

```bash
uv sync                              # or: .venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py       # UI on http://127.0.0.1:8501
.venv/bin/pytest -q                  # tests
```

The **Streamlit** app is `app.py` (the root entry point a host launches); it imports
`backend/pipeline.py` directly. There is no API server and no second port — the UI is the
interface. `data/index` is committed so a fresh clone (or cloud host) has a working index;
the raw PDFs in `data/product/` are local-only/gitignored. Rebuild the index locally with
`./run.sh index` after changing `data/product`.

No login and no token: the repo is public. The first request downloads ~4.4 GB; after
that, loading is a few seconds and generation runs at a few tokens per second.

If the C++ build is slow or fails, use a prebuilt CPU wheel:

```bash
uv pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

## Data, privacy and what is not in this repo

- **Committed on purpose:** the built index (`data/index/`, 153 nodes derived from the
  public Dexa leaflets — it contains the public leaflet text, including Dexa's public
  corporate contact addresses and phone number), the code, tests and benchmarks.
- **Not committed (`.gitignore`):** the raw product PDFs (`data/product/`, 68 Dexa
  leaflets — local-only), slides (`slide.odp` / `slide.pdf`), `run.sh`,
  `PROJECT_PLAN.md`, local environment files and secrets (`.env`, `.env.*`,
  `.streamlit/secrets.toml`), keys and certificates (`*.pem`, `*.key`, `id_rsa*`,
  `.ssh/`, `.aws/`, …), credential/token JSON files, agent data, model weights
  (`.hf/`, `*.gguf`, `*.pt`, …), logs, caches, `uv.lock`, backups, the course
  assignment PDF, and submission archives (`StudentID_ProjectName.zip`, `*.zip`).
- **No patient data, no personal emails, no credentials.** The corpus is public
  product information; the only personal identifier in the repository is the author's
  GitHub handle in the repo link (the slides with the full name stay local-only).
- **If a secret ever leaks:** rotate/revoke it first, then remove it from history
  (`git filter-repo` / `git filter-branch`), force-push, and ask GitHub Support to
  purge cached views if it was a real credential.

## Deploying

The GitHub repo is [`chivan1101/Medical-Assistant`](https://github.com/chivan1101/Medical-Assistant)
(branch `main`). Deployment uses the same layout as the original skeleton:

| file | purpose |
| --- | --- |
| `app.py` | Streamlit entry point — the deploy "Main file path" |
| `requirements.txt` | cloud dependencies: pinned, with the prebuilt CPU `llama-cpp-python` wheel |
| `backend/`, `rag/`, `inference/`, `data/index/` | app code + committed product index (raw `data/product/` PDFs are local-only) |
| `README.md` | this file |

On **Streamlit Community Cloud**: choose repo `chivan1101/Medical-Assistant`, branch `main`,
main file path `app.py`, Python 3.12. No secrets are required. The free tier has roughly
690 MB–2.7 GB RAM and no GPU, so the app auto-selects **extractive mode** — catalogue,
availability and quoted-leaflet answers work; *Model only* is hidden. To run the full 7B
there, use a larger Streamlit instance and set `ANSWER_MODE=full` in app secrets; on a free
instance it would be OOM-killed. The full-quality model runs locally (≥8 GB RAM or a GPU) —
the Cloud app is the extractive leaflet-quoting mode.

`requirements.txt` is what the cloud host installs: `--extra-index-url` supplies the
prebuilt CPU wheel (`llama-cpp-python==0.3.38`) and `uv.lock` is gitignored, so the build
does not compile llama.cpp from source. Locally, `./run.sh setup` still uses uv +
`pyproject.toml`/`uv.lock` (llama-cpp-python 0.3.37, CUDA-capable). Hugging Face is only
the source of the pretrained GGUF weights, not a deployment target.

## Layout

| Path                                         | Purpose                                                |
| -------------------------------------------- | ------------------------------------------------------ |
| `inference/engine.py`                      | lazy llama.cpp load, Mistral prompt layout, generation |
| `app.py`                                   | Streamlit page + entry point; calls `backend.pipeline` |
| `backend/pipeline.py`                      | config, mode detection (full/extractive), model/index calls |
| `rag/`                                     | ingestion, retrieval, guards, composition, verification |
| `scripts/evaluate.py` + `data/eval_results.json` | retrieval / guard / generation benchmarks       |
| `slide.odp` + `slide.pdf`                  | final presentation (14 slides) — **local-only, gitignored** |
| `requirements.txt`                         | cloud dependencies (Streamlit Community Cloud)         |
| `data/index/`                              | committed built index (rebuild with `./run.sh index`)  |
| `data/product/`                            | 68 raw Dexa PDFs — **local-only, gitignored**          |
| `tests/test_engine.py`                     | prompt assembly, no model needed                       |
| `tests/test_pipeline.py`                   | shared pipeline: health, answer mapping                |
| `tests/test_ui_app.py`                     | headless Streamlit (AppTest): both modes, in-process   |
| `tests/test_rag.py`                        | RAG plumbing, anchors, catalogue/availability, guards  |
| `deploy/systemd/medical-assistant.service` | systemd unit running the Streamlit UI                  |

## Implementation notes

- **Lazy loading.** `llama_cpp` is imported inside `Generator.load()`, so the app, the
  tests and `--help` work before a 4.4 GB download. `pipeline.health()` reports
  `loaded: false`. In extractive mode the generator is never loaded at all; retrieval
  still uses the small bge-small embedder.
- **Conversation vs new subject.** A follow-up with no subject ("what is its
  composition?") continues the previous product, but a question naming a new molecule or
  product ("side effects of ceftriaxone?") starts from that subject instead — catalogue
  and availability questions always ignore the previous turn's product.
- **Chat template fallback.** Some BioMistral GGUFs ship no chat template metadata.
  `create_chat_completion` then fails, and the engine falls back to its own
  `<s>[INST] <<SYS>>…` layout — tested in isolation, because a wrong template degrades
  every answer without raising anything.
- **Greedy by default** (`TEMPERATURE=0`), with `repeat_penalty=1.15`. Greedy decoding
  is reproducible but loops on small quantised models — asked about Glice it emitted the
  same sentence until the token budget ran out. `rag/verify.collapse_repeats` is the
  backstop: duplicate sentences are dropped and an answer is capped at six sentences, so
  a loop cannot reach the answer even if the sampler's penalty is not enough.
- **`N_THREADS`** defaults to `min(16, cpu_count)`. On CPU, generation is
  memory-bandwidth bound, so more threads stop helping quickly.
