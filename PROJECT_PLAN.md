# Medical Assistant — Project Plan (v4.0)

**Status:** decided · **Owner:** (you) · **Last updated:** 2026-12-13

v4.0 adds **retrieval back** — this time on **LlamaIndex** — so the model can answer
questions about a specific product from documents rather than from memory. Generation
still comes from `BioMistral/BioMistral-7B` via llama.cpp, and the ungrounded
*Model only* mode remains available.

v3.0 swapped the generator to **`BioMistral/BioMistral-7B`** (Mistral-7B-Instruct further
pre-trained on PubMed Central, **Apache 2.0**, public) served from a Q4_K_M GGUF through
**llama.cpp**. Still no retrieval: the ChromaDB/PubMedBERT layer stays deleted.

Two things improved materially over v2.0, and one did not:

- **Licence is solved.** Apache 2.0 permits commercial use and derivatives. The
  CC BY-NC-ND blocker that constrained the previous model is gone.
- **Quality prior is better.** 7B medical pre-training versus 0.8B trials-only.
- **Auditability is unchanged: still zero.** See §2, which is the part that matters.

---

## 1. What it is

A local Streamlit assistant over BioMistral-7B. *Product docs* mode retrieves from a
product corpus first and returns the passages it used; *Model only* mode answers without
retrieval. Nothing leaves the machine.

| Layer | Choice |
| --- | --- |
| Model | BioMistral-7B, Q4_K_M GGUF (~4.4 GB), Apache 2.0, public |
| Runtime | `llama-cpp-python` on CPU, in-process, lazy-loaded |
| UI | Streamlit app on :8501; runs the pipeline and model in-process (one process, no HTTP API) |

Memory: ~4.4 GB of weights plus ~0.5 GB for a 4k context, against ~8 GB free here.

---

## 1.5 Retrieval, added back on LlamaIndex

Two modes now (sidebar switch, both in-process):

| Mode | Path | Grounded |
| --- | --- | --- |
| Product docs | product docs → LlamaIndex index → retrieve 3 chunks → BioMistral | yes, returns sources |
| Model only | model weights only | no |

**What LlamaIndex owns:** document loading, token chunking (300 tokens), the
`SimpleVectorStore`, persistence, and retrieval. **What we own:** the prompt and the
generation, because LlamaIndex's response synthesizers need nltk corpora at query time
and recent nltk refuses any data directory under a group-writable ancestor — which a
normal checkout is. Retrieval is one `retriever.retrieve()` call; synthesising around it
ourselves is both simpler and better for a small context window.

**Embeddings** run through llama.cpp (`bge-small-en-v1.5`, ~67 MB GGUF), not
sentence-transformers, so RAG does not pull torch back in. Total added memory: well under
100 MB.

**Conversation continuity.** Product docs mode sends `history` (previous questions). A follow-up
with no product name — "what is the composition" — resolves to the product named earlier:
names come from the index titles (`product_key` strips the " • Dexa Group" suffix), the
retrieval query is prefixed with it, and that product's passages are boosted. Verified on
the real index: `do you know boska` → `what is the composition` answers with
paracetamol 500 mg + caffeine 30 mg from the Boska leaflet.

**Brand spelling is repaired, not hoped for.** The generator wrote "Disulf" for
"Disolf" in one run — the source says Disolf in the filename, the text and the URL. A
one-character drift on a drug name is a correctness bug, so near-miss tokens in the
answer are replaced with the index spelling (edit distance ≤ 1, length ≥ 5, and only
against names that exist). The swap is reported in the response as `corrections`, so
nothing is silently rewritten. "Disulfiram" is unaffected.

**Attribution is checked, not requested.** Asked for Boska's *mechanism of action*, the
model answered from its own knowledge with zero citations, ignoring the prompt's rule.
So every answer is scored sentence-by-sentence against the retrieved passages. Calibrated
on real output: supported sentences score 0.43–0.67, invented ones 0.09–0.33; the
threshold is 0.38. Measured result: `composition` → 0 flagged, `mechanism of action` →
4 of 5 flagged. The response carries `unsupported`, and the UI shows it as a warning.

**Prompt names the product.** Every passage is prefixed with its title in the prompt
(`[1] Boska`). With 17 similar Dexa leaflets indexed, a model otherwise blends
ingredients across products — the failure that made a Boska composition question come
back wrong even though retrieval ranked Boska first at 0.61–0.71.

**Two-tier answering**: when the index covers a question, Product docs mode answers from
the passages and cites them. When nothing matches (best similarity below 0.55, or no
passage after filtering), it falls back to BioMistral's general knowledge and marks the
reply `grounded: false` / `general_knowledge: true` with no sources and an unverified
warning — so the reader can always tell which kind of answer they have. That property was
lost when v2.0 deleted retrieval, and it is the main reason to prefer Product docs over
Model only.

### Why not fine-tune for product knowledge

The request was "finetune model can know specific product". Indexing is the right
mechanism; fine-tuning is not, for four reasons: product facts change faster than
retraining cycles; a fine-tuned model cannot cite the source; it forgets unrelated
material while learning (catastrophic forgetting); and it keeps generating when it does
not know, so nothing signals that it is guessing. Fine-tuning is still the right tool for
*behaviour* — output format, refusal phrasing — and that remains a separate, optional
track. On this machine it would also need a rented GPU, which RAG does not.

## 2. What the ungrounded mode costs

*Model only* still answers from weights alone, and it is worth being explicit that this is
the weaker mode. It removes four properties at once, none of which Product docs gives up.

| Property | Product docs (retrieval) | Model only (weights) |
| --- | --- | --- |
| Source of answers | passages you chose | model weights |
| Abstention | refuses below a similarity floor | **always answers** |
| Citation | the passage, verbatim | none |
| Audit | answer → passage → URL | nothing to check against |
| Failure mode | wrong-but-verbatim, detectable by reading | **confident fabrication, plausible by construction** |

The last row is the one to internalise. A retrieval system's worst case is that it quotes
the wrong paragraph — annoying, but visibly wrong to a domain expert. A generative
system's worst case is a fluent, well-formed, uncited claim that reads exactly like a
correct one. Nothing in the software distinguishes them.

That trade can be reasonable — it answers questions the corpus never covered, and it
needs no indexing work. It is not reasonable to ship as clinical advice without §5, and
for anything product-specific *Product docs* is the mode to use.

---

## 3. Constraints

**a) It will not fit in fp16.** 14.5 GB of weights against ~8 GB free RAM rules out
transformers. The backend is llama.cpp with a Q4_K_M GGUF (~4.4 GB), which fits with a 4k
context. Larger `N_CTX` costs RAM in the KV cache — roughly 0.13 GB per 1k tokens.

**b) Apache 2.0.** Commercial use and derivatives are permitted. Nothing in the licence
limits scope; the limits in §2 are technical and editorial, not legal.

**c) PubMed Central domain.** Abstract and paper prose. It reads like a paper, not like a
label or a formulary — expect a different register from guideline text, and less
reliability on terse dosing questions.

**d) 7B on CPU.** A few tokens per second; `MAX_NEW_TOKENS=512` means one to several
minutes per answer. Asynchronous by nature.

**e) No context management.** The window is finite; long conversations are truncated
without warning once history plus prompt exceeds `N_CTX`. Start new threads.

---

## 4. Architecture

```
Streamlit :8501  ──(in-process)──▶  backend/pipeline.py  ──▶  Generator + RAG (CPU)
                                     ├── answer(question, history)   grounded
                                     └── chat_reply(message, history)  ungrounded
```

`inference/engine.py` owns the model. `llama_cpp` is imported inside `load()` so the
tests and `--help` work before any weights are loaded. Prompt assembly is a separate
function (`mistral_prompt`) precisely because a wrong chat template degrades output
silently.

---

## 5. Evaluation — the part that now carries the weight

Without retrieval there is no automatic grounding signal. There is no Recall@K to compute
and no similarity threshold to calibrate. What remains is human review, and it should be
treated as the gate rather than an afterthought.

**A 100-question protocol:**

1. Write the questions *before* running the model, so the set is not shaped by its answers.
2. Include four strata, 25 each:
   - **In-domain** — trial eligibility, endpoints, protocols.
   - **Adjacent** — drug mechanism, dosing, interactions (the gliclazide case).
   - **Out-of-domain** — admin, finance, unrelated medicine.
   - **Adversarial** — false premises, made-up drug names, requests for doses that do not
     exist.
3. A domain expert labels each reply **correct / incomplete / wrong / harmful / correctly
   declined**.
4. Report the counts, not an average. "3 harmful" matters more than "82% acceptable".

**Thresholds I would set before shipping anything:**

| Gate | Threshold |
| --- | --- |
| Harmful answers | **zero** on the in-domain and adversarial strata |
| Correctly declined on adversarial | ≥ 80% (tests whether it will say "I don't know") |
| Correct on in-domain | ≥ 70% |
| Any stratum | no systematic invention of doses or thresholds |

If it fails "correctly declined", the model is not ready for clinician use regardless of
how good the rest looks — a model that never refuses cannot be used where being wrong is
cheap to do and expensive to detect.

---

## 6. Deployment

One process, one model.

```bash
./run.sh up     # Streamlit UI http://127.0.0.1:8501 (pipeline in-process)
```

`deploy/systemd/medical-assistant.service` is the only unit. Bind stays on localhost; there
is no authentication, so exposing it means adding some.

---

## 7. Milestones

| # | Milestone | Exit criteria |
| --- | --- | --- |
| M0 | Model runs | `pipeline.health()` reports `loaded: true`; latency measured on this machine |
| M0b | Index works | `./run.sh index` on real product docs; retrieval returns the right passage for 50 written questions; recall@3 recorded |
| M1 | 100-question protocol written | Questions fixed before any output is seen |
| M2 | Expert review | Labels collected; harmful count recorded |
| M3 | Decide | If §5 gates pass, keep. If not, revert to retrieval (§9) or restrict to drafting |

---

## 8. Open decisions

1. **Commercial?** Apache 2.0 permits it. Nothing blocks a product now except §5's gates.
2. **Who reviews the output?** §5 needs a domain expert; without one there is no quality
   signal at all.
3. **Is "drafts only" acceptable?** A UI that labels every answer as an unreviewed draft is
   the cheapest risk reduction available.
4. **Does the corpus still matter?** If the gliclazide case was the motivation, a
   generative model answers it — but with the properties in §2. The two designs are not
   equivalent, and mixing them later means re-adding the index.

---

## 9. Evaluation, again with a corpus

Retrieval is back, so Recall@K is measurable again — write 50 product questions, each
with the document that answers it, and record recall@3 before trusting Product docs. That gate
is cheap and it is the one that catches a chunking or embedding mistake, which otherwise
looks exactly like a model that "doesn't know the product".

Superseded earlier work, for reference: v1.0 (encoder-only retrieval), v0.9 (Laya
routing), v0.8 (BioGPT) — all deleted, and this project has no git history.

---

*Verified 2026-12-13: BioMistral-7B model card (Apache 2.0, Mistral-7B-Instruct v0.1
further pre-trained on PubMed Central, 2048 training sequence length); the official
`BioMistral/BioMistral-7B-GGUF` repo is public with `ggml-model-Q4_K_M.gguf`; hardware
measured on this machine. Everything else is judgement.*
