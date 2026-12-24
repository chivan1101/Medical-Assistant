"""Product-corpus RAG on LlamaIndex: index, persist, retrieve, then answer.

LlamaIndex owns the parts it is good at — document loading, sentence-aware
chunking, the vector store and persistence. Answer synthesis is ours, for two
reasons:

  * LlamaIndex's response synthesizers pull in nltk corpora at query time, and
    recent nltk refuses any data directory under a group-writable path (which a
    normal project checkout is). The sentence splitter has the same problem, so
    chunking is token-based (see build_index).
  * The generator's usable context is small, so the prompt layout is worth
    controlling directly rather than delegating.
"""

from __future__ import annotations

import re
from pathlib import Path

from llama_index.core import (
    Document,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.node_parser import TokenTextSplitter
from llama_index.core.vector_stores import SimpleVectorStore

from inference.engine import GenerationConfig

from .composition import extract_ingredients, is_combination, states_relationship
from .textfix import repair_ligatures
from .verify import collapse_repeats, correct_product_names, unsupported_claims

DEFAULT_INDEX_DIR = "./data/index"
DEFAULT_TOP_K = 3
DEFAULT_MAX_TOKENS = 256
CHUNK_TOKENS = 300
CHUNK_OVERLAP = 40
TEXT_SUFFIXES = {".md", ".txt"}
PDF_SUFFIXES = {".pdf"}

GUIDANCE = (
    "Ask me about one of the products in the catalogue — for example "
    "\"what is Boska used for?\" or \"which product contains paracetamol?\""
)

# Retrieval similarity separates out-of-scope questions (<=0.50 on this corpus)
# from legitimate ones (>=0.61), so a floor at 0.55 rejects the former without
# refusing vague-but-real questions like "antibiotic".
DEFAULT_MIN_SCORE = 0.55

GENERAL_SYSTEM = (
    "You are a medical reference for qualified clinicians. The indexed product "
    "documents do not cover this question, so answer from your general knowledge. "
    "Be concise, state your uncertainty, and do not invent product names, doses or "
    "citations. This answer is not verified against any document."
)
GENERAL_NOTE = (
    "Not covered by the indexed product documents \u2014 answered from the model's "
    "general knowledge. Verify before use."
)

GREETINGS = frozenset(
    {
        "hi", "hello", "hey", "thanks", "thank you", "good morning", "good afternoon",
        "good evening", "ok", "okay", "bye", "goodbye", "test", "testing", "yo",
    }
)

RAG_SYSTEM = (
    "You answer only from the numbered passages supplied. Cite every claim with "
    "its passage number, like [1]. "
    "Do not use outside knowledge. If the passages do not state something, reply "
    "exactly 'The indexed leaflet does not state that.' and nothing else. "
    "Answer only about the product named in the question; never borrow "
    "ingredients, doses, indications or mechanisms from another product. "
    "Give ingredient names and strengths exactly as they appear. "
    "If the question asks whether a product with a given ingredient exists, name "
    "the product explicitly and state that ingredient's strength, e.g. 'Boska "
    "contains paracetamol 500 mg.' "
    "If the passages do not state something, answer 'The indexed leaflet does not "
    "state that.' rather than using your own knowledge."
)


def _pdf_to_markdown(file: Path) -> str:
    """PDF -> Markdown with MarkItDown, so headings and lists survive.

    MarkItDown keeps structure the plain pypdf text lost, and it is the
    primary converter now. Any failure falls back to pypdf rather than dropping
    the file.
    """
    try:
        from markitdown import MarkItDown

        return MarkItDown().convert(str(file)).text_content or ""
    except Exception:  # noqa: BLE001 - fall back to pypdf below
        return ""


def _pdf_text(file: Path) -> str:
    """Plain text via pypdf — the fallback and the final safety net."""
    from pypdf import PdfReader

    try:
        reader = PdfReader(str(file))
    except Exception as exc:  # noqa: BLE001 - corrupt or encrypted
        raise SystemExit(f"could not read PDF {file}: {exc}") from exc
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _read_document(file: Path) -> str:
    """Text from a .md/.txt file, or from a .pdf as Markdown.

    PDFs are converted to Markdown before chunking, then ligatures are repaired
    — repairing here means the stored text and the query vocabulary agree, the
    reason a search for "caffeine" used to return nothing.
    """
    if file.suffix.lower() in PDF_SUFFIXES:
        text = _pdf_to_markdown(file)
        if not text.strip():
            text = _pdf_text(file)
        return repair_ligatures(text)
    return repair_ligatures(file.read_text(errors="ignore"))


def documents_from_dir(path: str | Path) -> list[Document]:
    """One Document per file. Raises rather than building an empty index."""
    root = Path(path)
    files = sorted(
        p for p in root.rglob("*") if p.suffix.lower() in TEXT_SUFFIXES | PDF_SUFFIXES
    )
    if not files:
        raise SystemExit(f"no .md/.txt/.pdf files under {root}")
    documents: list[Document] = []
    empty: list[str] = []
    for file in files:
        text = _read_document(file).strip()
        if not text:
            # A scanned PDF yields no text layer; say so instead of silently
            # producing an index that cannot answer questions about that file.
            empty.append(str(file))
            continue
        documents.append(
            Document(text=text, metadata={"source": str(file), "title": file.stem})
        )
    if empty:
        print(f"warning: no extractable text in {', '.join(empty)}")
    if not documents:
        raise SystemExit(f"every file under {root} was empty or unreadable")
    return documents


def build_index(
    documents: list[Document],
    embed_model: object,
    index_dir: str | Path = DEFAULT_INDEX_DIR,
) -> VectorStoreIndex:
    storage = StorageContext.from_defaults(vector_store=SimpleVectorStore())
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage,
        embed_model=embed_model,  # type: ignore[arg-type]
        transformations=[
            # TokenTextSplitter, not SentenceSplitter: the latter needs nltk's
            # punkt/stopwords corpora at parse time, and recent nltk refuses any
            # data directory under a group-writable ancestor — which a normal
            # checkout is. A missing corpus then fails indexing, not querying.
            TokenTextSplitter(chunk_size=CHUNK_TOKENS, chunk_overlap=CHUNK_OVERLAP)
        ],
    )
    index.storage_context.persist(persist_dir=str(index_dir))
    return index


def load_index(
    index_dir: str | Path = DEFAULT_INDEX_DIR,
    embed_model: object | None = None,
) -> VectorStoreIndex:
    path = Path(index_dir)
    # `docstore.json` is written by every StorageContext layout we have seen;
    # the vector-store filename changes between LlamaIndex versions.
    if not path.is_dir() or not (path / "docstore.json").exists():
        raise FileNotFoundError(
            f"no index at {path} — run ./run.sh index (builds from data/product)"
        )
    # Let the storage context load itself. Passing a fresh `SimpleVectorStore()`
    # here registers an empty store and silently discards the persisted vectors —
    # the index then has nodes and retrieves nothing.
    storage = StorageContext.from_defaults(persist_dir=str(path))
    return load_index_from_storage(storage, embed_model=embed_model)  # type: ignore[arg-type]


# Titles are file stems, e.g. "Boska • Dexa Group" — the product name is only the
# part before the separator. Matching on the full stem is why a follow-up about
# "boska" never resolved and retrieval fell back to an unrelated leaflet.
TITLE_SEPARATORS = ("•", " - ", "_")


def product_key(title: str) -> str:
    """'Boska • Dexa Group' -> 'Boska'."""
    name = title
    for separator in TITLE_SEPARATORS:
        name = name.split(separator)[0]
    return name.strip()


def product_names(index: object) -> list[str]:
    """Distinct product names, longest first so 'Orixa 120' beats 'Orixa 90'."""
    docstore = getattr(index, "docstore", None)
    docs = getattr(docstore, "docs", {}) or {}
    names = {product_key(node.metadata.get("title") or "") for node in docs.values()}
    return sorted((n for n in names if n), key=len, reverse=True)


def _corpus_entries(index: object) -> list[tuple[str, str]]:
    docstore = getattr(index, "docstore", None)
    docs = getattr(docstore, "docs", {}) or {}
    return [
        (node.metadata.get("title") or "", node.text) for node in docs.values()
    ]


def _subject_from_history(
    history: list[str] | None, index: object
) -> tuple[list[str], set[str]]:
    """(products, identifying terms) carried from earlier turns."""
    """Which product the conversation is still about.

    A turn may introduce the product through an *ingredient* rather than a name:
    "do you have gliclazide" is answered by Fonylin MR 60 mg, but "gliclazide" is
    not a product title. Remembering only title matches dropped that subject, and
    the next question ("what is its mechanism of action") matched an unrelated
    calcium channel blocker on generic similarity.
    """
    if not history:
        return [], set()
    from .verify import content_words

    names = product_names(index)
    entries = _corpus_entries(index)
    texts = [f"{title} {text}" for title, text in entries]

    for previous in reversed(history):
        direct = _match(previous, names)
        if direct:
            return direct, set()
        inherited = _anchor_terms(previous, texts)
        if inherited:
            containing = {
                product_key(title)
                for title, text in entries
                if inherited & content_words(text)
            }
            if containing:
                # The terms travel with the subject: they are what a supporting
                # document (a mechanism monograph) shares, even when its title is
                # the ingredient rather than the brand.
                return sorted(containing), inherited
    return [], set()


def _corpus_texts(index: object) -> list[str]:
    docstore = getattr(index, "docstore", None)
    docs = getattr(docstore, "docs", {}) or {}
    return [f"{node.metadata.get('title') or ''} {node.text}" for node in docs.values()]


# Words that describe *what kind of question* it is, not *what it is about*.
# "effects" is rare enough in a small corpus to pass the rarity test, and when it
# did, "side effects of ceftriaxone" pulled in every leaflet that mentions side
# effects. Anchors must be subjects (molecules, products), not query intent.
ANCHOR_STOP = frozenset(
    "side sides effect effects cause causes caused used use using treat treats treated "
    "treatment treatments indication indications dose doses dosage dosing work works "
    "working mechanism mechanisms action actions composition compositions ingredient "
    "ingredients contain contains containing product products medicine medicines drug "
    "drugs tablet tablets capsule capsules patient patients help helps information "
    "tell about know give show explain".split()
)


def _anchor_terms(
    question: str, texts: list[str], rarity: float = 0.05, min_length: int = 5
) -> set[str]:
    """Question terms that are rare in the corpus but present in it.

    "do you have paracetamol product?" — every leaflet looks alike to an embedder,
    so Cefratam and Starcef scored 0.69/0.66 despite containing no paracetamol.
    "paracetamol" appears in exactly one document, and that rarity is the signal:
    a term this specific must be *present*, not merely nearby.
    """
    from .verify import content_words

    query = content_words(question) - ANCHOR_STOP
    if not query:
        return set()
    documents = [content_words(text) for text in texts]
    limit = max(2, int(len(documents) * rarity))
    return {
        term
        for term in query
        # Length guards against function words that happen to be rare in leaflet
        # prose ("you" appears in a handful of documents, and anchoring on it
        # matched almost everything instead of narrowing).
        if len(term) >= min_length
        and 1 <= sum(1 for words in documents if term in words) <= limit
    }


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _match(text: str, names: list[str]) -> list[str]:
    """Products a sentence refers to.

    Exact first (every word of the product name present), then by brand — the
    first word. Brand matching is what makes "brainolin" work when the index
    holds "Brainolin 12.5" and "Brainolin PS": a single product name cannot
    match, and the honest answer is the whole family.
    """
    words = _words(text)
    exact = [name for name in names if _words(name) <= words]
    if exact:
        # "what is eyboost plus?" contains both "Eyboost Plus" and its prefix
        # "Eyboost"; keep the maximal name so the answer is about one product.
        exact_words = [_words(name) for name in exact]
        return [
            name
            for name, name_words in zip(exact, exact_words)
            if not any(name_words < other for other in exact_words)
        ]
    return [name for name in names if _words(name).intersection([name.split()[0].lower()]) & words]


def resolve_products(
    question: str, history: list[str] | None, names: list[str]
) -> list[str]:
    """Every product the question — or the conversation before it — refers to."""
    direct = _match(question, names)
    if direct:
        return direct
    for previous in reversed(history or []):
        earlier = _match(previous, names)
        if earlier:
            return earlier
    return []


def resolve_product(
    question: str, history: list[str] | None, names: list[str]
) -> str | None:
    """Single-product convenience wrapper; None when nothing resolves."""
    matched = resolve_products(question, history, names)
    return matched[0] if matched else None


# -- catalogue and availability questions -----------------------------------
# "how many SKU do we have" and "do we have metformin" are not similarity
# questions: the first is a fact about the catalogue, the second a membership
# check. Left to generation, the first invented "Eyboost has 1 SKU"; the second
# answered with a dosing regimen. Both are deterministic here, from the index.

AVAILABILITY_PATTERNS = (
    re.compile(r"\bdo (we|you) (have|carry|stock|sell)\b"),
    re.compile(r"\bhave (we|you) got\b"),
    re.compile(r"\bavailable\b"),
    re.compile(
        r"\b(which|what) (product|products|sku|skus|brand|brands|item|items|medicine|medicines)\b"
        r".*\b(contain|contains|has|have|with|include|includes)\b"
    ),
    re.compile(r"\b(contains?|containing)\b"),
    re.compile(r"\b(products?|skus?|brands?|items?)\s+(with|containing)\b"),
)
CATALOG_WORDS = frozenset(
    "sku skus product products brand brands item items medicine medicines drug drugs "
    "leaflet leaflets pdf pdfs file files catalogue catalog".split()
)
COUNT_PATTERN = re.compile(r"\b(how many|how much|number of|count|total)\b")
CATALOG_LIST_PATTERN = re.compile(
    r"\b(list|show|all|every|what|which)\b.*"
    r"\b(products?|brands?|skus?|items?|medicines?|drugs?|catalogue|catalog)\b"
)
AVAIL_STOP = ANCHOR_STOP | frozenset(
    "available availability stock carry sell got any some there".split()
)
# Filler words a user adds around a request; they are not subjects and must not
# be "corrected" into something that appears in a leaflet.
FILLER = frozenset(
    "something anything everything nothing someone anyone everyone somebody anybody "
    "everybody please".split()
)


def _is_availability_question(question: str) -> bool:
    q = question.lower()
    return any(pattern.search(q) for pattern in AVAILABILITY_PATTERNS)


def _catalog_intent(question: str) -> str | None:
    """'count' / 'list' when the question is about the catalogue as a whole."""
    q = question.lower()
    if not (_words(question) & CATALOG_WORDS):
        return None
    if COUNT_PATTERN.search(q):
        return "count"
    if CATALOG_LIST_PATTERN.search(q) or re.search(
        r"\b(do (we|you) have|is there|are there)\b.*\b(products?|brands?|skus?|items?|catalogue|catalog)\b",
        q,
    ):
        return "list"
    return None


def _edit_distance(a: str, b: str, max_distance: int = 2) -> int:
    """Full Damerau-Levenshtein, capped: a transposition counts as one typo.

    (verify.edit_distance is bounded to 1 for brand names; a query typo can be
    longer, and "something" -> "ventricular" would sneak through a capped length
    check.)
    """
    if a == b:
        return 0
    if abs(len(a) - len(b)) > max_distance:
        return max_distance + 1
    rows = len(a) + 1
    cols = len(b) + 1
    grid = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        grid[i][0] = i
    for j in range(cols):
        grid[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            grid[i][j] = min(
                grid[i - 1][j] + 1,
                grid[i][j - 1] + 1,
                grid[i - 1][j - 1] + cost,
            )
            if (
                i > 1
                and j > 1
                and a[i - 1] == b[j - 2]
                and a[i - 2] == b[j - 1]
            ):
                grid[i][j] = min(grid[i][j], grid[i - 2][j - 2] + 1)
    return grid[-1][-1]


def _catalog_subjects(question: str) -> set[str]:
    """What a catalogue question counts/lists, e.g. 'diabetes' or 'metformin'."""
    from .verify import content_words

    return (
        content_words(question)
        - CATALOG_WORDS
        - AVAIL_STOP
        - FILLER
        - {"many", "much", "total", "count", "number"}
    )


def _fuzzy_query_corrections(question: str, texts: list[str]) -> dict[str, str]:
    """Map a misspelled question term to the corpus term it almost certainly is.

    "do we have meformin" — the token is absent from every leaflet, while
    "metformin" is one edit away. Without this, the typo dropped the anchor and
    the embedder's nearest neighbours decided the answer.
    """
    from .verify import content_words

    words = content_words(question) - ANCHOR_STOP - CATALOG_WORDS - FILLER
    vocabulary: set[str] = set()
    for text in texts:
        vocabulary |= content_words(text)
    candidates = sorted(vocabulary)
    corrections: dict[str, str] = {}
    for word in sorted(words):
        if word in vocabulary or len(word) < 6 or word.isdigit():
            continue
        limit = 1 if len(word) <= 8 else 2
        best: str | None = None
        best_distance = limit + 1
        for candidate in candidates:
            if len(candidate) < 5 or abs(len(candidate) - len(word)) > 2:
                continue
            distance = _edit_distance(word, candidate, max_distance=limit)
            if distance > limit:
                continue
            # Two edits is only plausible when the word shape is preserved.
            if distance == 2 and (word[0] != candidate[0] or word[-1] != candidate[-1]):
                continue
            if distance < best_distance or (
                distance == best_distance
                and best is not None
                and (len(candidate), candidate) > (len(best), best)
            ):
                best, best_distance = candidate, distance
        if best is not None and best_distance <= limit:
            corrections[word] = best
    return corrections


def _apply_corrections(question: str, corrections: dict[str, str]) -> str:
    if not corrections:
        return question

    def replace(match: re.Match[str]) -> str:
        word = match.group(0)
        return corrections.get(word.lower(), word)

    return re.sub(r"[A-Za-z0-9]+", replace, question)


def _availability_terms(question: str, products: list[str]) -> set[str]:
    from .verify import content_words

    terms = content_words(question) - AVAIL_STOP - CATALOG_WORDS - FILLER
    for product in products:
        terms -= _words(product)
    return terms


def _availability_sources(
    index: object, names: list[str], terms: set[str], top_k: int
) -> list[dict]:
    """One passage per matching product, preferring a chunk that carries the term."""
    from .verify import content_words

    by_product: dict[str, list[tuple[str, str]]] = {}
    for title, text in _corpus_entries(index):
        by_product.setdefault(product_key(title), []).append((title, text))

    def passage(title: str, text: str) -> dict:
        return {"text": text, "title": title, "score": None, "metadata": {"title": title}}

    chosen: list[dict] = []
    seen: set[str] = set()
    for name in names:
        chunks = by_product.get(name, [])
        if not chunks:
            continue
        carrying = [c for c in chunks if not terms or terms & content_words(c[1])]
        title, text = (carrying or chunks)[0]
        chosen.append(passage(title, text))
        seen.add(title)
        if len(chosen) >= top_k:
            return chosen
    for name in names:
        for title, text in by_product.get(name, []):
            if title in seen:
                continue
            chosen.append(passage(title, text))
            seen.add(title)
            if len(chosen) >= top_k:
                return chosen
    return chosen


def _availability_answer(
    index: object,
    question: str,
    products: list[str],
    top_k: int,
    query_corrections: dict[str, str],
) -> dict | None:
    """Deterministic membership answer; None when the question has no subject."""
    from .verify import content_words

    terms = _availability_terms(question, products)
    if not terms and not products:
        return None
    notes = [
        f'Read "{typo}" as "{fixed}".'
        for typo, fixed in sorted(query_corrections.items())
    ]
    anchors: set[str] = set()

    if products:
        chunks_by_product: dict[str, list[str]] = {}
        for title, text in _corpus_entries(index):
            chunks_by_product.setdefault(product_key(title), []).append(text)
        matched = [
            name
            for name in products
            if not terms
            or any(terms & content_words(text) for text in chunks_by_product.get(name, []))
        ]
        if terms:
            anchors = terms if matched else set()
        if matched:
            verb = "contains" if len(matched) == 1 else "contain"
            if terms:
                answer = f"Yes — {', '.join(matched)} {verb} {', '.join(sorted(terms))}."
            else:
                verb2 = "is" if len(matched) == 1 else "are"
                answer = f"Yes — {', '.join(matched)} {verb2} in the catalogue."
        else:
            verb = "does not mention" if len(products) == 1 else "do not mention"
            answer = (
                f"No — {', '.join(products)} {verb} {', '.join(sorted(terms))} "
                "in its indexed leaflet."
            )
        sources = _availability_sources(index, matched or products, terms, top_k)
    else:
        by_product: dict[str, list[str]] = {}
        for title, text in _corpus_entries(index):
            by_product.setdefault(product_key(title), []).append(text)
        found: dict[str, list[str]] = {}
        for term in sorted(terms):
            hits = sorted(
                name
                for name, chunks in by_product.items()
                if any(term in content_words(text) for text in chunks)
            )
            if hits:
                found[term] = hits
                anchors.add(term)
        if not found:
            return {
                "answer": (
                    f'I couldn\'t find "{", ".join(sorted(terms))}" in the indexed '
                    "product leaflets."
                ),
                "sources": [],
                "abstained": True,
                "grounded": False,
                "general_knowledge": False,
                "reason": "not in the corpus",
                "anchors": [],
                "subject_terms": sorted(terms),
                "ingredients": [],
                "relationship_stated": False,
                "corrections": [],
                "unsupported": [],
                "notes": notes,
            }
        parts = [f"{term} is in: {', '.join(found[term])}" for term in sorted(found)]
        answer = "Yes — " + "; ".join(parts) + "."
        missing = sorted(terms - set(found))
        if missing:
            answer += f' I couldn\'t find "{", ".join(missing)}" in the indexed product leaflets.'
        matched_names = sorted({name for hits in found.values() for name in hits})
        sources = _availability_sources(index, matched_names, set(found), top_k)

    return {
        "answer": answer,
        "sources": sources,
        "abstained": False,
        "grounded": True,
        "general_knowledge": False,
        "reason": "availability",
        "anchors": sorted(anchors),
        "subject_terms": sorted(terms),
        "ingredients": [],
        "relationship_stated": False,
        "corrections": [],
        "unsupported": [],
        "notes": notes,
    }


def _catalog_answer(
    index: object,
    question: str,
    kind: str,
    subjects: set[str],
    top_k: int,
    query_corrections: dict[str, str],
) -> dict:
    """Counts / lists straight from the index metadata — the model cannot count.

    Covers both the totals ("how many SKU do we have") and a filtered count
    ("how many products mention diabetes"), which is a lexical count over the
    leaflets, not a guess.
    """
    from .verify import content_words

    names = sorted(product_names(index))
    brands = sorted({name.split()[0] for name in names if name.split()})
    notes = [
        f'Read "{typo}" as "{fixed}".'
        for typo, fixed in sorted(query_corrections.items())
    ]

    def result(answer: str, *, sources=None, abstained=False, grounded=True, anchors=None) -> dict:
        return {
            "answer": answer,
            "sources": sources or [],
            "abstained": abstained,
            "grounded": grounded,
            "general_knowledge": False,
            "reason": "catalogue" if grounded else "not in the corpus",
            "anchors": sorted(anchors or set()),
            "subject_terms": sorted(subjects),
            "ingredients": [],
            "relationship_stated": False,
            "corrections": [],
            "unsupported": [],
            "notes": notes,
        }

    if not subjects:
        counts = f"{len(names)} product leaflets (SKUs) across {len(brands)} brands"
        if kind == "list":
            return result(f"There are {counts}: " + ", ".join(names) + ".")
        return result(f"The index holds {counts}.")

    entries = _corpus_entries(index)
    by_product: dict[str, list[str]] = {}
    for title, text in entries:
        by_product.setdefault(product_key(title), []).append(text)

    found: set[str] = set()
    matched: list[str] = []
    for name in sorted(by_product):
        words: set[str] = set()
        for text in by_product[name]:
            words |= content_words(text)
        hits = subjects & words
        if hits:
            matched.append(name)
            found |= hits

    if not matched:
        return result(
            f'I couldn\'t find "{", ".join(sorted(subjects))}" in the indexed product leaflets.',
            abstained=True,
            grounded=False,
        )

    term_text = ", ".join(sorted(found))
    if _words(question) & {"brand", "brands"}:
        groups: dict[str, list[str]] = {}
        for name in matched:
            groups.setdefault(name.split()[0], []).append(name)
        listing = "; ".join(
            f"{brand} ({', '.join(products)})" for brand, products in sorted(groups.items())
        )
        count = len(groups)
        verb = "mentions" if count == 1 else "mention"
        answer = f"{count} {_plural(count, 'brand')} {verb} {term_text}: {listing}."
    else:
        count = len(matched)
        verb = "mentions" if count == 1 else "mention"
        answer = (
            f"{count} {_plural(count, 'product leaflet')} "
            f"{verb} {term_text}: {', '.join(matched)}."
        )
    sources = _availability_sources(index, matched, found, top_k)
    return result(answer, sources=sources, anchors=found)


def _plural(count: int, singular: str) -> str:
    return singular if count == 1 else singular + "s"


def _dedupe_sources(passages: list[dict]) -> list[dict]:
    """One source entry per product; chunks of the same leaflet are merged.

    Three passages can be two chunks of one product plus one of another; showing
    "Glumin XR 1000" twice reads like two sources.
    """
    merged: dict[str, dict] = {}
    order: list[str] = []
    for passage in passages:
        title = passage.get("title") or ""
        if title not in merged:
            merged[title] = dict(passage)
            order.append(title)
            continue
        current = merged[title]
        if passage.get("score") is not None and (
            current.get("score") is None or passage["score"] > current["score"]
        ):
            current["score"] = passage["score"]
        if passage["text"].strip() not in current["text"]:
            current["text"] = current["text"].rstrip() + "\n\n" + passage["text"].strip()
    return [merged[title] for title in order]


def _extractive_answer(
    question: str,
    passages: list[dict],
    products: list[str],
    combinations: list[str] | None = None,
) -> str:
    """Quote the leaflet instead of generating — used on low-memory hosts.

    Picks the sentences that overlap the question most, from the best-ranked
    passage first, so the answer is verbatim and carries the same sources.
    URLs, bare headings and short labels are not sentences and are skipped.
    """
    from .verify import content_words, sentences

    query = content_words(question)
    scored: list[tuple[float, int, str]] = []
    for rank, passage in enumerate(passages):
        raw = re.sub(r"https?://\S+", " ", passage.get("text", ""))
        units: list[str] = []
        for line in raw.splitlines():
            line = " ".join(line.split())
            if line:
                units.extend(sentences(line))
        for position, sentence in enumerate(units):
            sentence = " ".join(sentence.split())
            if len(sentence) < 30 or sentence.isupper():
                continue
            words = content_words(sentence)
            if not words:
                continue
            matched = len(words & query)
            overlap = matched / len(query) if query else 0.0
            scored.append(
                (overlap + 0.05 * min(matched, 6) - 0.03 * rank, -position, sentence)
            )
    chosen: list[str] = []
    seen: set[str] = set()
    for _score, _pos, sentence in sorted(scored, key=lambda item: item[0], reverse=True):
        if sentence in seen:
            continue
        seen.add(sentence)
        chosen.append(sentence)
        if len(chosen) >= 2:
            break
    if not chosen and scored:
        # Nothing matched the question terms: quote one real sentence.
        chosen.append(sorted(scored, key=lambda item: item[0], reverse=True)[0][2])

    parts: list[str] = []
    if combinations:
        cleaned = []
        for combo in combinations:
            name, sep, rest = combo.partition(" = ")
            cleaned.append(f"{product_key(name)}{sep}{rest}" if sep else combo)
        parts.append("Active ingredients — " + "; ".join(cleaned) + ".")
    parts.extend(chosen)
    title = (passages[0].get("title") or "the leaflet") if passages else "the leaflet"
    label = product_key(title) if " • " in title else title
    return f"{label}: " + " ".join(parts)


def _general_answer(generator: object, question: str, max_tokens: int, reason: str) -> dict:
    """Answer from the model's own knowledge, clearly marked as ungrounded."""
    answer = str(
        generator.generate(
            [
                {"role": "system", "content": GENERAL_SYSTEM},
                {"role": "user", "content": question},
            ],
            GenerationConfig(max_new_tokens=max_tokens),
        )
    ).strip()
    return {
        "answer": collapse_repeats(answer),
        "sources": [],
        "abstained": False,
        "grounded": False,
        "general_knowledge": True,
        "reason": reason,
        "ingredients": [],
        "notes": [GENERAL_NOTE],
    }


def build_messages(question: str, passages: list[dict]) -> list[dict]:
    """Numbered passages plus the question. Citations are structural: we know
    exactly which passages were sent, so the numbers are not the model's to invent."""
    # Name the product above each passage. The corpus holds many similar
    # leaflets, and without the name a model happily mixes ingredients between
    # them.
    context = "\n\n".join(
        f"[{index}] {passage.get('title') or 'untitled'}\n{passage['text'].strip()}"
        for index, passage in enumerate(passages, start=1)
    )
    return [
        {"role": "system", "content": RAG_SYSTEM},
        {
            "role": "user",
            "content": (
                f"Passages:\n\n{context}\n\nQuestion: {question}\n"
                "Answer in one or two sentences, naming the product and any dose or "
                "strength exactly as written.\nAnswer:"
            ),
        },
    ]


def ask(
    index: VectorStoreIndex,
    question: str,
    generator: object,
    top_k: int = DEFAULT_TOP_K,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    history: list[str] | None = None,
    min_score: float = DEFAULT_MIN_SCORE,
    extractive: bool = False,
) -> dict:
    """Retrieve, then generate. Returns the passages used alongside the answer.

    `history` is the conversation's previous questions, used only to resolve which
    product a follow-up refers to. With `extractive=True` the answer is quoted from
    the retrieved leaflet and the generator is never called (low-memory hosts).
    """
    from .verify import content_words

    normalised = " ".join(re.findall(r"[a-z0-9 ]+", question.lower())).strip()
    catalog_kind = _catalog_intent(question)
    # "what products do you have" has no content words left after stop-word
    # removal, but it is a catalogue question, not a greeting.
    if (normalised in GREETINGS or not content_words(question)) and not catalog_kind:
        return {
            "answer": GUIDANCE,
            "sources": [],
            "abstained": True,
            "grounded": False,
            "general_knowledge": False,
            "reason": "greeting",
            "ingredients": [],
            "notes": [],
        }
    names = product_names(index)
    texts = _corpus_texts(index)
    # Fix a misspelled subject term ("meformin" -> "metformin") before matching:
    # an absent token would otherwise drop the anchor and leave it to similarity.
    query_corrections = _fuzzy_query_corrections(question, texts)
    matched_question = _apply_corrections(question, query_corrections)
    # Products named in *this* question, before the conversation subject carries
    # over: "how many SKU do we have" asked after "do we have metformin" is still
    # a question about the whole catalogue, not about Glumin.
    direct_products = resolve_products(matched_question, None, names)
    current_anchors = _anchor_terms(matched_question, texts)
    products = direct_products
    subject_terms: set[str] = set()
    if not products and not current_anchors:
        # Carry the previous turn's subject only when this question names no
        # subject of its own: after Boska, "what is its composition?" continues
        # Boska, but "side effects of ceftriaxone?" is about ceftriaxone.
        products = resolve_products(matched_question, history, names)
        if not products:
            products, subject_terms = _subject_from_history(history, index)

    # "do we have X" / "which product contains X" and "how many SKUs" are facts
    # about the index, not prompts for the generator. Answer them directly.
    if catalog_kind and not direct_products:
        return _catalog_answer(
            index,
            matched_question,
            catalog_kind,
            _catalog_subjects(matched_question),
            top_k,
            query_corrections,
        )
    if _is_availability_question(question):
        # "do we have metformin" is a catalogue-level check even when the previous
        # turn was about Boska. Only a back-reference ("does it contain...") keeps
        # the previous product as the subject.
        if direct_products:
            avail_products = direct_products
        elif re.search(r"\b(it|its|this|that|these|those)\b", question.lower()):
            # "does it contain caffeine?" after Boska: the pronoun carries the
            # previous product even though the question names a new ingredient.
            avail_products = (
                resolve_products(matched_question, history, names) or products
            )
        else:
            avail_products = []
        availability = _availability_answer(
            index, matched_question, avail_products, top_k, query_corrections
        )
        if availability is not None:
            return availability

    anchors = current_anchors if not products else set()
    brand = products[0].split()[0] if products else None
    # Prefix the retrieval query with the brand when the question names only the
    # family ("brainolin") or omits it entirely (a follow-up).
    query = (
        matched_question
        if brand and brand.lower() in matched_question.lower()
        else f"{brand}: {matched_question}" if brand else matched_question
    )

    # Retrieve a wide pool when we are about to filter anyway: the right leaflet
    # may not be in a top-10 on similarity alone.
    pool = min(len(texts), 200) if (products or anchors) else max(top_k * 3, 10)
    nodes = index.as_retriever(similarity_top_k=pool).retrieve(query)

    # Without a product or an ingredient to anchor on, similarity is all we have.
    # If even the best passage is weak, the corpus does not cover the question.
    best_score = max((n.score or 0.0 for n in nodes), default=0.0)
    if not products and not anchors and best_score < min_score:
        # Not in the documents. Fall back to the model's general knowledge, but
        # say so plainly: this answer has no source behind it.
        if extractive:
            return {
                "answer": (
                    "Not covered by the indexed product documents. This low-memory "
                    "deployment has no language model, so it cannot answer from "
                    "general knowledge."
                ),
                "sources": [],
                "abstained": True,
                "grounded": False,
                "general_knowledge": False,
                "reason": (
                    f"not in the index (best similarity {best_score:.2f} < "
                    f"{min_score:.2f}); extractive mode has no model"
                ),
                "best_score": round(best_score, 3),
                "ingredients": [],
                "notes": [],
            }
        result = _general_answer(
            generator,
            question,
            max_tokens,
            f"not in the index (best similarity {best_score:.2f} < {min_score:.2f}); "
            "answered from general knowledge",
        )
        result["best_score"] = round(best_score, 3)
        return result

    if anchors:
        from .verify import content_words

        present = [n for n in nodes if anchors & content_words(n.node.text)]
        if present:  # else fall back rather than answer with nothing
            nodes = present
    if products:
        wanted = {product_key(name).lower() for name in products}

        def _title(node: object) -> str:
            return product_key(node.node.metadata.get("title") or "").lower()  # type: ignore[attr-defined]

        # Filter, do not merely boost. A named product with only two chunks in the
        # index still fills a top-3 with another product's leaflet, and the model
        # then answers about both. Boosting leaves that leak in place.
        from .verify import content_words

        matching = [
            node
            for node in nodes
            if _title(node) in wanted
            or (subject_terms and subject_terms & content_words(node.node.text))
        ]
        if matching:
            nodes = matching
        else:  # resolved from history but the index holds nothing for it
            for node in nodes:
                if any(word in _title(node) for word in wanted):
                    node.score = (node.score or 0.0) + 1.0
            nodes.sort(key=lambda n: n.score or 0.0, reverse=True)
    nodes = nodes[:top_k]
    passages = [
        {
            "text": node.node.text,
            "title": node.node.metadata.get("title", ""),
            "score": None if node.score is None else round(float(node.score), 4),
            "metadata": node.node.metadata,
        }
        for node in nodes
    ]
    if not passages:
        if extractive:
            return {
                "answer": (
                    "No indexed passage matched. This low-memory deployment has no "
                    "language model, so it cannot answer from general knowledge."
                ),
                "sources": [],
                "abstained": True,
                "grounded": False,
                "general_knowledge": False,
                "reason": "no indexed passage matched; extractive mode has no model",
                "ingredients": [],
                "notes": [],
            }
        return _general_answer(
            generator, question, max_tokens,
            "no indexed passage matched; answered from general knowledge",
        )

    # Group by product. Pooling ingredients across passages attributed Boska's
    # paracetamol+caffeine to Orixa 120, because the model saw one flat list.
    grouped: dict[str, list[str]] = {}
    for passage in passages:
        grouped.setdefault(passage.get("title") or "untitled", []).append(passage["text"])

    ingredients: list[dict] = []
    combinations: list[str] = []
    for title, texts in grouped.items():
        found = extract_ingredients(texts)
        ingredients.extend({"product": title, **item} for item in found)
        if is_combination(found):
            listed = ", ".join(f"{i['name']} {i['strength']}" for i in found)
            combinations.append(f"{title} = {listed}")

    if extractive:
        answer = _extractive_answer(question, passages, products, combinations)
        corrections: list[dict] = []
    else:
        messages = build_messages(question, passages)
        if combinations:
            messages[1]["content"] = (
                "Active ingredients per product, from its own leaflet: "
                + "; ".join(combinations)
                + ".\nIf the question is about how it works, explain how the ingredients "
                "of that product relate to each other (complementary, additive or "
                "synergistic effect) using only that product's passages. Never attribute "
                "one product's ingredients to another. If no passage describes the "
                "relationship, reply that the leaflet does not describe how the ingredients "
                "relate — do not supply one from your own knowledge.\n\n"
                + messages[1]["content"]
            )
        if products:
            label = ", ".join(products)
            messages[1]["content"] = (
                f"Product under discussion: {label}\n\n" + messages[1]["content"]
            )
        answer = collapse_repeats(
            str(generator.generate(messages, GenerationConfig(max_new_tokens=max_tokens)))
        )
        # Fix near-miss brand spellings before the answer leaves the building.
        answer, corrections = correct_product_names(answer, names)

    # Whether the corpus actually describes how the components relate. This is a
    # fact about the documents, so the system can state it without guessing —
    # unlike the model, which tends to invent a synergy or dodge the question.
    relationship_stated = states_relationship([p["text"] for p in passages])
    notes: list[str] = [
        f'Read "{typo}" as "{fixed}".'
        for typo, fixed in sorted(query_corrections.items())
    ]
    if combinations and not relationship_stated:
        notes.append(
            "The indexed leaflet does not describe how these ingredients relate to "
            "each other."
        )
    if extractive:
        notes.append(
            "Extractive mode: answers quote the indexed leaflet — the language "
            "model is not loaded on this low-memory deployment."
        )
        # Say when the question asked for a topic the retrieved leaflet never
        # covers (side effects, price, ...): a quote cannot answer that, and the
        # absence is a fact about the document.
        topic_words = {
            "side", "sides", "effect", "effects", "adverse", "reaction",
            "reactions", "contraindication", "contraindications", "interaction",
            "interactions", "warning", "warnings", "pregnancy", "lactation",
            "alcohol", "overdose", "storage", "price", "cost",
        }
        passage_words: set[str] = set()
        for passage in passages:
            passage_words |= content_words(passage["text"])
        missing = (topic_words & content_words(question)) - passage_words
        if missing:
            side_effect_words = {"side", "sides", "effect", "effects"}
            labels: list[str] = []
            if missing & side_effect_words:
                labels.append("side effects")
                missing -= side_effect_words
            labels.extend(sorted(missing))
            notes.append(
                "Not mentioned in the retrieved leaflet: " + ", ".join(labels) + "."
            )
    return {
        "answer": answer,
        "corrections": corrections,
        "sources": _dedupe_sources(passages),
        "abstained": False,
        "grounded": True,
        "general_knowledge": False,
        "unsupported": [] if extractive else unsupported_claims(answer, passages),
        "anchors": sorted(anchors),
        "best_score": round(best_score, 3),
        "ingredients": ingredients,
        "relationship_stated": relationship_stated,
        "notes": notes,
        "subject_terms": sorted(subject_terms),
        "reason": "extractive" if extractive else "",
    }
