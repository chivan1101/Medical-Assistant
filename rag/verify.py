"""Flag sentences that the retrieved passages do not support.

The model cannot be relied on to say "the leaflet does not state that": asked for
Boska's mechanism of action, it produced a textbook answer with no citation. So
attribution is checked after generation rather than requested in the prompt.

This is a lexical heuristic, deliberately. It catches invented content that shares
no vocabulary with the source — the mechanism-of-action case — and lets paraphrase
through. It is a warning, never a block.
"""

from __future__ import annotations

import re

WORD = re.compile(r"[a-z0-9]+")
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")

STOP = frozenset(
    "the a an and or of to in on for with is are was were be been this that these those "
    "it its as at by from not no than then there their which who whom what when where "
    "should would could can may might must shall will also very more most such "
    # second-person and query framing: rare in leaflet prose, and useless as anchors
    "you your yours we our us i me my have has had do does did being if but so them they "
    "he she his her him about above after again against all am any because before below "
    "between both during each few further here how into just myself now once only other "
    "out over own same still through too under until up while why tell know need want "
    "please contain contains containing product products".split()
)


def content_words(text: str) -> set[str]:
    """Lower-cased words >2 chars, stop words removed. Numbers are kept."""
    return {w for w in WORD.findall(text.lower()) if len(w) > 2 and w not in STOP}


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_BREAK.split(text) if s.strip()]


# Calibrated against real answers over the Dexa leaflets: sentences the leaflet
# supports score 0.43-0.67, invented mechanism prose scores 0.09-0.33. 0.38 sits
# in the gap.
DEFAULT_MIN_OVERLAP = 0.38


def unsupported_claims(
    answer: str, passages: list[dict], min_overlap: float = DEFAULT_MIN_OVERLAP
) -> list[dict]:
    """Sentences whose vocabulary barely appears in the passages."""
    vocabulary: set[str] = set()
    for passage in passages:
        vocabulary |= content_words(str(passage.get("text", "")))

    flagged: list[dict] = []
    for sentence in sentences(answer):
        if sentence.strip().endswith(("?", ":")):
            continue
        words = content_words(sentence)
        if len(words) < 4:  # "In summary." or a bare heading
            continue
        overlap = len(words & vocabulary) / len(words)
        if overlap < min_overlap:
            flagged.append({"claim": sentence, "support": round(overlap, 2)})
    return flagged


# -- product-name integrity -------------------------------------------------

# A 7B model asked about "Disolf" wrote "Disulf": a one-character drift on a
# tokenised brand name. For a drug name that is not cosmetic, and the prompt
# cannot be trusted to prevent it. Near-misses are corrected after generation.
MIN_NAME_LENGTH = 5
MAX_EDIT_DISTANCE = 1


def edit_distance(a: str, b: str) -> int:
    """Levenshtein, bounded use only: brand names are short."""
    if a == b:
        return 0
    if abs(len(a) - len(b)) > MAX_EDIT_DISTANCE:
        return MAX_EDIT_DISTANCE + 1
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (char_a != char_b),
                )
            )
        previous = current
    return previous[-1]


def correct_product_names(
    answer: str, names: list[str]
) -> tuple[str, list[dict]]:
    """Replace near-miss spellings of index product names with the real ones."""
    canonical = [n for n in names if len(n) >= MIN_NAME_LENGTH]
    if not canonical:
        return answer, []

    lowered = {name.lower(): name for name in canonical}
    corrections: list[dict] = []

    def _replace(match: re.Match[str]) -> str:
        word = match.group(0)
        if word.lower() in lowered:  # already correct
            return word
        best: str | None = None
        best_distance = MAX_EDIT_DISTANCE + 1
        for name in canonical:
            distance = edit_distance(word.lower(), name.lower())
            if distance < best_distance:
                best, best_distance = name, distance
        if best is not None and best_distance <= MAX_EDIT_DISTANCE:
            corrections.append({"from": word, "to": best})
            return best
        return word

    fixed = re.sub(r"[A-Za-z][A-Za-z0-9'-]{4,}", _replace, answer)
    return fixed, corrections


# -- repetition collapse ----------------------------------------------------

MAX_ANSWER_SENTENCES = 6


def collapse_repeats(text: str, max_sentences: int = MAX_ANSWER_SENTENCES) -> str:
    """Drop repeated sentences and cap the length.

    A loop is a decoding failure, not content: the model emitted the same line
    twenty times. The sampler penalty is the real fix; this is the backstop that
    keeps a loop out of the API response even when the penalty is not enough.
    """
    kept: list[str] = []
    seen: set[str] = set()
    for sentence in sentences(text):
        key = " ".join(WORD.findall(sentence.lower()))
        if key in seen:
            continue
        seen.add(key)
        kept.append(sentence)
        if len(kept) >= max_sentences:
            break
    return " ".join(kept).strip()
