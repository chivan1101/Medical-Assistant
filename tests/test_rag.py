"""RAG plumbing: chunking, persistence, retrieval, prompt shape, abstention.

Uses mock embeddings and a fake generator — no model downloads, no network.
"""

import pytest
from llama_index.core import Document
from llama_index.core.embeddings.mock_embed_model import MockEmbedding

from rag.composition import extract_ingredients, is_combination
from rag.textfix import repair_ligatures
from rag.index import (
    ask,
    build_index,
    build_messages,
    collapse_repeats,
    correct_product_names,
    documents_from_dir,
    load_index,
    product_key,
    product_names,
    resolve_product,
    resolve_products,
    unsupported_claims,
)

# ~13 tokens per repetition, so 40 puts it well past the 300-token chunk size.
LONG = "Metformin is taken with food to reduce gastrointestinal upset. " * 40


class _FakeGenerator:
    def __init__(self, reply: str = "Take it with food [1].") -> None:
        self.reply = reply
        self.calls: list[list[dict]] = []

    def generate(self, messages, config) -> str:
        self.calls.append(messages)
        return self.reply


def _embed() -> MockEmbedding:
    return MockEmbedding(embed_dim=8)


def test_documents_from_dir_reads_files(tmp_path) -> None:
    (tmp_path / "product-a.md").write_text("# A\nDose is 500 mg.")
    documents = documents_from_dir(tmp_path)
    assert len(documents) == 1
    assert documents[0].metadata["title"] == "product-a"


def test_documents_from_dir_refuses_empty_corpus(tmp_path) -> None:
    with pytest.raises(SystemExit):
        documents_from_dir(tmp_path)


def test_documents_from_dir_skips_blank_files(tmp_path) -> None:
    (tmp_path / "blank.md").write_text("   \n")
    (tmp_path / "ok.md").write_text("content")
    assert len(documents_from_dir(tmp_path)) == 1


def test_build_persist_load_ask(tmp_path) -> None:
    documents = [Document(text=LONG, metadata={"source": "leaflet.pdf", "title": "leaflet"})]
    index = build_index(documents, _embed(), tmp_path / "idx")
    assert (tmp_path / "idx" / "docstore.json").exists()

    loaded = load_index(tmp_path / "idx", _embed())
    result = ask(loaded, "how is it taken?", _FakeGenerator(), top_k=1)

    assert result["abstained"] is False
    assert result["answer"] == "Take it with food [1]."
    assert len(result["sources"]) == 1
    assert result["sources"][0]["metadata"]["source"] == "leaflet.pdf"
    assert result["sources"][0]["score"] is not None


def test_prompt_numbers_passages_and_keeps_question(tmp_path) -> None:
    documents = [Document(text=LONG, metadata={"source": "x"})]
    index = build_index(documents, _embed(), tmp_path / "idx")
    generator = _FakeGenerator()
    ask(index, "how is it taken?", generator, top_k=2)

    messages = generator.calls[0]
    assert messages[0]["role"] == "system"
    assert "[1]" in messages[1]["content"]
    assert "how is it taken?" in messages[1]["content"]
    assert messages[1]["content"].rstrip().endswith("Answer:")


def test_empty_corpus_falls_back_to_general_knowledge() -> None:
    class _Retriever:
        def retrieve(self, _question):
            return []

    class _Index:
        docstore = type("D", (), {"docs": {}})()

        def as_retriever(self, **_kwargs):
            return _Retriever()

    generator = _FakeGenerator("Paracetamol is an analgesic.")
    result = ask(_Index(), "what is paracetamol?", generator)
    assert result["general_knowledge"] is True
    assert result["grounded"] is False
    assert result["answer"] == "Paracetamol is an analgesic."
    assert result["sources"] == []
    assert result["notes"]


def test_missing_index_names_the_fix(tmp_path) -> None:
    with pytest.raises(FileNotFoundError) as excinfo:
        load_index(tmp_path / "nope", _embed())
    assert "./run.sh index" in str(excinfo.value)


def test_long_document_is_split_into_nodes(tmp_path) -> None:
    documents = [Document(text=LONG, metadata={"source": "x"})]
    index = build_index(documents, _embed(), tmp_path / "idx")
    assert len(index.docstore.docs) > 1


def test_build_messages_is_pure() -> None:
    messages = build_messages("q?", [{"text": "first"}, {"text": "second"}])
    content = messages[1]["content"]
    assert "[1] untitled" in content and "first" in content
    assert "[2] untitled" in content and "second" in content


def test_build_messages_names_each_product() -> None:
    messages = build_messages(
        "what is the composition of boska?",
        [{"text": "Paracetamol 500 mg", "title": "Boska"},
         {"text": "Etoricoxib 120 mg", "title": "Orixa 120"}],
    )
    content = messages[1]["content"]
    assert "[1] Boska" in content
    assert "[2] Orixa 120" in content


def test_txt_and_blank_filtering_still_work(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("plain text")
    (tmp_path / "b.md").write_text("")
    documents = documents_from_dir(tmp_path)
    assert len(documents) == 1


# -- product carry-over -----------------------------------------------------


def _two_product_index(tmp_path):
    documents = [
        Document(text="Paracetamol 500 mg with caffeine. " * 30, metadata={"source": "b", "title": "Boska"}),
        Document(text="Etoricoxib 120 mg for osteoarthritis. " * 30, metadata={"source": "o", "title": "Orixa 120"}),
    ]
    return build_index(documents, _embed(), tmp_path / "idx")


def test_resolve_product_from_the_question() -> None:
    names = ["Orixa 120", "Boska"]
    assert resolve_product("composition of boska", None, names) == "Boska"


def test_resolve_product_from_history_for_a_follow_up() -> None:
    names = ["Orixa 120", "Boska"]
    follow_up = "what is the composition"
    assert resolve_product(follow_up, ["do you know boska"], names) == "Boska"


def test_longest_name_wins() -> None:
    names = ["Orixa 120", "Orixa 90"]
    assert resolve_product("what about orixa 120?", None, names) == "Orixa 120"


def test_follow_up_prefers_the_product_in_play(tmp_path) -> None:
    index = _two_product_index(tmp_path)
    generator = _FakeGenerator()
    ask(index, "what is the composition", generator, top_k=1,
        history=["do you know boska"])
    prompt = generator.calls[0][1]["content"]
    assert "Product under discussion: Boska" in prompt
    assert "Paracetamol" in prompt


def test_follow_up_about_another_product_switches(tmp_path) -> None:
    index = _two_product_index(tmp_path)
    generator = _FakeGenerator()
    ask(index, "what is the composition of orixa 120?", generator, top_k=1,
        history=["do you know boska"])
    prompt = generator.calls[0][1]["content"]
    assert "Product under discussion: Orixa 120" in prompt
    assert "Etoricoxib" in prompt


def test_product_key_strips_the_vendor_suffix() -> None:
    assert product_key("Boska • Dexa Group") == "Boska"
    assert product_key("Orixa 120 • Dexa Group") == "Orixa 120"


def test_history_matches_real_style_titles(tmp_path) -> None:
    documents = [
        Document(text="Paracetamol 500 mg. " * 30,
                 metadata={"source": "b", "title": "Boska • Dexa Group"}),
        Document(text="Etoricoxib 120 mg. " * 30,
                 metadata={"source": "o", "title": "Orixa 120 • Dexa Group"}),
    ]
    index = build_index(documents, _embed(), tmp_path / "idx")
    names = product_names(index)
    assert "Boska" in names
    assert resolve_product("what is the composition", ["do you know boska"], names) == "Boska"


# -- attribution check ------------------------------------------------------


def test_flags_sentences_with_no_source_vocabulary() -> None:
    passages = [{"text": "• Paracetamol 500 mg\n• Caffeine 30 mg\nFor relief of headache."}]
    answer = (
        "Boska contains 500 mg paracetamol and 30 mg caffeine. "
        "It inhibits prostaglandin synthesis in the central nervous system."
    )
    flagged = unsupported_claims(answer, passages)
    assert len(flagged) == 1
    assert "prostaglandin" in flagged[0]["claim"].lower()


def test_passes_a_sentence_the_passage_supports() -> None:
    passages = [{"text": "• Paracetamol 500 mg\n• Caffeine 30 mg"}]
    answer = "The composition is 500 mg paracetamol and 30 mg caffeine."
    assert unsupported_claims(answer, passages) == []


def test_ignores_very_short_sentences() -> None:
    assert unsupported_claims("In summary.", [{"text": "x"}]) == []


def test_brand_matches_the_whole_family(tmp_path) -> None:
    documents = [
        Document(text="Citicoline 500 mg. " * 30,
                 metadata={"source": "a", "title": "Brainolin 12.5 • Dexa Group"}),
        Document(text="Citicoline 200 mg. " * 30,
                 metadata={"source": "b", "title": "Brainolin PS • Dexa Group"}),
        Document(text="Paracetamol. " * 30,
                 metadata={"source": "c", "title": "Boska • Dexa Group"}),
    ]
    index = build_index(documents, _embed(), tmp_path / "idx")
    names = product_names(index)
    assert resolve_products("do you know brainolin", [], names) == [
        "Brainolin 12.5",
        "Brainolin PS",
    ]


def test_brand_family_survives_a_follow_up(tmp_path) -> None:
    documents = [
        Document(text="Citicoline 500 mg. " * 30,
                 metadata={"source": "a", "title": "Brainolin 12.5 • Dexa Group"}),
        Document(text="Paracetamol. " * 30,
                 metadata={"source": "c", "title": "Boska • Dexa Group"}),
    ]
    index = build_index(documents, _embed(), tmp_path / "idx")
    names = product_names(index)
    resolved = resolve_products("what is the composition", ["do you know brainolin"], names)
    assert resolved == ["Brainolin 12.5"]


def test_full_name_beats_brand_ambiguity(tmp_path) -> None:
    names = ["Orixa 120", "Orixa 90"]
    assert resolve_products("composition of orixa 120", [], names) == ["Orixa 120"]
    assert resolve_products("orixa composition", [], names) == ["Orixa 120", "Orixa 90"]


# -- no cross-product leakage ----------------------------------------------


def _mixed_index(tmp_path):
    documents = [
        Document(text="Azithromycin 500 mg for respiratory infection. " * 30,
                 metadata={"source": "a", "title": "Azitros • Dexa Group"}),
        Document(text="Piracetam 800 mg for memory impairment. " * 30,
                 metadata={"source": "f", "title": "Fepiram 800 • Dexa Group"}),
    ]
    return build_index(documents, _embed(), tmp_path / "idx")


def test_named_product_never_borrows_another_products_passages(tmp_path) -> None:
    index = _mixed_index(tmp_path)
    generator = _FakeGenerator()
    result = ask(index, "what is azitros used for?", generator, top_k=3)
    titles = {s["metadata"]["title"] for s in result["sources"]}
    assert titles == {"Azitros • Dexa Group"}
    assert "Azitros" in generator.calls[0][1]["content"]


def test_family_still_returns_both_variants(tmp_path) -> None:
    documents = [
        Document(text="Citicoline 500 mg. " * 30,
                 metadata={"source": "a", "title": "Brainolin 12.5 • Dexa Group"}),
        Document(text="Citicoline 200 mg. " * 30,
                 metadata={"source": "b", "title": "Brainolin PS • Dexa Group"}),
        Document(text="Piracetam. " * 30,
                 metadata={"source": "f", "title": "Fepiram 800 • Dexa Group"}),
    ]
    index = build_index(documents, _embed(), tmp_path / "idx")
    result = ask(index, "what is the composition of brainolin", _FakeGenerator(), top_k=3)
    titles = {s["metadata"]["title"] for s in result["sources"]}
    assert titles == {"Brainolin 12.5 • Dexa Group", "Brainolin PS • Dexa Group"}


def test_unnamed_question_is_unaffected(tmp_path) -> None:
    index = _mixed_index(tmp_path)
    result = ask(index, "what is used for memory impairment?", _FakeGenerator(), top_k=2)
    assert result["sources"]


# -- product-name integrity -------------------------------------------------


def test_corrects_a_one_character_brand_misspelling() -> None:
    fixed, corrections = correct_product_names(
        "Disulf is indicated for poor circulation.", ["Disolf", "Boska"]
    )
    assert "Disolf" in fixed
    assert corrections == [{"from": "Disulf", "to": "Disolf"}]


def test_does_not_touch_a_real_drug_that_looks_similar() -> None:
    text = "Disulfiram is used for alcohol dependence."
    fixed, corrections = correct_product_names(text, ["Disolf"])
    assert fixed == text
    assert corrections == []


def test_leaves_correct_names_alone() -> None:
    fixed, corrections = correct_product_names("Disolf improves circulation.", ["Disolf"])
    assert fixed == "Disolf improves circulation."
    assert corrections == []


def test_corrects_every_occurrence() -> None:
    fixed, corrections = correct_product_names(
        "Disulf helps. Disulf is a supplement.", ["Disolf"]
    )
    assert fixed.count("Disolf") == 2
    assert len(corrections) == 2


# -- rare-term anchoring ----------------------------------------------------

def _catalog_index(tmp_path):
    documents = [
        Document(text="Boska contains paracetamol 500 mg and caffeine. " * 20,
                 metadata={"source": "b", "title": "Boska • Dexa Group"}),
        Document(text="Cefratam contains cefixime for infection. " * 20,
                 metadata={"source": "c", "title": "Cefratam • Dexa Group"}),
        Document(text="Starcef contains cefixime for infection. " * 20,
                 metadata={"source": "s", "title": "Starcef • Dexa Group"}),
    ]
    return build_index(documents, _embed(), tmp_path / "idx")


def test_rare_ingredient_anchors_the_retrieval(tmp_path) -> None:
    index = _catalog_index(tmp_path)
    result = ask(index, "do you have paracetamol product?", _FakeGenerator(), top_k=3)
    titles = {s["metadata"]["title"] for s in result["sources"]}
    assert titles == {"Boska • Dexa Group"}
    assert result["anchors"] == ["paracetamol"]


def test_common_terms_do_not_anchor(tmp_path) -> None:
    index = _catalog_index(tmp_path)
    result = ask(index, "what is used for infection?", _FakeGenerator(), top_k=2)
    assert result["sources"]


# -- ligature repair --------------------------------------------------------

def test_repairs_broken_ligature_tokens() -> None:
    assert repair_ligatures("Ca\ufffdeine 30 mg") == "Caffeine 30 mg"
    assert repair_ligatures("e\ufffdective relief") == "effective relief"
    assert repair_ligatures("re\ufffdux disease") == "reflux disease"


def test_leaves_clean_text_untouched() -> None:
    text = "Paracetamol 500 mg, no ligatures here."
    assert repair_ligatures(text) == text


# -- repetition collapse ----------------------------------------------------

def test_collapses_a_looping_answer() -> None:
    line = "The product is used to control hypertension during surgery."
    looped = " ".join([line] * 12)
    assert collapse_repeats(looped) == line


def test_keeps_distinct_sentences() -> None:
    text = "It treats hypertension. It controls myocardial ischemia."
    assert collapse_repeats(text) == text


def test_caps_the_sentence_count() -> None:
    text = " ".join(f"Sentence number {i} is different." for i in range(1, 12))
    result = collapse_repeats(text, max_sentences=3)
    assert result.count(".") == 3


def test_ingredient_subject_carries_to_the_next_turn(tmp_path) -> None:
    documents = [
        Document(text="Fonylin contains gliclazide 60 mg for type 2 diabetes. " * 20,
                 metadata={"source": "f", "title": "Fonylin MR 60 mg • Dexa Group"}),
        Document(text="Tensivask contains amlodipine 5 mg for hypertension. " * 20,
                 metadata={"source": "t", "title": "Tensivask 5 mg • Dexa Group"}),
    ]
    index = build_index(documents, _embed(), tmp_path / "idx")
    generator = _FakeGenerator()
    result = ask(
        index,
        "what is its mechanism of action",
        generator,
        top_k=3,
        history=["do you have gliclazide"],
    )
    titles = {s["metadata"]["title"] for s in result["sources"]}
    assert titles == {"Fonylin MR 60 mg • Dexa Group"}


def test_monograph_reaches_a_conversation_about_the_ingredient(tmp_path) -> None:
    documents = [
        Document(text="Fonylin contains gliclazide 60 mg for type 2 diabetes. " * 20,
                 metadata={"source": "f", "title": "Fonylin MR 60 mg • Dexa Group"}),
        Document(text="Tensivask contains amlodipine 5 mg for hypertension. " * 20,
                 metadata={"source": "t", "title": "Tensivask 5 mg • Dexa Group"}),
        Document(text="Gliclazide is a sulfonylurea that increases insulin secretion "
                      "by closing ATP-sensitive potassium channels. " * 10,
                 metadata={"source": "m", "title": "Gliclazide — mechanism of action"}),
    ]
    index = build_index(documents, _embed(), tmp_path / "idx")
    generator = _FakeGenerator()
    ask(index, "what is its mechanism of action", generator, top_k=3,
        history=["do you have gliclazide"])
    prompt = generator.calls[0][1]["content"]
    assert "sulfonylurea" in prompt, "the monograph should be in the context"
    assert "amlodipine" not in prompt, "an unrelated leaflet should not be"


# -- combination products ---------------------------------------------------

def test_extracts_ingredients_from_bullets() -> None:
    text = "• Paracetamol 500 mg\n• Caffeine 30 mg\n2 strips of 10 tablets"
    assert extract_ingredients([text]) == [
        {"name": "Paracetamol", "strength": "500 mg"},
        {"name": "Caffeine", "strength": "30 mg"},
    ]


def test_single_molecule_is_not_a_combination() -> None:
    found = extract_ingredients(["Glice contains glyceryl trinitrate 1 mg per ml."])
    assert is_combination(found) is False


def test_combination_prompt_asks_for_the_relationship(tmp_path) -> None:
    documents = [
        Document(text="• Paracetamol 500 mg\n• Caffeine 30 mg\nFor fast pain relief. " * 10,
                 metadata={"source": "b", "title": "Boska • Dexa Group"}),
    ]
    index = build_index(documents, _embed(), tmp_path / "idx")
    generator = _FakeGenerator()
    result = ask(index, "how do the ingredients work together?", generator, top_k=1)
    prompt = generator.calls[0][1]["content"]
    assert "Active ingredients per product" in prompt
    assert "Boska • Dexa Group = Paracetamol 500 mg, Caffeine 30 mg" in prompt
    assert len(result["ingredients"]) == 2


def test_detects_when_a_passage_explains_the_relationship() -> None:
    from rag.composition import states_relationship

    assert states_relationship(["Caffeine enhances the analgesic effect of paracetamol."])
    assert not states_relationship(["Paracetamol 500 mg. For relief of pain."])


def test_notes_the_absence_of_a_stated_relationship(tmp_path) -> None:
    documents = [
        Document(text="• Paracetamol 500 mg\n• Caffeine 30 mg\nFor fast pain relief. " * 10,
                 metadata={"source": "b", "title": "Boska • Dexa Group"}),
    ]
    index = build_index(documents, _embed(), tmp_path / "idx")
    result = ask(index, "how do the ingredients work together?", _FakeGenerator(), top_k=1)
    assert result["relationship_stated"] is False
    assert any("does not describe how these ingredients relate" in n for n in result["notes"])


def test_no_note_when_the_relationship_is_stated(tmp_path) -> None:
    documents = [
        Document(text="• Paracetamol 500 mg\n• Caffeine 30 mg\nCaffeine enhances the "
                      "analgesic effect of paracetamol. " * 10,
                 metadata={"source": "b", "title": "Boska • Dexa Group"}),
    ]
    index = build_index(documents, _embed(), tmp_path / "idx")
    result = ask(index, "how do the ingredients work together?", _FakeGenerator(), top_k=1)
    assert result["relationship_stated"] is True
    assert result["notes"] == []


# -- greetings and weak matches --------------------------------------------

def test_greeting_returns_guidance_without_retrieving(tmp_path) -> None:
    index = _catalog_index(tmp_path)
    generator = _FakeGenerator()
    result = ask(index, "hi", generator)
    assert result["abstained"] is True
    assert result["reason"] == "greeting"
    assert "Ask me about one of the products" in result["answer"]
    assert generator.calls == []


def test_weak_match_answers_from_general_knowledge(tmp_path) -> None:
    from llama_index.core.schema import NodeWithScore, TextNode

    class _Retriever:
        def retrieve(self, _question):
            return [NodeWithScore(node=TextNode(text="Stimuno 100 ml"), score=0.30)]

    class _Index:
        docstore = type("D", (), {"docs": {}})()

        def as_retriever(self, **_kwargs):
            return _Retriever()

    generator = _FakeGenerator("Try the reset link on the login page.")
    result = ask(_Index(), "how do I reset my password", generator)
    assert result["general_knowledge"] is True
    assert result["grounded"] is False
    assert "0.55" in result["reason"]
    assert len(generator.calls) == 1
    assert "general knowledge" in generator.calls[0][0]["content"]


# -- PDF ingestion ----------------------------------------------------------

def test_pdf_is_converted_to_markdown_then_repaired(tmp_path, monkeypatch) -> None:
    import rag.index as index

    fake = tmp_path / "leaflet.pdf"
    fake.write_bytes(b"%PDF-1.4")
    monkeypatch.setattr(index, "_pdf_to_markdown", lambda _p: "# Product\nCa\ufffdeine 30 mg")
    monkeypatch.setattr(index, "_pdf_text", lambda _p: "fallback")
    text = index._read_document(fake)
    assert text.startswith("# Product")
    assert "Caffeine 30 mg" in text


def test_pdf_falls_back_to_pypdf_when_markitdown_is_empty(tmp_path, monkeypatch) -> None:
    import rag.index as index

    fake = tmp_path / "scan.pdf"
    fake.write_bytes(b"%PDF-1.4")
    monkeypatch.setattr(index, "_pdf_to_markdown", lambda _p: "")
    monkeypatch.setattr(index, "_pdf_text", lambda _p: "fallback text")
    assert index._read_document(fake) == "fallback text"


def test_query_intent_words_are_not_anchors(tmp_path) -> None:
    documents = [
        Document(text="Triacef contains ceftriaxone. Side effects: nausea. " * 20,
                 metadata={"source": "t", "title": "Triacef • Dexa Group"}),
        Document(text="Fepiram contains piracetam. Side effects: dizziness. " * 20,
                 metadata={"source": "f", "title": "Fepiram 800 • Dexa Group"}),
        Document(text="Tensivask contains amlodipine. Side effects: diarrhea. " * 20,
                 metadata={"source": "x", "title": "Tensivask 5 mg • Dexa Group"}),
    ]
    index = build_index(documents, _embed(), tmp_path / "idx")
    result = ask(index, "what are the side effects of ceftriaxone?",
                 _FakeGenerator(), top_k=3)
    titles = {s["metadata"]["title"] for s in result["sources"]}
    assert titles == {"Triacef • Dexa Group"}
    assert result["anchors"] == ["ceftriaxone"]


def test_embedding_accepts_gpu_layers() -> None:
    from rag.embeddings import LlamaCppEmbedding

    assert LlamaCppEmbedding(n_gpu_layers=5).n_gpu_layers == 5


# -- catalogue and availability questions -----------------------------------


def _glumin_index(tmp_path):
    documents = [
        Document(text="Glumin 500 contains metformin HCl 500 mg for type 2 diabetes. " * 10,
                 metadata={"source": "g", "title": "Glumin 500 • Dexa Group"}),
        Document(text="Glumin XR 1000 contains metformin HCl 1000 mg for type 2 diabetes. " * 10,
                 metadata={"source": "x", "title": "Glumin XR 1000 • Dexa Group"}),
        Document(text="Boska contains paracetamol 500 mg and caffeine 30 mg. " * 10,
                 metadata={"source": "b", "title": "Boska • Dexa Group"}),
    ]
    return build_index(documents, _embed(), tmp_path / "idx")


def test_availability_question_lists_every_matching_product(tmp_path) -> None:
    index = _glumin_index(tmp_path)
    generator = _FakeGenerator()
    result = ask(index, "do we have metformin?", generator, top_k=3)
    assert "Glumin 500" in result["answer"] and "Glumin XR 1000" in result["answer"]
    assert "Boska" not in result["answer"]
    assert {s["metadata"]["title"] for s in result["sources"]} == {
        "Glumin 500 • Dexa Group",
        "Glumin XR 1000 • Dexa Group",
    }
    assert result["anchors"] == ["metformin"]
    assert generator.calls == [], "membership is a fact about the index, not a prompt"


def test_availability_corrects_a_misspelled_molecule(tmp_path) -> None:
    index = _glumin_index(tmp_path)
    generator = _FakeGenerator()
    result = ask(index, "do we have meformin", generator, top_k=3)
    assert "metformin" in result["answer"]
    assert "Glumin 500" in result["answer"]
    assert any('Read "meformin" as "metformin"' in note for note in result["notes"])
    assert {s["metadata"]["title"] for s in result["sources"]} == {
        "Glumin 500 • Dexa Group",
        "Glumin XR 1000 • Dexa Group",
    }
    assert generator.calls == []


def test_availability_unknown_subject_abstains_instead_of_guessing(tmp_path) -> None:
    index = _glumin_index(tmp_path)
    generator = _FakeGenerator()
    result = ask(index, "do we have botox?", generator, top_k=3)
    assert result["abstained"] is True
    assert result["grounded"] is False
    assert result["sources"] == []
    assert "couldn't find" in result["answer"]
    assert generator.calls == []


def test_filler_words_are_not_fuzzy_matched_into_a_subject(tmp_path) -> None:
    documents = [
        Document(text="Canderin 8 treats ventricular arrhythmias. " * 20,
                 metadata={"source": "c", "title": "Canderin 8 • Dexa Group"}),
    ]
    index = build_index(documents, _embed(), tmp_path / "idx")
    result = ask(index, "do you have something for fever", _FakeGenerator(), top_k=3)
    assert "ventricular" not in result["answer"]
    assert result["abstained"] is True


def test_product_specific_containment_question(tmp_path) -> None:
    index = _glumin_index(tmp_path)
    generator = _FakeGenerator()
    result = ask(index, "does Boska contain caffeine?", generator, top_k=3)
    assert "Yes" in result["answer"] and "Boska contains caffeine" in result["answer"]
    assert generator.calls == []
    negative = ask(index, "does Boska contain metformin?", generator, top_k=3)
    assert "No" in negative["answer"] and "does not mention metformin" in negative["answer"]
    assert generator.calls == []


def test_catalogue_count_comes_from_the_index_not_the_model(tmp_path) -> None:
    index = _glumin_index(tmp_path)
    generator = _FakeGenerator()
    result = ask(index, "how many sku we have", generator, top_k=3)
    assert "3 product leaflets" in result["answer"]
    assert "2 brands" in result["answer"]  # Glumin 500 and Glumin XR 1000 share a brand
    assert result["sources"] == []
    assert result["abstained"] is False
    assert generator.calls == []


def test_catalogue_list_is_not_treated_as_a_greeting(tmp_path) -> None:
    index = _glumin_index(tmp_path)
    generator = _FakeGenerator()
    result = ask(index, "what products do you have", generator, top_k=3)
    assert result["reason"] == "catalogue"
    for name in ("Boska", "Glumin 500", "Glumin XR 1000"):
        assert name in result["answer"]
    assert generator.calls == []


def test_misspelled_molecule_anchors_an_ordinary_question(tmp_path) -> None:
    index = _glumin_index(tmp_path)
    generator = _FakeGenerator()
    result = ask(index, "what are the side effects of meformin", generator, top_k=3)
    assert result["anchors"] == ["metformin"]
    assert {s["metadata"]["title"] for s in result["sources"]} == {
        "Glumin 500 • Dexa Group",
        "Glumin XR 1000 • Dexa Group",
    }
    assert any('Read "meformin" as "metformin"' in note for note in result["notes"])
    assert "Glumin" in generator.calls[0][1]["content"]


def test_sources_merge_chunks_of_the_same_product(tmp_path) -> None:
    long_boska = "Boska contains paracetamol 500 mg and caffeine 30 mg for pain relief. " * 60
    documents = [
        Document(text=long_boska, metadata={"source": "b", "title": "Boska • Dexa Group"}),
        Document(text="Cefratam contains cefixime for infection. " * 20,
                 metadata={"source": "c", "title": "Cefratam • Dexa Group"}),
    ]
    index = build_index(documents, _embed(), tmp_path / "idx")
    result = ask(index, "what is boska used for?", _FakeGenerator(), top_k=3)
    titles = [s["metadata"]["title"] for s in result["sources"]]
    assert titles == ["Boska • Dexa Group"], "two chunks must read as one source"


def test_filtered_count_lists_the_matching_products(tmp_path) -> None:
    index = _glumin_index(tmp_path)
    generator = _FakeGenerator()
    result = ask(index, "how many products mention metformin?", generator, top_k=3)
    assert "2 product leaflets" in result["answer"]
    assert "Glumin 500" in result["answer"] and "Glumin XR 1000" in result["answer"]
    assert "Boska" not in result["answer"]
    assert generator.calls == []


def test_singular_count_uses_singular_verb(tmp_path) -> None:
    index = _glumin_index(tmp_path)
    result = ask(index, "how many products contain paracetamol?", _FakeGenerator(), top_k=3)
    assert result["answer"].startswith("1 product leaflet mentions paracetamol")


def test_brand_count_groups_products_under_one_brand(tmp_path) -> None:
    index = _glumin_index(tmp_path)
    result = ask(index, "how many brands have metformin?", _FakeGenerator(), top_k=3)
    assert result["answer"].startswith("1 brand mentions metformin")
    assert "Glumin" in result["answer"]


def test_catalogue_count_ignores_the_previous_product_subject(tmp_path) -> None:
    """'how many SKU' after a metformin question is still a catalogue question."""
    index = _glumin_index(tmp_path)
    generator = _FakeGenerator()
    result = ask(
        index, "how many sku we have", generator, top_k=3,
        history=["do we have metformin"],
    )
    assert result["reason"] == "catalogue"
    assert "3 product leaflets" in result["answer"]
    assert "Glumin" not in result["answer"]
    assert generator.calls == []


def test_availability_after_another_product_answers_about_the_new_subject(tmp_path) -> None:
    index = _glumin_index(tmp_path)
    result = ask(
        index, "do we have metformin?", _FakeGenerator(), top_k=3,
        history=["what is boska used for?"],
    )
    assert "Yes" in result["answer"] and "metformin is in" in result["answer"]
    assert "Boska" not in result["answer"]
    assert {s["metadata"]["title"] for s in result["sources"]} == {
        "Glumin 500 • Dexa Group",
        "Glumin XR 1000 • Dexa Group",
    }


def test_back_reference_keeps_the_previous_product(tmp_path) -> None:
    index = _glumin_index(tmp_path)
    result = ask(
        index, "does it contain caffeine?", _FakeGenerator(), top_k=3,
        history=["what is boska used for?"],
    )
    assert "Boska contains caffeine" in result["answer"]


# -- extractive mode (low-memory hosts) --------------------------------------


class _ExplodingGenerator:
    def generate(self, messages, config):  # pragma: no cover - must not run
        raise AssertionError("generator must not be called in extractive mode")


def test_extractive_mode_quotes_the_leaflet(tmp_path) -> None:
    documents = [
        Document(
            text=(
                "Boska contains paracetamol 500 mg and caffeine 30 mg. "
                "Boska is used for fast relief of headache and toothache. " * 12
            ),
            metadata={"source": "b", "title": "Boska • Dexa Group"},
        ),
    ]
    index = build_index(documents, _embed(), tmp_path / "idx")
    result = ask(
        index, "what is boska used for?", _ExplodingGenerator(), top_k=2, extractive=True
    )
    assert result["grounded"] is True
    assert result["answer"].startswith("Boska: ")
    assert "headache" in result["answer"] or "toothache" in result["answer"]
    assert result["sources"]
    assert result["unsupported"] == []
    assert any("Extractive mode" in note for note in result["notes"])
    assert result["reason"] == "extractive"


def test_extractive_mode_does_not_guess_from_general_knowledge(tmp_path) -> None:
    from llama_index.core.schema import NodeWithScore, TextNode

    class _Retriever:
        def retrieve(self, _question):
            return [NodeWithScore(node=TextNode(text="Stimuno 100 ml"), score=0.30)]

    class _Index:
        docstore = type("D", (), {"docs": {}})()

        def as_retriever(self, **_kwargs):
            return _Retriever()

    result = ask(
        _Index(), "how do I reset my password", _ExplodingGenerator(), extractive=True
    )
    assert result["abstained"] is True
    assert result["general_knowledge"] is False
    assert result["sources"] == []
    assert "no language model" in result["answer"]


def test_extractive_mode_keeps_catalogue_and_availability(tmp_path) -> None:
    index = _glumin_index(tmp_path)
    catalog = ask(index, "how many sku we have", _ExplodingGenerator(), extractive=True)
    assert "3 product leaflets" in catalog["answer"]
    availability = ask(
        index, "do we have metformin", _ExplodingGenerator(), extractive=True
    )
    assert "Glumin 500" in availability["answer"]


def test_new_subject_in_question_beats_the_previous_product(tmp_path) -> None:
    """After Boska, a ceftriaxone question must not stay on Boska."""
    index = _catalog_index(tmp_path)
    result = ask(
        index, "what are the side effects of cefixime?", _FakeGenerator(), top_k=3,
        history=["what is boska used for?"],
    )
    titles = {s["metadata"]["title"] for s in result["sources"]}
    assert titles == {"Cefratam • Dexa Group", "Starcef • Dexa Group"}
    assert "Boska" not in titles
    assert result["anchors"] == ["cefixime"]


def test_extractive_new_subject_after_product_question(tmp_path) -> None:
    """Same rule in extractive mode (the sequence that exposed the bug)."""
    documents = [
        Document(text="Boska contains paracetamol 500 mg and caffeine 30 mg. "
                      "Boska is used for fast relief of headache. " * 10,
                 metadata={"source": "b", "title": "Boska • Dexa Group"}),
        Document(text="Triacef contains ceftriaxone 1 g for bacterial infections. "
                      "Triacef is given by injection. " * 10,
                 metadata={"source": "t", "title": "Triacef • Dexa Group"}),
    ]
    index = build_index(documents, _embed(), tmp_path / "idx")
    result = ask(
        index, "what are the side effects of ceftriaxone?", _ExplodingGenerator(),
        top_k=2, history=["what is boska used for?"], extractive=True,
    )
    assert result["answer"].startswith("Triacef: ")
    assert any("side effects" in note for note in result["notes"])


def test_longer_product_name_beats_its_own_prefix(tmp_path) -> None:
    names = ["Eyboost", "Eyboost Plus", "Starcef", "Starcef 200 mg"]
    assert resolve_products("what is eyboost plus?", [], names) == ["Eyboost Plus"]
    assert resolve_products("what is starcef 200 mg used for?", [], names) == ["Starcef 200 mg"]
    assert resolve_products("what is eyboost used for?", [], names) == ["Eyboost"]
