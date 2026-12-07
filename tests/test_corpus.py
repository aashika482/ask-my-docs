import pytest

from askdocs.config import load_settings
from askdocs.corpus import (
    build_row,
    check_foundations,
    choose_for_year,
    key_phrase_matches,
    normalise_title,
    sort_rows,
    title_matches,
)


def candidate(arxiv_id, citations, title="A RAG paper"):
    external = {"ArXiv": arxiv_id} if arxiv_id else {"DOI": "10.1/x"}
    return {"title": title, "citationCount": citations, "externalIds": external}


def details(category="cs.CL", comment="", title="A RAG paper"):
    return {
        "version": 2,
        "title": title,
        "primary_category": category,
        "published": "2024-01-31",
        "comment": comment,
    }


def choose(candidates, quota, arxiv=None, excluded=(), taken=()):
    """Run choose_for_year; by default every candidate has good arXiv details."""
    known = {c["externalIds"].get("ArXiv"): details() for c in candidates}
    known |= arxiv or {}
    return choose_for_year(candidates, quota, r"rags?\b", set(excluded), set(taken), known)


def chosen_ids(selection):
    return [c["externalIds"]["ArXiv"] for c in selection.chosen]


def test_quota_takes_the_most_cited():
    papers = [candidate("2401.1", 5), candidate("2401.2", 50), candidate("2401.3", 20)]

    assert chosen_ids(choose(papers, 2)) == ["2401.2", "2401.3"]


def test_ties_are_broken_by_arxiv_id_whatever_the_input_order():
    papers = [candidate("2401.3", 7), candidate("2401.1", 7), candidate("2401.2", 7)]

    assert chosen_ids(choose(papers, 2)) == ["2401.1", "2401.2"]
    assert chosen_ids(choose(papers[::-1], 2)) == ["2401.1", "2401.2"]


def test_paper_from_an_earlier_layer_is_replaced_by_the_next_ranked():
    papers = [candidate("2401.1", 9), candidate("2401.2", 8), candidate("2401.3", 7)]

    selection = choose(papers, 2, taken=["2401.1"])

    assert chosen_ids(selection) == ["2401.2", "2401.3"]
    assert selection.skips == {"already_chosen": 1}


def test_same_arxiv_id_twice_in_one_search_is_chosen_once():
    selection = choose([candidate("2401.1", 9), candidate("2401.1", 3)], 2)

    assert chosen_ids(selection) == ["2401.1"]


@pytest.mark.parametrize(
    ("reason", "first", "arxiv", "excluded"),
    [
        ("no_arxiv_id", candidate(None, 9), {}, []),
        ("excluded", candidate("2401.1", 9), {}, ["2401.1"]),
        ("title_mismatch", candidate("2401.1", 9, "Qwen3 Report"), {}, []),
        ("not_on_arxiv", candidate("2401.1", 9), {"2401.1": None}, []),
        ("not_cs", candidate("2401.1", 9), {"2401.1": details("stat.ML")}, []),
        (
            "withdrawn",
            candidate("2401.1", 9),
            {"2401.1": details(comment="This paper has been withdrawn by the authors")},
            [],
        ),
    ],
)
def test_each_skip_reason_is_counted_and_replaced(reason, first, arxiv, excluded):
    selection = choose([first, candidate("2401.2", 1)], 1, arxiv, excluded)

    assert chosen_ids(selection) == ["2401.2"]
    assert selection.skips == {reason: 1}


def test_title_mismatches_are_kept_for_the_report():
    removed = candidate("2401.1", 9, "Qwen3 Report")

    assert choose([removed, candidate("2401.2", 1)], 1).title_mismatches == [removed]


def test_shortfall_returns_fewer_than_the_quota():
    selection = choose([candidate("2401.1", 9)], 3)

    assert len(selection.chosen) == 1
    assert selection.needed == []


def test_missing_details_are_requested_only_for_open_places():
    papers = [candidate(f"2401.{n}", 10 - n) for n in range(1, 6)]

    selection = choose_for_year(
        papers, 3, r"rags?\b", set(), set(), {"2401.1": details()}
    )

    assert chosen_ids(selection) == ["2401.1"]
    assert selection.needed == ["2401.2", "2401.3"]


def test_normalise_title():
    assert normalise_title("Self-RAG:  Learning\n to Retrieve") == (
        "self rag: learning to retrieve"
    )


def test_key_phrase_ignores_case_and_hyphens():
    title = "Text Embeddings by Weakly Supervised Contrastive Pre-training"

    assert key_phrase_matches("weakly-supervised contrastive pre-training", title)


def test_key_phrase_must_be_whole_words():
    assert key_phrase_matches("ares", "ARES: An Automated Evaluation Framework")
    assert not key_phrase_matches("ares", "A Study That Compares Retrievers")


def test_check_foundations_lists_every_failure():
    foundations = [
        {"arxiv_id": "1", "key_phrase": "react"},
        {"arxiv_id": "2", "key_phrase": "colbert"},
        {"arxiv_id": "3", "key_phrase": "realm"},
    ]
    arxiv = {
        "1": details(title="ReAct: Synergizing Reasoning and Acting"),
        "2": details(title="Exoplanets Around Red Dwarfs"),
        "3": None,
    }

    failures = check_foundations(foundations, arxiv)

    assert [failure.split(":")[0] for failure in failures] == ["2", "3"]


@pytest.mark.parametrize(
    ("layer", "title", "expected"),
    [
        ("rag", "HippoRAG: Neurobiologically Inspired Long-Term Memory", True),
        ("rag", "Retrieval-Augmented Image Captioning", True),
        ("rag", "Qwen3 Technical Report", False),
        ("agents", "SWE-agent: Agent-Computer Interfaces", True),
        ("agents", "AgentBench: Evaluating LLMs", True),
        ("agents", "Qwen3 Technical Report", False),
    ],
)
def test_title_patterns_in_settings(layer, title, expected):
    pattern = load_settings()["corpus"]["layers"][layer]["title_pattern"]

    assert title_matches(title, pattern) is expected


def test_rows_use_the_given_date_and_sort_by_layer_then_id():
    rows = [
        build_row("2401.2", details(), 2024, "rag", 5, "2026-01-02"),
        build_row("2401.1", details(), 2024, "rag", 5, "2026-01-02"),
        build_row("2401.9", details(), 2024, "agents", 5, "2026-01-02"),
    ]

    assert [row["arxiv_id"] for row in sort_rows(rows)] == ["2401.9", "2401.1", "2401.2"]
    assert rows[0]["citations_counted_on"] == "2026-01-02"
    assert rows[0]["version"] == 2
