import pytest

from askdocs.parsing import (
    BAD_CHAR,
    clean_bad_chars,
    clean_paper,
    count_bibliography_lines,
    count_style_tags,
    cut_back_matter,
    demote_headings,
    drop_numeric_lines,
    find_headings,
    fix_code_blocks,
    heading_kind,
    heading_stats,
    join_split_words,
    normalise_whitespace,
    promote_headings,
    remove_furniture,
    repeated_lines,
    summarise,
)

PROSE = "The agent reads the passage and writes a short answer.\n"
ENTRY = "A. Author and B. Writer. A made-up paper title. arXiv preprint, 2021.\n"
BODY = "# A Paper\n\n" + PROSE * 100
BIBLIOGRAPHY = "\n" + ENTRY * 30


@pytest.mark.parametrize("line", [
    "# References",
    "#### **References**",
    "**References**",
    "**7 References**",
    "## **7** **References**",
    "References",
    "REFERENCES",
    "7 References",
    "7. References",
    "VII. REFERENCES",
    "R EFERENCES",
    "Bibliography",
    "Bibliographical References",
])
def test_references_heading_styles(line):
    assert heading_kind(line) == "references"


@pytest.mark.parametrize("line", [
    "## Acknowledgments",
    "**Acknowledgements**",
    "ACKNOWLEDGMENT",
    "8 Acknowledgement",
    "Acknowledgments and Disclosure of Funding",
])
def test_acknowledgments_heading_styles(line):
    assert heading_kind(line) == "acknowledgments"


@pytest.mark.parametrize("line", [
    "",
    "References to earlier work are limited.",
    "References . . . . . 23",
    "**Acknowledgments.** We thank the reviewers.",
    "references",
    "Preferences",
])
def test_lines_that_are_not_headings(line):
    assert heading_kind(line) is None


def test_cut_removes_references_and_everything_after():
    cut = cut_back_matter(BODY + "## 7 References\n" + BIBLIOGRAPHY + "# Appendix\n")
    assert (cut.text, cut.heading, cut.flag) == (BODY, "7 References", "ok")


def test_long_appendix_after_early_references():
    appendix = "# A Details\n\n" + PROSE * 500
    text = BODY + "## References\n" + BIBLIOGRAPHY + appendix
    assert find_headings(text)[0].position / len(text) < 0.2
    cut = cut_back_matter(text)
    assert (cut.text, cut.flag) == (BODY, "ok")


def test_references_line_inside_an_appendix_is_not_the_cut():
    appendix = "# A Prompts\n\n" + PROSE * 50 + "References\n" + PROSE * 50
    text = BODY + "## References\n" + BIBLIOGRAPHY + appendix
    assert len(find_headings(text)) == 2
    assert cut_back_matter(text).text == BODY


def test_unverified_heading_before_the_real_one_is_skipped():
    start = BODY + "References\n" + PROSE * 50
    cut = cut_back_matter(start + "## Bibliography\n" + BIBLIOGRAPHY)
    assert (cut.text, cut.heading, cut.flag) == (start, "Bibliography", "ok")


def test_heading_followed_by_prose_is_unverified():
    text = BODY + "## References\n\n" + PROSE * 50
    cut = cut_back_matter(text)
    assert (cut.text, cut.heading, cut.flag) == (text, "", "unverified")


@pytest.mark.parametrize("entries, flag", [(3, "unverified"), (4, "ok")])
def test_four_bibliography_lines_are_enough(entries, flag):
    text = BODY + "## References\n" + ENTRY * entries + PROSE * 50
    assert cut_back_matter(text).flag == flag


@pytest.mark.parametrize("line", [
    "[12] A. Author. A title.",
    "**12.** A. Author. A title.",
    "doi 10.1000/182",
    "https://example.org/paper",
    "In Proceedings of a meeting",
    "International Conference on Things",
    "Journal of Things",
    "Association for Computational Linguistics",
    "Advances in Neural Information Processing Systems",
    "Writer et al. A title",
    "A. Author, 2021b. A title.",
])
def test_signs_of_a_bibliography(line):
    assert count_bibliography_lines([line, "", PROSE]) == 1


def test_bibliography_lines_after_the_window_do_not_count():
    text = BODY + "## References\n" + PROSE * 40 + ENTRY * 30
    assert cut_back_matter(text).flag == "unverified"


def test_acknowledgments_without_references_is_unverified():
    text = BODY + "## Acknowledgments\n\nWe thank everyone.\n"
    assert cut_back_matter(text).flag == "unverified"


def test_no_heading_is_no_cut():
    cut = cut_back_matter(BODY)
    assert (cut.text, cut.heading, cut.flag) == (BODY, "", "no_cut")


def test_acknowledgments_just_before_references():
    thanks = "## Acknowledgments\n\nWe thank everyone.\n\n"
    cut = cut_back_matter(BODY + thanks + "## References\n" + BIBLIOGRAPHY)
    assert (cut.text, cut.heading, cut.flag) == (BODY, "Acknowledgments", "ok")


def test_acknowledgments_far_before_references_is_kept():
    start = BODY + "## Acknowledgments\n\n" + PROSE * 100
    cut = cut_back_matter(start + "## References\n" + BIBLIOGRAPHY)
    assert (cut.text, cut.heading) == (start, "References")


def test_acknowledgments_after_references_does_not_move_the_cut():
    text = BODY + "## References\n" + BIBLIOGRAPHY + "## Acknowledgments\n\nThanks.\n"
    assert cut_back_matter(text).heading == "References"


def test_normalise_whitespace():
    text = "\n\nOne\N{NO-BREAK SPACE} two \t three  \r\n\r\n\r\n\r\n    indented   code\r\n"
    assert normalise_whitespace(text) == "One two three\n\n    indented code\n"


def test_summarise():
    text = BODY + "## References\n" + BIBLIOGRAPHY
    assert summarise(text, cut_back_matter(text)) == {
        "chars_before": len(text),
        "chars_after": len(BODY),
        "removed_share": round(1 - len(BODY) / len(text), 3),
        "bad_char_share": 0.0,
        "cut_heading": "References",
        "flag": "ok",
    }


def test_bad_char_share_counts_only_the_kept_text():
    bad = "\N{REPLACEMENT CHARACTER}"
    kept = bad * 500 + "x" * 4499 + "\n"
    text = kept + "## References\n" + BIBLIOGRAPHY + bad * 900
    summary = summarise(text, cut_back_matter(text))
    assert summary["bad_char_share"] == 0.1
    assert summary["flag"] == "ok"


@pytest.mark.parametrize("text", ["\n", "Short.\n", "x\n## References\n" + BIBLIOGRAPHY])
def test_little_text_after_the_cut_is_empty(text):
    assert summarise(text, cut_back_matter(text))["flag"] == "empty"


def make_pages(count, edge, first_number=1):
    """Pages with a given top line, different text and a page number below."""
    words = ["apple", "bread", "cloud", "drum", "eagle", "flute", "grape", "house"]
    return [
        f"{edge}\n\n" + "\n".join(f"The {word} {line}" for line in "abcdefgh")
        + f"\n\n{first_number + number}\n"
        for number, word in enumerate(words[:count])
    ]


def test_furniture_headers_and_page_numbers_are_removed():
    pages, removed = remove_furniture(make_pages(5, "**Published at a conference 2023**"))
    assert removed == 10
    assert "Published" not in "".join(pages)
    assert [page.split()[-1] for page in pages] == ["h"] * 5


def test_furniture_headers_that_contain_the_page_number():
    pages = [page.replace("X", str(n)) for n, page in enumerate(make_pages(4, "Writer et al. X"))]
    cleaned, _ = remove_furniture(pages)
    assert "Writer" not in "".join(cleaned)


def test_furniture_page_numbers_can_start_anywhere():
    assert remove_furniture(make_pages(5, "", first_number=117))[1] == 5


def test_furniture_keeps_numbers_out_of_sequence():
    pages = [f"0.{n}\n40\nText {word}\n" for n, word in enumerate(["one", "two", "three"])]
    assert remove_furniture(pages) == (pages, 0)


def test_furniture_keeps_lines_on_few_pages():
    pages = make_pages(8, "")
    pages[0] = "Answer:\n" + pages[0]
    pages[1] = "Answer:\n" + pages[1]
    assert "".join(remove_furniture(pages)[0]).count("Answer:") == 2


def test_furniture_keeps_repeated_lines_inside_the_page():
    filler = "\n".join("abcde")
    pages = [f"{filler}\nOur method wins\n{filler}\n" for _ in range(5)]
    assert "".join(remove_furniture(pages)[0]).count("Our method wins") == 5


def test_bad_chars_mostly_unreadable_line_is_dropped():
    text = f"Good line\n**{BAD_CHAR * 5}** ab\nNext line"
    assert clean_bad_chars(text) == ("Good line\nNext line", 1)


def test_bad_chars_in_a_readable_line_are_deleted():
    text = f"The sum <sup>{BAD_CHAR}</sup> of all scores{BAD_CHAR}"
    assert clean_bad_chars(text) == ("The sum  of all scores", 0)


@pytest.mark.parametrize("line", [
    "0.4", "40", "0 20 40 60", "**89.5** 33.5", "- - -", "<sup>2</sup>", "(3)", "83%",
])
def test_numeric_lines_are_dropped(line):
    assert drop_numeric_lines(f"Some text\n{line}\nMore") == ("Some text\nMore", 1)


@pytest.mark.parametrize("line", ["CoT prompt 4.0%", "_x_ = 3", "α = 3", "", "```"])
def test_lines_with_letters_blank_lines_and_fences_are_kept(line):
    assert drop_numeric_lines(f"Some text\n\n{line}") == (f"Some text\n\n{line}", 0)


def test_number_that_finishes_a_sentence_is_kept():
    text = "These models support a sequence length of\n2,048.\n\n40\n"
    cleaned, dropped = drop_numeric_lines(text)
    assert cleaned == "These models support a sequence length of\n2,048.\n\n"
    assert dropped == 1


def test_number_below_a_finished_sentence_is_dropped():
    text = "These models support a very long sequence.\n40"
    assert drop_numeric_lines(text)[1] == 1


@pytest.mark.parametrize("split, whole", [
    ("the top 5 re\ntrieved passages", "the top 5 retrieved\npassages"),
    ("the top 5 re\n\ntrieved passages", "the top 5 retrieved\n\npassages"),
    ("what we Re\ntrieved, and", "what we Retrieved,\nand"),
    ("what we re\ntrieved.\nNext", "what we retrieved.\nNext"),
])
def test_split_words_are_joined(split, whole):
    known = "\n\nWe retrieved ten documents."
    assert join_split_words(split + known) == (whole + known, 1)


@pytest.mark.parametrize("text", [
    # "inform" appears, but "in" and "form" are words of this paper too
    "We store data in\nform of rows.\n\nRows in a form inform the user.",
    # "we re-trained" must not become "were-trained"
    "So we\nre-trained it.\n\nThey were good and we won.",
    # the joined word appears nowhere else
    "the top 5 re\ntrieved passages",
    "## We re\ntrieved\n\nWe retrieved ten documents.",
    "```\nwe re\ntrieved\n```\n\nWe retrieved ten documents.",
    "what we re.\ntrieved\n\nWe retrieved ten documents.",
])
def test_words_that_are_not_joined(text):
    assert join_split_words(text) == (text, 0)


def test_halves_of_a_word_split_twice_do_not_count_as_words():
    text = "we re\ntrieved one\nand re\ntrieved two\n\nWe retrieved ten."
    assert join_split_words(text)[1] == 2


TITLE = "# A Title"


@pytest.mark.parametrize("heading", [
    "## " + "word " * 15 + "word",
    "## We introduce two memory architectures for agents.",
    "## + 3",
])
def test_fake_headings_are_demoted(heading):
    assert demote_headings(f"{TITLE}\n{heading}") == f"{TITLE}\n{heading[3:]}"


@pytest.mark.parametrize("text", [
    "# " + "Word " * 20 + "word\n\nText",  # the title is always kept
    f"{TITLE}\n## What is an agent?",
    f"{TITLE}\n## Short title.",
    f"{TITLE}\n```\n# This is a comment in code, not a real heading.\n```",
])
def test_real_headings_and_code_are_not_demoted(text):
    assert demote_headings(text) == text


def test_numbered_lines_are_promoted():
    text = "1 INTRODUCTION\n\nText\n\n**2** **Method**\n\n2.1 Data\n\n**2.2.** **Model**\n"
    assert promote_headings(text) == (
        "## 1 INTRODUCTION\n\nText\n\n## 2 Method\n\n### 2.1 Data\n\n### 2.2. Model\n"
    )


def test_roman_and_letter_headings_are_promoted():
    text = "I. INTRODUCTION\n\nII. OVERVIEW\n\n_A._ _Naive_ _RAG_\n\n_B._ _Advanced_ _RAG_"
    assert promote_headings(text).split("\n\n") == [
        "## I. INTRODUCTION", "## II. OVERVIEW", "### A. Naive RAG", "### B. Advanced RAG",
    ]


def test_existing_numbered_headings_get_the_level_of_their_number():
    text = "#### **1 Introduction**\n\n#### **1.1 Scope**\n\n#### Outlook"
    assert promote_headings(text) == "## 1 Introduction\n\n### 1.1 Scope\n\n#### Outlook"


@pytest.mark.parametrize("line", [
    "3.2 million users were active",
    "3.2 Million users were active in the first month.",
    "3.2 Background 14",  # contents page
    "3.2 A 10 20 30 40",  # table row
    "3.2 " + "Word " * 16,
    "3.7 Not the next number",
    "4 Plain top-level title without capitals",
    "Text above\n3.2 Title",
    "```\n3.2 Title\n```",
])
def test_lines_that_are_not_promoted(line):
    text = f"## 3 Method\n\n### 3.1 Data\n\n{line}"
    assert promote_headings(text) == text


def test_heading_before_the_end_of_a_code_block_is_moved_out():
    text = "```\n me@example.org\n\n## Names\n\n### Abstract\n\n```\n\nText"
    assert fix_code_blocks(text) == (
        "```\n me@example.org\n\n```\n\n## Names\n\n### Abstract\n\n\nText"
    )


def test_code_block_opened_at_the_end_of_a_line():
    text = "Despite the sig```\n  code\n```\nnificant progress"
    assert fix_code_blocks(text) == "Despite the sig\n```\n  code\n```\nnificant progress"


@pytest.mark.parametrize("text", [
    "## Title\n\n```\ncode\n```",
    "```\n# comment\ncode\n\n# comment\n```\n\nText",
    "Use ```` click(5) ```` here\n\n## Title",
])
def test_correct_code_blocks_are_unchanged(text):
    assert fix_code_blocks(text) == text


def test_code_on_a_single_line_does_not_open_a_code_block():
    text = "```` click(5) ````\n\n1 INTRODUCTION"
    assert promote_headings(text) == "```` click(5) ````\n\n## 1 INTRODUCTION"


def test_heading_stats():
    assert heading_stats("# Title\n" + "x" * 92) == (1, 0.07)
    assert heading_stats("```\n# comment\n```") == (0, 0.0)


def test_repeated_lines():
    text = "a b\n" * 3 + "c\n" * 2 + "\n" * 5 + "```\n" * 4
    assert repeated_lines(text) == {"a b": 3}


def test_count_style_tags():
    assert count_style_tags("<mark>a</mark> <u>b</u> ~~c~~ ~5 <sup>2</sup>") == 6


def test_clean_paper_applies_all_rules():
    body = f"# A Title\n\n1 INTRODUCTION\n\n{BAD_CHAR * 3}\n\n0.4\n\n{PROSE * 50}"
    pages = [
        f"My Conference\n{body}\n1",
        "My Conference\nThe second page.\n2",
        f"My Conference\nThe third page.\n\nReferences\n{BIBLIOGRAPHY}\n3",
    ]
    text, report = clean_paper(pages)
    assert text.startswith("# A Title\n\n## 1 INTRODUCTION\n\nThe agent")
    assert "My Conference" not in text and "References" not in text
    assert report["chars_after"] == len(text)
    expected = {
        "flag": "ok", "n_headings": 2, "furniture_lines_removed": 6, "style_tags": 0,
        "bad_lines_dropped": 1, "bad_chars_removed": 3, "bad_char_share": 0.0,
        "numeric_lines_dropped": 1,
    }
    assert {key: report[key] for key in expected} == expected
