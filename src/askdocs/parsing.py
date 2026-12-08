"""Clean up converted papers and cut the back matter. No network calls.

The rules run in this order: remove_furniture, fix_code_blocks, clean_bad_chars,
drop_numeric_lines, cut_back_matter, join_split_words, demote_headings,
promote_headings.
"""

import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace

# A References heading counts only if at least MIN_HITS of the next WINDOW
# non-empty lines look like part of a bibliography.
WINDOW = 40
MIN_HITS = 4
ACKNOWLEDGMENTS_REACH = 5000  # characters before the references heading
MIN_CHARS = 2000  # a paper with less text than this after the cut is "empty"
BAD_CHAR = "\N{REPLACEMENT CHARACTER}"  # a character that could not be decoded
BAD_LINE_SHARE = 0.3  # a line with at least this share of bad characters is dropped

# Headers, footers and page numbers are only looked for at the page edges.
EDGE_LINES = 4  # non-empty lines at the top and at the bottom of a page
MIN_PAGES = 3
MIN_PAGE_SHARE = 0.35  # lower values also remove content such as "Answer:"

PROSE_WORDS = 6  # a line with this many words of letters only is taken as prose
MAX_HEADING_WORDS = 15
MAX_SENTENCE_WORDS = 6  # a longer heading ending in . , ; or : is a sentence

# Matched against a line without markup and spaces, because headings in small
# capitals can come out as "R EFERENCES".
NUMBER = r"(?:(?:\d+(?:\.\d+)*|[IVXLC]+)\.?)?"
REFERENCES = re.compile(
    NUMBER + r"(?:(?:Bibliographical)?R(?i:eferences)|B(?i:ibliography))"
)
ACKNOWLEDGMENTS = re.compile(
    NUMBER + r"A(?i:cknowledge?ments?(?:anddisclosureoffunding)?)"
)
BIBLIOGRAPHY_LINE = re.compile(
    r"\b(?:19|20)\d\d[a-z]?\b|arxiv|\bet al\.|proceedings|conference|journal"
    r"|\bdoi\b|https?:|association for computational|advances in neural",
    re.IGNORECASE,
)
BIBLIOGRAPHY_ENTRY = re.compile(r"(?:\[\d+\]|\d{1,3}\.)\s")  # "[12] " or "12. "

DECIMAL_HEADING = re.compile(r"(\d{1,2}(?:\.\d{1,2}){0,3})\.?\s+(\S.*)")  # "3.2 Title"
ROMAN_HEADING = re.compile(r"([IVX]+)\.\s+(\S.*)")  # "II. TITLE"
LETTER_HEADING = re.compile(r"([A-Z])\.\s+(\S.*)")  # "B. Title", below a roman one


@dataclass
class Heading:
    kind: str  # "references" or "acknowledgments"
    text: str
    position: int  # characters from the start of the document
    hits: int  # bibliography-like lines among the next WINDOW non-empty lines


@dataclass
class Cut:
    text: str
    heading: str  # the heading where the text was cut, or ""
    flag: str  # "ok", "no_cut" or "unverified"


def normalise_whitespace(text: str) -> str:
    """Unify line endings and spaces. Indentation is kept, for code and lists."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\N{NO-BREAK SPACE}", " ")
    text = re.sub(r"(?<=\S)[^\S\n]+", " ", text)  # runs of spaces inside a line
    text = re.sub(r"[^\S\n]+$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip("\n") + "\n"


def plain(line: str) -> str:
    """Return a line without Markdown markup and extra spaces."""
    line = re.sub(r"</?(?:sup|sub)>|<br>", "", line)
    line = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", line)  # [text](link)
    line = re.sub(r"^#+ ", "", line.strip())
    return " ".join(re.sub(r"[*_`]", "", line).split())


def count_letters(text: str) -> int:
    return sum(character.isalpha() for character in text)


def is_heading(line: str) -> bool:
    return bool(re.match(r"#+ ", line))


def is_fence(line: str) -> bool:
    """Return whether a line opens or closes a code block."""
    return bool(re.fullmatch(r"\s*`{3,}[^`]*", line))


def mark_code(lines: list[str]) -> Iterator[tuple[str, bool]]:
    """Yield each line and whether it belongs to a fenced code block."""
    inside = False
    for line in lines:
        fence = is_fence(line)
        yield line, inside or fence
        if fence:
            inside = not inside


def fix_code_blocks(text: str) -> str:
    """Repair two mistakes the converter makes around code blocks.

    It can open a block at the end of a prose line, and it can write the heading
    after a block before closing it. Either way, headings end up inside code.
    """
    text = re.sub(r"^([^`\n]*[^`\s][^`\n]*)(```\w*)$", r"\1\n\2", text, flags=re.MULTILINE)
    result = []
    inside = False
    for line in text.split("\n"):
        if is_fence(line):
            position = len(result)
            # Step back over headings with a blank line on both sides.
            while inside and result[position - 1] == "" and is_heading(result[position - 2]):
                if result[position - 3] != "":
                    break
                position -= 2
            result.insert(position, line)
            if position < len(result) - 1:
                result.insert(position + 1, "")
            inside = not inside
        else:
            result.append(line)
    return "\n".join(result)


def edge_lines(lines: list[str]) -> list[int]:
    """Return the positions of the first and last few non-empty lines."""
    filled = [i for i, line in enumerate(lines) if line.strip()]
    return sorted({*filled[:EDGE_LINES], *filled[-EDGE_LINES:]})


def furniture_key(line: str) -> str:
    """Make headers that differ only in their numbers equal."""
    return re.sub(r"\d+", "#", plain(line).lower())


def remove_furniture(pages: list[str]) -> tuple[list[str], int]:
    """Remove running headers, footers and page numbers.

    A header or footer is a line repeated at the edge of many pages. A page
    number is a bare number that goes up by one per page, so the values on a
    chart axis are kept. Returns the pages and how many lines were removed.
    """
    split = [page.split("\n") for page in pages]
    repeats = Counter()
    offsets = Counter()  # printed page number minus position in the PDF
    for index, lines in enumerate(split):
        edges = [lines[i] for i in edge_lines(lines)]
        repeats.update({furniture_key(line) for line in edges})
        offsets.update(
            {int(plain(line)) - index for line in edges
             if re.fullmatch(r"[0-9]{1,4}", plain(line))}
        )
    needed = max(MIN_PAGES, MIN_PAGE_SHARE * len(pages))
    furniture = {
        key for key, count in repeats.items()
        if count >= needed and re.search(r"[a-z]{3}", key)
    }
    offset, count = offsets.most_common(1)[0] if offsets else (0, 0)
    numbered = count >= MIN_PAGES

    cleaned = []
    removed = 0
    for index, lines in enumerate(split):
        drop = {
            i for i in edge_lines(lines)
            if furniture_key(lines[i]) in furniture
            or (numbered and plain(lines[i]) == str(index + offset))
        }
        cleaned.append("\n".join(x for i, x in enumerate(lines) if i not in drop))
        removed += len(drop)
    return cleaned, removed


def clean_bad_chars(text: str) -> tuple[str, int]:
    """Drop lines that are mostly unreadable and delete other bad characters.

    Returns the text and how many lines were dropped.
    """
    kept = []
    dropped = 0
    for line in text.split("\n"):
        if BAD_CHAR in line:
            visible = re.sub(r"[\s-]", "", plain(line))
            if visible.count(BAD_CHAR) >= BAD_LINE_SHARE * len(visible):
                dropped += 1
                continue
            line = re.sub(r"<(sup|sub)>\s*</\1>", "", line.replace(BAD_CHAR, ""))
        kept.append(line)
    return "\n".join(kept), dropped


def is_unfinished_prose(line: str) -> bool:
    """Return whether a sentence seems to continue on the next line."""
    text = plain(line)
    words = [word for word in text.split() if word.strip("(),;:“”\"'").isalpha()]
    return len(words) >= PROSE_WORDS and not re.search(r"[.!?:]$", text)


def drop_numeric_lines(text: str) -> tuple[str, int]:
    """Drop lines without any letter, such as the values on a chart axis.

    Two kinds are kept: code fences, and a line directly below unfinished prose,
    because a sentence can end in a line like "2,048." Returns the text and how
    many lines were dropped.
    """
    kept = []
    dropped = 0
    previous = ""
    for line in text.split("\n"):
        numeric = line.strip() and not count_letters(plain(line))
        fence = is_fence(line)
        if numeric and not fence and not is_unfinished_prose(previous):
            dropped += 1
        else:
            kept.append(line)
        previous = line
    return "\n".join(kept), dropped


def heading_kind(line: str) -> str | None:
    """Return "references" or "acknowledgments" if the line is such a heading."""
    bare = re.sub(r"[#*_`\s]", "", line)
    if REFERENCES.fullmatch(bare):
        return "references"
    if ACKNOWLEDGMENTS.fullmatch(bare):
        return "acknowledgments"
    return None


def count_bibliography_lines(lines: list[str]) -> int:
    """Count lines near the top that look like part of a bibliography."""
    filled = [line for line in lines if line.strip()][:WINDOW]
    return sum(
        bool(BIBLIOGRAPHY_LINE.search(line) or BIBLIOGRAPHY_ENTRY.match(plain(line)))
        for line in filled
    )


def find_headings(text: str) -> list[Heading]:
    """Find every references and acknowledgments heading, in order."""
    lines = text.split("\n")
    headings = []
    position = 0
    for number, line in enumerate(lines):
        kind = heading_kind(line)
        if kind:
            hits = count_bibliography_lines(lines[number + 1 :])
            headings.append(Heading(kind, plain(line), position, hits))
        position += len(line) + 1
    return headings


def cut_back_matter(text: str) -> Cut:
    """Remove the reference list and everything after it.

    Cut at the first references heading followed by a bibliography, or at an
    acknowledgments heading shortly before it.
    """
    headings = find_headings(text)
    if not headings:
        return Cut(text, "", "no_cut")
    verified = [h for h in headings if h.kind == "references" and h.hits >= MIN_HITS]
    if not verified:
        return Cut(text, "", "unverified")
    references = verified[0]
    cut_at = references
    for heading in headings:
        distance = references.position - heading.position
        if heading.kind == "acknowledgments" and 0 < distance <= ACKNOWLEDGMENTS_REACH:
            cut_at = heading
            break
    return Cut(text[: cut_at.position].rstrip() + "\n", cut_at.text, "ok")


def join_split_words(text: str) -> tuple[str, int]:
    """Join words the converter left split over two lines without a hyphen.

    "top 5 re" / "trieved passages" becomes "top 5 retrieved" / "passages". The
    joined word must appear elsewhere in the paper, and at least one half must not
    be a word there, so "data in" / "form a set" is kept even if "inform" appears.
    A second half with a hyphen is kept too ("we" / "re-trained"). Headings and code
    are skipped. Returns the text and how many words were joined.
    """
    lower = text.lower()
    words = set(re.findall(r"[a-z]+", lower))
    # Halves of split words are at line ends and starts, so those don't count.
    before_break = set(re.findall(r"[a-z]+(?![a-z\n])", lower))
    after_break = set(re.findall(r"(?<![a-z\n])[a-z]+", lower))

    result: list[str] = []
    last = None  # position in result of the line above, or None if it is no prose
    joined = 0
    for line, in_code in mark_code(text.split("\n")):
        if not line:
            result.append(line)
            continue
        prose = not in_code and not is_heading(line)
        if prose and last is not None:
            start = re.search(r"(?<!\w)[A-Za-z]{2,}$", result[last])
            end = re.match(r"([a-z]{2,})(?![\w-])\S*", line)
            if start and end:
                first, second = start[0].lower(), end[1]
                is_split = first not in before_break or second not in after_break
                if first + second in words and is_split:
                    result[last] += end[0]
                    line = line[end.end() :].lstrip()
                    joined += 1
                    if not line:
                        continue
        result.append(line)
        last = len(result) - 1 if prose else None
    return "\n".join(result), joined


def demote_headings(text: str) -> str:
    """Turn headings that are sentences, author lists or symbols into plain text.

    The first heading is kept however long it is, because it is the title.
    """
    result = []
    first = True
    for line, in_code in mark_code(text.split("\n")):
        if is_heading(line) and not in_code:
            title = plain(line)
            words = len(title.split())
            sentence = words > MAX_SENTENCE_WORDS and title[-1] in ".,;:"
            too_long = words > MAX_HEADING_WORDS or sentence
            if count_letters(title) < 3 or (too_long and not first):
                line = re.sub(r"^#+ ", "", line)
            first = False
        result.append(line)
    return "\n".join(result)


def roman_value(numeral: str) -> int:
    values = [{"I": 1, "V": 5, "X": 10}[letter] for letter in numeral]
    return sum(
        -value if value < following else value
        for value, following in zip(values, [*values[1:], 0], strict=True)
    )


def read_number(
    line: str, style: str, previous: tuple[int, ...]
) -> list[tuple[str, tuple[int, ...], str]]:
    """Return the possible (style, number, title) readings of a numbered line.

    "3.2 Methods" gives (3, 2). Papers with roman sections number subsections with
    letters, so "B. Methods" below section II gives (2, 2). "I. X" can be both.
    """
    readings = []
    if match := DECIMAL_HEADING.fullmatch(line):
        number = tuple(int(part) for part in match[1].split("."))
        readings.append(("decimal", number, match[2]))
    if match := ROMAN_HEADING.fullmatch(line):
        readings.append(("roman", (roman_value(match[1]),), match[2]))
    if style == "roman" and (match := LETTER_HEADING.fullmatch(line)):
        number = (previous[0], ord(match[1]) - ord("A") + 1)
        readings.append(("roman", number, match[2]))
    return [r for r in readings if style in ("", r[0])]


def follows(previous: tuple[int, ...], number: tuple[int, ...]) -> bool:
    """Return whether a section number comes next: 3.2, then 3.2.1, 3.3 or 4.

    One subsection may be missing (3.2, then 3.4), since a heading can be lost in
    the conversion.
    """
    if not previous:
        return number == (1,)
    if len(number) > len(previous):
        return number == (*previous, 1)
    depth = len(number)
    step = number[-1] - previous[depth - 1]
    same_parent = number[:-1] == previous[: depth - 1]
    return same_parent and 1 <= step <= (1 if depth == 1 else 2)


def is_title(text: str) -> bool:
    """Return whether the text after a section number reads like a title."""
    return (
        len(text.split()) <= MAX_HEADING_WORDS
        and bool(re.match(r"[A-Z“\"']", text))
        and text[-1] not in ".,;:"
        and not re.search(r"\s\d+$", text)  # a contents entry with its page number
        and count_letters(text) >= 3
        and sum(character.isdigit() for character in text) <= 0.2 * len(text)
    )


def promote_headings(text: str) -> str:
    """Turn numbered section titles into headings, with levels from the number.

    "3 Method" becomes ##, "3.2 Data" ###. A plain line must stand alone, read like
    a title and follow the previous number. Bold subsections only need a higher
    number, and plain top-level titles must be in capitals.
    """
    lines = text.split("\n")
    padded = ["", *lines, ""]
    result = []
    previous: tuple[int, ...] = ()
    style = ""
    for index, (line, in_code) in enumerate(mark_code(lines)):
        if in_code or not line.strip():
            result.append(line)
            continue
        alone = not padded[index].strip() and not padded[index + 2].strip()
        bold = not re.sub(r"\*\*.+?\*\*", "", line).strip()
        for new_style, number, title in read_number(plain(line), style, previous):
            if is_heading(line):
                accepted = number > previous
            else:
                accepted = alone and is_title(title) and (
                    follows(previous, number)
                    or (bold and len(number) > 1 and number > previous)
                )
                if len(number) == 1 and not bold and title != title.upper():
                    accepted = False
            if accepted:
                previous, style = number, new_style
                line = "#" * (len(number) + 1) + " " + plain(line)
                break
        result.append(line)
    return "\n".join(result)


def heading_stats(text: str) -> tuple[int, float]:
    """Return the number of headings and their share of all characters."""
    headings = [
        line for line, in_code in mark_code(text.split("\n"))
        if is_heading(line) and not in_code
    ]
    return len(headings), round(sum(map(len, headings)) / len(text), 4)


def repeated_lines(text: str) -> dict[str, int]:
    """Return lines that occur at least 3 times, with their counts."""
    counts = Counter(
        line.strip() for line in text.split("\n")
        if line.strip() and not is_fence(line)
    )
    return {line: count for line, count in counts.items() if count >= 3}


def count_style_tags(text: str) -> int:
    """Count highlight, underline and strikeout markup, which should not occur."""
    return len(re.findall(r"</?mark>|</?u>|~~", text))


def clean_paper(pages: list[str]) -> tuple[str, dict]:
    """Apply all rules to one paper. Return its text and report columns.

    The counts of removed lines and characters cover the whole paper, including
    the part that is cut afterwards. words_joined covers only the kept part.
    """
    pages, furniture = remove_furniture(pages)
    raw = fix_code_blocks(normalise_whitespace("\n\n".join(pages)))
    readable, bad_lines = clean_bad_chars(raw)
    lettered, numeric_lines = drop_numeric_lines(readable)
    before = normalise_whitespace(lettered)
    cut = cut_back_matter(before)
    text, words_joined = join_split_words(cut.text)
    cut = replace(cut, text=promote_headings(demote_headings(text)))
    n_headings, heading_share = heading_stats(cut.text)
    report = summarise(before, cut) | {
        "n_headings": n_headings,
        "heading_share": heading_share,
        "furniture_lines_removed": furniture,
        "bad_lines_dropped": bad_lines,
        "bad_chars_removed": raw.count(BAD_CHAR) - before.count(BAD_CHAR),
        "numeric_lines_dropped": numeric_lines,
        "numeric_share": round(1 - len(lettered) / len(readable), 4),
        "words_joined": words_joined,
        "style_tags": count_style_tags(cut.text),
    }
    return cut.text, report


def summarise(before: str, cut: Cut) -> dict:
    """Return the report columns that describe the cut."""
    chars_before, chars_after = len(before), len(cut.text)
    return {
        "chars_before": chars_before,
        "chars_after": chars_after,
        "removed_share": round(1 - chars_after / chars_before, 3),
        "bad_char_share": round(cut.text.count(BAD_CHAR) / chars_after, 4),
        "cut_heading": cut.heading,
        "flag": "empty" if chars_after < MIN_CHARS else cut.flag,
    }
