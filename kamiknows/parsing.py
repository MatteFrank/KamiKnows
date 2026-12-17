"""Step 1: download arXiv LaTeX sources and parse them into sections and equations.

Output layout of a parse run::

    papers.jsonl                      one record per requested paper (status, counts, errors)
    papers/<paper_id>/paper.json      same record
    papers/<paper_id>/sections.json   [{section_id, level, heading, text}]
    papers/<paper_id>/equations.json  [{equation_id, section_id, raw_latex, context_before, context_after}]
    papers/<paper_id>/flat.tex        main .tex with \\input/\\include inlined
    papers/<paper_id>/source/         downloaded e-print and extracted files

Only LaTeX sources are supported: PDF-only papers are recorded as failed.
"""

from __future__ import annotations

import gzip
import io
import re
import tarfile
import time
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import requests
from matplotlib import _mathtext_data

from kamiknows.common import create_output_dir, write_json, write_jsonl, write_manifest

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_EPRINT_URL = "https://arxiv.org/e-print/{arxiv_id}"
ATOM = {"atom": "http://www.w3.org/2005/Atom"}
USER_AGENT = "KamiKnows/1.0"
ARXIV_REQUEST_INTERVAL_SECONDS = 3.0  # arXiv asks automated clients for one request every 3 s
ARXIV_RETRY_STATUSES = {429, 503}
ARXIV_MAX_ATTEMPTS = 4
_last_request = 0.0

SECTION_LEVELS = {"section": 1, "subsection": 2, "subsubsection": 3}
SECTION_RE = re.compile(r"\\(section|subsection|subsubsection)\*?\{([^{}]+)\}")
BIBLIOGRAPHY_RE = re.compile(
    r"\\bibliography\{[^{}]*\}|\\printbibliography(?:\[[^\]]*\])?|\\begin\{thebibliography\}")
TEXORPDFSTRING_RE = re.compile(r"\\texorpdfstring\{(?:[^{}]|\{[^{}]*\})*\}\{([^{}]*)\}")
# \newcommand{\name}{...}, \newcommand\name{...}, \providecommand..., \def\name{...}; no arguments.
MACRO_DEFINITION_RE = re.compile(
    r"\\(?:(?:re)?newcommand|providecommand|DeclareRobustCommand)\*?\s*(?:\{\s*\\([A-Za-z]+)\s*\}|\\([A-Za-z]+))\s*\{"
    r"|\\def\s*\\([A-Za-z]+)\s*\{")
# \let\gev=\GeV: an alias of a macro defined elsewhere.
LET_RE = re.compile(r"\\let\s*\\([A-Za-z]+)\s*=?\s*\\([A-Za-z]+)(?![A-Za-z])")
# The opening of any definition, with or without arguments, up to the brace of its body.
DEFINITION_START_RE = re.compile(
    r"\\(?:(?:re)?newcommand|providecommand|DeclareRobustCommand)\*?\s*(?:\{\s*\\[A-Za-z@]+\s*\}|\\[A-Za-z@]+)"
    r"\s*(?:\[[^\]]*\]\s*){0,2}\{"
    r"|\\[egx]?def\s*\\[A-Za-z@]+[^{\\\n]*\{")
# A macro of one argument that only starts a section: \def\head#1{\section{#1}}.
SECTION_MACRO_RE = re.compile(
    r"(?:\\def\s*\\([A-Za-z]+)\s*#1"
    r"|\\(?:re)?newcommand\*?\s*(?:\{\s*\\([A-Za-z]+)\s*\}|\\([A-Za-z]+))\s*\[1\])"
    r"\s*\{\s*\\(section|subsection|subsubsection)\*?\s*\{\s*#1\s*\}\s*\}")
# Header lines a document typesets nowhere in its text: version-control stamps, PDF metadata
# and hyphenation exceptions.
HEADER_NOISE_RE = re.compile(r"\\RCS\s*\$[^$\n]*\$|\\(?:hypersetup|hyphenation)\s*\{")
# The class and packages a document (or a package) loads: \usepackage[opts]{a,b}.
PACKAGE_RE = re.compile(r"\\(?:documentclass|usepackage|RequirePackage|LoadClass)\s*(?:\[[^\]]*\])?\s*\{([^{}]+)\}")
# Spacing with a length: \hspace{-.08em}, \kern -0.1em (Ge\kern -0.1em V is "GeV": TeX
# takes the space after a length as part of it), and \xspace, whose space before a word
# macro expansion already adds.
SPACING_RE = re.compile(
    r"\\[hv]space\*?\s*\{[^{}]*\}|\\(?:kern|mkern|hskip|mskip)\s*-?\s*(?:\d+\.?\d*|\.\d+)\s*(?:em|ex|pt|mu|cm|mm|bp) ?"
    r"|\\xspace(?![A-Za-z])")
# Package bodies that do layout or TeX programming (\@startsection, \ifthenelse, \protect\old...)
# rather than typeset words: packages redefine \section, \maketitle, \today with them.
INTERNAL_RE = re.compile(
    r"\\[A-Za-z]*@|\\(?:if[A-Za-z]*|fi|else|csname|expandafter|protect|relax|setlength|addtolength"
    r"|setcounter|vskip|par|newpage|clearpage|thispagestyle|pagestyle|def|let|global)(?![A-Za-z])")
# siunitx prefixes and units, used by unit macros such as \GeV{\text{G\electronvolt}}.
SI_UNITS = {
    "tera": "T", "giga": "G", "mega": "M", "kilo": "k", "milli": "m", "micro": "μ", "nano": "n",
    "pico": "p", "femto": "f", "atto": "a", "electronvolt": "eV", "barn": "b", "tesla": "T"}
MACRO_USE_RE = re.compile(r"\\([A-Za-z]+)(?![A-Za-z])(?:\{\})?")
INPUT_RE = re.compile(r"\\(?:input|include)\{([^{}]+)\}")

# Every TeX symbol name matplotlib's mathtext knows (Greek letters, operators, relations, arrows,
# accents, ...) and its Unicode character. The module is private: test_parsing checks it.
_TEX_UNICODE = {name: chr(code) for name, code in _mathtext_data.tex2uni.items()}
TEX_SYMBOLS = {name: char for name, char in _TEX_UNICODE.items() if not unicodedata.combining(char)}
# Accents are combining characters: the table's own (\hat, \bar, \vec, \c, ...) plus the text
# accents TeX writes with a punctuation character (\'e, \"o, \^a, ...) and \u, \v, \r, \b.
ACCENTS = {name: char for name, char in _TEX_UNICODE.items() if unicodedata.combining(char)} | {
    "'": "\u0301", "`": "\u0300", "^": "\u0302", '"': "\u0308", "~": "\u0303", "=": "\u0304",
    ".": "\u0307", "u": "\u0306", "v": "\u030c", "r": "\u030a", "b": "\u0331"}
ACCENT_RE = re.compile(r"\\(['`^\"~=.]|[A-Za-z]+(?![A-Za-z]))\s*(?:\{([^{}]*)\}|([^\s{}\\]))")
# Function names TeX typesets as words (\log, \exp, \max, ...): the name is the text.
OPERATOR_NAMES = {
    "arccos", "arcsin", "arctan", "arg", "cos", "cosh", "cot", "coth", "csc", "deg", "det", "dim",
    "exp", "gcd", "hom", "inf", "ker", "lg", "lim", "liminf", "limsup", "ln", "log", "max", "min",
    "Pr", "sec", "sin", "sinh", "sup", "tan", "tanh"}
# Characters TeX escapes with a backslash; braces and $ are held aside until markup is removed.
ESCAPED = {"{": "\ue000", "}": "\ue001", "$": "\ue002", "%": "%", "&": "&", "#": "#", "_": "_"}
# A display equation never spans a blank line (LaTeX rejects a paragraph break inside one);
# bodies are matched line by line so a false opening cannot swallow the rest of the document.
DISPLAY_BODY = r"(?:[^\n]|\n(?![ \t]*\n))*?"
EQUATION_RE = re.compile(
    rf"\\begin\{{(?P<env>equation\*?|align\*?|gather\*?)\}}(?P<env_body>{DISPLAY_BODY})\\end\{{(?P=env)\}}"
    # '\\[1mm]' is a line break with spacing, not the opening of '\[ ... \]'.
    rf"|(?<!\\)\\\[(?P<bracket_body>{DISPLAY_BODY})\\\]"
    # A $$ display holds no '$' and no blank line, so adjacent inline maths ($a$$b$) are not one.
    r"|\$\$(?P<dollar_body>(?:[^$\n]|\n(?![ \t]*\n))*?)\$\$",
    re.S,
)


class SourceError(RuntimeError):
    """The arXiv e-print is missing or is not a usable LaTeX source."""


# arXiv identifiers and metadata

def normalize_arxiv_id(value: str) -> str:
    """Accept '2301.00001v2', 'arXiv:2301.00001v2' or an abs/pdf URL."""
    cleaned = value.strip().removeprefix("arXiv:").removeprefix("arxiv:")
    for marker in ("/abs/", "/pdf/"):
        if marker in cleaned:
            cleaned = cleaned.rsplit(marker, maxsplit=1)[-1]
    cleaned = cleaned.removesuffix(".pdf").strip("/")
    if not cleaned:
        raise ValueError(f"empty arXiv id: {value!r}")
    return cleaned


def paper_id_for(arxiv_id: str) -> str:
    """Filesystem-safe paper id, e.g. '1705.02355v2' -> '1705_02355v2'."""
    return re.sub(r"[^a-z0-9]+", "_", normalize_arxiv_id(arxiv_id).lower()).strip("_")


def read_id_list(path: Path) -> list[str]:
    """One arXiv id per line; '#' starts a comment; duplicates are dropped."""
    ids = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            ids.append(normalize_arxiv_id(line))
    if not ids:
        raise ValueError(f"no arXiv ids in {path}")
    return list(dict.fromkeys(ids))


def arxiv_get(url: str, **kwargs: Any) -> requests.Response:
    """GET from arXiv at the rate it asks for.

    A 429/503 is a transient rate limit, not a property of the paper, so it is
    retried after Retry-After (or a growing wait) instead of failing the paper.
    """
    global _last_request
    for attempt in range(1, ARXIV_MAX_ATTEMPTS + 1):
        time.sleep(max(0.0, _last_request + ARXIV_REQUEST_INTERVAL_SECONDS - time.monotonic()))
        _last_request = time.monotonic()
        response = requests.get(url, **kwargs)
        if response.status_code not in ARXIV_RETRY_STATUSES or attempt == ARXIV_MAX_ATTEMPTS:
            return response
        retry_after = response.headers.get("Retry-After", "")
        time.sleep(float(retry_after) if retry_after.isdigit() else 10.0 * attempt)
    raise AssertionError("unreachable")


def fetch_metadata(arxiv_id: str, *, timeout_seconds: int) -> dict[str, Any]:
    response = arxiv_get(
        ARXIV_API_URL, params={"id_list": arxiv_id, "max_results": 1}, timeout=timeout_seconds
    )
    response.raise_for_status()
    entry = ET.fromstring(response.text).find("atom:entry", ATOM)
    if entry is None:
        raise SourceError(f"arXiv API returned no entry for {arxiv_id}")

    def text(tag: str) -> str:
        return " ".join((entry.findtext(f"atom:{tag}", default="", namespaces=ATOM)).split())

    title = text("title")
    if not title:
        raise SourceError(f"arXiv entry for {arxiv_id} has no title")
    return {
        "title": title,
        "abstract": text("summary"),
        "authors": [
            " ".join(author.findtext("atom:name", default="", namespaces=ATOM).split())
            for author in entry.findall("atom:author", ATOM)
        ],
        "categories": [c.attrib.get("term", "") for c in entry.findall("atom:category", ATOM)],
        "published": text("published"),
        "url": f"https://arxiv.org/abs/{arxiv_id}",
    }


# Source download

def download_source(arxiv_id: str, source_dir: Path, *, timeout_seconds: int) -> Path:
    """Download the e-print and return the directory that holds the .tex files."""
    response = arxiv_get(
        ARXIV_EPRINT_URL.format(arxiv_id=arxiv_id),
        timeout=timeout_seconds,
        headers={"User-Agent": USER_AGENT},
    )
    if response.status_code >= 400:
        raise SourceError(f"arXiv e-print returned HTTP {response.status_code}")
    source_dir.mkdir(parents=True)
    (source_dir / "eprint.bin").write_bytes(response.content)
    return unpack_source(response.content, source_dir)


def unpack_source(data: bytes, source_dir: Path) -> Path:
    """An e-print is a (gzipped) tar archive, a gzipped single .tex, or a PDF."""
    extracted = source_dir / "extracted"
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as archive:
            _safe_extract(archive, extracted)
        if any(extracted.rglob("*.tex")):
            return extracted
    except tarfile.TarError:
        pass
    try:
        data = gzip.decompress(data)
    except OSError:
        pass
    if data.lstrip().startswith(b"%PDF"):
        raise SourceError("e-print is a PDF; only LaTeX sources are supported")
    for encoding in ("utf-8", "latin-1"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if "\\documentclass" in text or "\\begin{document}" in text:
        (source_dir / "source.tex").write_text(text, encoding="utf-8")
        return source_dir
    raise SourceError("e-print is not a readable LaTeX source")


def _safe_extract(archive: tarfile.TarFile, destination: Path) -> None:
    """Extract regular files only, refusing paths that escape the destination."""
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    for member in archive.getmembers():
        target = destination / member.name
        if not target.resolve().is_relative_to(root):
            raise SourceError(f"unsafe path in archive: {member.name}")
        if member.isdir():
            target.mkdir(parents=True, exist_ok=True)
        elif member.isfile():
            source = archive.extractfile(member)
            if source is not None:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.read())


# LaTeX parsing

def select_main_tex_file(source_dir: Path) -> Path | None:
    """Prefer files with \\documentclass and \\begin{document}, then common names, then size.

    The size of a standalone document is measured with its \\input files inlined: a master
    file that only inputs its chapters is small on disk but is the largest document.
    """
    def score(path: Path) -> tuple[bool, bool, int, str]:
        # Commented-out preambles (e.g. ATLAS author lists) must not look like a main file.
        text = strip_latex_comments(path.read_text(encoding="utf-8", errors="ignore"))
        standalone = "\\documentclass" in text
        if standalone:
            text = strip_latex_comments(flatten_latex_file(path, Path(source_dir)))
        size = len(text) + (25_000 if path.stem.lower() in {"main", "paper", "ms", "article"} else 0)
        return standalone, "\\begin{document}" in text, size, str(path)

    tex_files = [path for path in Path(source_dir).rglob("*.tex") if path.is_file()]
    return max(tex_files, key=score) if tex_files else None


def flatten_latex_file(main_tex: Path, root_dir: Path) -> str:
    """Inline \\input{} and \\include{} recursively; each file is inlined once."""
    seen: set[Path] = set()

    def resolve(name: str) -> Path | None:
        name = name.strip()
        for candidate in (root_dir / name, root_dir / f"{name}.tex"):
            if candidate.is_file():
                return candidate
        return None

    def flatten(path: Path) -> str:
        if path.resolve() in seen:
            return ""
        seen.add(path.resolve())

        def replace(match: re.Match[str]) -> str:
            included = resolve(match.group(1))
            if included is None:
                return f"\n% unresolved input: {match.group(1)}\n"
            return "\n" + flatten(included) + "\n"

        return INPUT_RE.sub(replace, path.read_text(encoding="utf-8", errors="ignore"))

    return flatten(main_tex)


def strip_latex_comments(text: str) -> str:
    """Drop everything after an unescaped '%' on each line.

    A line holding only a comment is dropped whole: '%' also eats the end of line, so
    in LaTeX it is no blank line (which would end a display equation for EQUATION_RE).
    """
    return "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in text.splitlines()
                     if not re.match(r"[ \t]*(?<!\\)%", line))


def _fraction_part(text: str) -> str:
    return text if re.fullmatch(r"[\w.]*", text) else f"({text})"


def _rewrite_fractions_and_roots(text: str) -> str:
    """\\frac{a}{b} -> a/b and \\sqrt{x} -> √x, keeping the grouping of composite parts."""
    for _ in range(200):  # each pass rewrites one command; nested ones come out on later passes
        if match := re.search(r"\\[dt]?frac\s*\{", text):
            numerator = braced(text, match.end())
            rest = re.match(r"\s*\{", text[numerator[1]:]) if numerator else None
            denominator = braced(text, numerator[1] + rest.end()) if rest else None
            if not denominator:
                text = text[:match.start()] + text[match.end() - 1:]
                continue
            replacement = f"{_fraction_part(numerator[0].strip())}/{_fraction_part(denominator[0].strip())}"
            text = text[:match.start()] + replacement + text[denominator[1]:]
        elif match := re.search(r"\\sqrt\s*(?:\[[^\]]*\])?\s*\{", text):
            radicand = braced(text, match.end())
            end = radicand[1] if radicand else match.end()
            text = text[:match.start()] + "√" + _fraction_part((radicand[0] if radicand else "").strip()) + text[end:]
        else:
            break
    return text


def _accent(match: re.Match[str]) -> str:
    if match.group(1) not in ACCENTS:
        return match.group(0)
    base = match.group(2) if match.group(2) is not None else match.group(3)
    return unicodedata.normalize("NFC", base[:1] + ACCENTS[match.group(1)] + base[1:]) if base else ""


def _symbol(match: re.Match[str]) -> str:
    name = match.group(1)
    if name in OPERATOR_NAMES:
        return name
    # upgreek's upright letters (\upgamma) are the Greek letters.
    upright = TEX_SYMBOLS.get(name[2:]) if name.startswith("up") else None
    return TEX_SYMBOLS.get(name) or SI_UNITS.get(name) or upright or match.group(0)


def clean_latex_text(text: str, macros: dict[str, str] | None = None) -> str:
    """Reduce LaTeX markup to plain text; citations/references become [REF].

    Symbols become their Unicode characters (\\eta -> η, \\pm -> ±, \\to -> →, \\'e -> é),
    fractions and roots stay readable, and the author's macros without arguments are expanded.
    Any other command is dropped and its arguments kept as text.
    """
    def expand(match: re.Match[str]) -> str:
        # Spaces only where a word would run on: "125\GeV," is "125 GeV,", "G\electronvolt" is "GeV".
        before = match.string[match.start() - 1:match.start()]
        after = match.string[match.end():match.end() + 1]
        return f"{'' if before.isalpha() else ' '}{macros[match.group(1)]}{' ' if after.isalnum() else ''}"

    for _ in range(3):  # a macro may use another macro
        if not macros:
            break
        text = MACRO_USE_RE.sub(lambda m: expand(m) if m.group(1) in macros else m.group(0), text)
    text = SPACING_RE.sub("", text)
    # Text and roman commands change the font, not the spacing: G\text{eV} is "GeV", and a
    # sub- or superscript keeps its grouping (fb^\text{$-$1} -> fb^(-1), p_\mathrm{T} -> p_T).
    text = re.sub(r"\\(?:text|textrm|textup|mathrm|mbox|ensuremath)\s*\{", "{", text)
    text = re.sub(r"\\([{}$%&#_])", lambda m: ESCAPED[m.group(1)], text)
    text = re.sub(r"\\begin\{document\}|\\end\{document\}", " ", text)
    text = re.sub(r"\\(title|author|date)\{[^{}]*\}", " ", text)
    text = re.sub(r"\\maketitle", " ", text)
    text = re.sub(r"\\label\{[^{}]*\}", " ", text)
    text = re.sub(r"\\(?:cite[a-zA-Z]*|ref|eqref|autoref|cref|Cref)\*?(?:\[[^\]]*\])*\{[^{}]*\}", " [REF] ", text)
    text = re.sub(r"\\\\(?:\[[^\]]*\])?|\\[,;: \n]", " ", text)  # line breaks and spacing
    text = re.sub(r"\\!|\\[()]", "", text)  # negative space, inline-maths delimiters
    text = _rewrite_fractions_and_roots(text)
    text = re.sub(r"\\([A-Za-z]+)(?![A-Za-z])", _symbol, text)
    text = ACCENT_RE.sub(_accent, text)
    text = re.sub(r"\$(.*?)\$", r"\1", text, flags=re.S)
    text = re.sub(r"\\begin\{[^{}]+\}|\\end\{[^{}]+\}", " ", text)
    text = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", text)
    # Sub- and superscripts keep their grouping: 10^{-4} -> 10^(-4), E_{\rm inc} -> E_inc.
    text = re.sub(r"([_^])\{([^{}]*)\}", lambda m: m.group(1) + _fraction_part(m.group(2).strip()), text)
    text = text.replace("~", " ").replace("---", "—").replace("--", "–").replace("``", "“").replace("''", "”")
    text = re.sub(r"[{}]", "", text)  # braces only group in TeX
    text = text.replace(ESCAPED["{"], "{").replace(ESCAPED["}"], "}").replace(ESCAPED["$"], "$")
    return re.sub(r"\s+", " ", text).strip()


def extract_equations(text: str, macros: dict[str, str] | None = None) -> tuple[str, list[dict[str, Any]]]:
    """Replace display equations with [EQUATION_nnn] placeholders."""
    equations: list[dict[str, Any]] = []

    def replace(match: re.Match[str]) -> str:
        number = len(equations) + 1
        body = match.group("env_body") or match.group("bracket_body") or match.group("dollar_body") or ""
        start, end = match.span()
        equations.append({
            "equation_id": f"eq_{number:03d}",
            "placeholder": f"[EQUATION_{number:03d}]",
            "section_id": None,
            "raw_latex": match.group(0).strip() or body.strip(),
            "context_before": clean_latex_text(text[max(0, start - 300):start], macros)[-300:],
            "context_after": clean_latex_text(text[end:end + 300], macros)[:300],
        })
        return f" [EQUATION_{number:03d}] "

    return EQUATION_RE.sub(replace, text), equations


def braced(text: str, position: int) -> tuple[str, int] | None:
    """Content of the brace group opening just before ``position``, and the index after it."""
    depth, start = 1, position
    while position < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[position], 0)
        position += 1
    return (text[start:position - 1], position) if depth == 0 else None


def simple_macros(text: str) -> dict[str, str]:
    """Macros defined without arguments, e.g. \\newcommand\\cf{\\textsc{CaloFlow}}.

    Shortcuts for environments (\\begin, \\end) are left out: they are markup, not words.
    A body that tests for maths mode keeps its text branch: unit macros of older
    packages read \\def\\GeV{\\ifmmode ... \\else \\textrm{Ge\\kern -0.1em V}\\fi}.
    """
    macros = {}
    for match in MACRO_DEFINITION_RE.finditer(text):
        group = braced(text, match.end())
        name = match.group(1) or match.group(2) or match.group(3)
        if group and "\\begin" not in group[0] and "\\end" not in group[0]:
            body = re.sub(r"\\ifmmode(?![A-Za-z]).*?\\else(?![A-Za-z])(.*?)\\fi(?![A-Za-z])", r"\1", group[0], flags=re.S)
            macros.setdefault(name, body)
    for match in LET_RE.finditer(text):
        if match.group(2) in macros:
            macros.setdefault(match.group(1), macros[match.group(2)])
    return macros


def package_macros(package_tex: str) -> dict[str, str]:
    """Macros of the local packages that typeset words or symbols.

    Packages also redefine LaTeX itself (\\section, \\maketitle, \\today) with internal
    commands, and symbols through fonts the cleaner does not know (\\def\\eta{\\ensuremath{\\etaa}}):
    those are left to clean_latex_text.
    """
    return {name: body for name, body in simple_macros(package_tex).items()
            if name not in TEX_SYMBOLS and name not in ACCENTS and name not in OPERATOR_NAMES
            and not INTERNAL_RE.search(body)}


def local_packages(text: str, source_root: Path) -> tuple[str, list[str]]:
    """Text and names of the class and packages the document loads from its own source.

    Collaboration classes ship their units and particle names in local packages
    (cms-tdr loads ptdr-definitions with \\GeV, \\fbinv, ...), which \\input does not reach.
    A path prefix such as {\\ATLASLATEXPATH atlasdoc} or {latex/atlasdoc} names the same file.
    """
    files: dict[str, Path] = {}
    for path in sorted(Path(source_root).rglob("*")):
        if path.suffix in {".sty", ".cls"} and path.is_file():
            files.setdefault(path.stem, path)
    names: list[str] = []
    texts: list[str] = []

    def load(source: str) -> None:
        for match in PACKAGE_RE.finditer(strip_latex_comments(source)):
            for item in match.group(1).split(","):
                name = re.sub(r"\\[A-Za-z@]+", "", item).strip().rsplit("/", 1)[-1]
                if name in files and name not in names:
                    names.append(name)
                    package = files[name].read_text(encoding="utf-8", errors="ignore")
                    texts.append(strip_latex_comments(package))
                    load(package)

    load(text)
    return "\n".join(texts), names


def strip_definitions(text: str) -> str:
    """Remove macro definitions and header noise, which typeset no text where they stand.

    Collaboration papers define macros after \\begin{document}; their bodies would
    otherwise reach the text once next to their expansions.
    """
    for pattern in (DEFINITION_START_RE, HEADER_NOISE_RE):
        pieces, position = [], 0
        for match in pattern.finditer(text):
            if match.start() < position:
                continue
            group = braced(text, match.end()) if match.group(0).endswith("{") else None
            pieces.append(text[position:match.start()])
            position = group[1] if group else match.end()
        text = "".join(pieces) + text[position:]
    return LET_RE.sub(" ", text)


def section_macros(text: str) -> dict[str, str]:
    """Macros of one argument whose body is only a sectioning command: name -> command."""
    return {match.group(1) or match.group(2) or match.group(3): match.group(4)
            for match in SECTION_MACRO_RE.finditer(text)}


def clean_heading(heading: str, macros: dict[str, str]) -> str:
    """Plain-text heading: the PDF string of \\texorpdfstring, macros expanded, no footnotes."""
    while (match := re.search(r"\\footnote\s*\{", heading)) and (group := braced(heading, match.end())):
        heading = heading[:match.start()] + heading[group[1]:]
    return clean_latex_text(TEXORPDFSTRING_RE.sub(r"\1", heading), macros)


def find_section_commands(text: str, aliases: dict[str, str] | None = None) -> list[tuple[str, str, int, int]]:
    """(command, heading, start, end) of each sectioning command.

    Headings are matched by brace depth because they often hold nested braces
    (\\label{...}, \\texorpdfstring{...}{...}). ``aliases`` maps the author's section
    macros (see section_macros) to the command they stand for.
    """
    aliases = aliases or {}
    names = sorted({*SECTION_LEVELS, *aliases}, key=len, reverse=True)
    start_re = re.compile(rf"\\({'|'.join(names)})(?![A-Za-z])\*?\s*\{{")
    found = []
    for match in start_re.finditer(text):
        if group := braced(text, match.end()):
            found.append((aliases.get(match.group(1), match.group(1)), group[0], match.start(), group[1]))
    # The bibliography opens back matter (references, collaboration author lists) even without
    # its own heading, so it starts a "References" section that --exclude-backmatter drops.
    for match in BIBLIOGRAPHY_RE.finditer(text):
        found.append(("section", "References", match.start(), match.end()))
    return sorted(found, key=lambda command: command[2])


def header_end(text: str, limit: int) -> int:
    """End of the title block before ``limit``: \\maketitle, or the abstract when it follows it."""
    head = text[:limit]
    ends = []
    if match := re.search(r"\\maketitle(?![A-Za-z])", head):
        ends.append(match.end())
    if match := re.search(r"\\end\{abstract\}", head):
        ends.append(match.end())
    elif (match := re.search(r"\\abstract\s*\{", head)) and (group := braced(head, match.end())):
        ends.append(group[1])
    return max(ends, default=0)


def extract_sections(text: str, macros: dict[str, str] | None = None,
                     aliases: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """Split the document body at \\section, \\subsection and \\subsubsection.

    ``macros`` and ``aliases`` default to the definitions found in ``text``.
    """
    macros = simple_macros(text) if macros is None else macros
    aliases = section_macros(text) if aliases is None else aliases
    begin = text.find("\\begin{document}")
    if begin != -1:
        text = text[begin + len("\\begin{document}"):]
    end = text.find("\\end{document}")
    if end != -1:
        text = text[:end]
    text = strip_definitions(text)

    matches = find_section_commands(text, aliases)
    if not matches:
        plain = clean_latex_text(text, macros)
        return [{"section_id": "sec_001", "level": 1, "heading": "Full text", "text": plain}] if plain else []
    sections = []
    # Text before the first sectioning command: the title block and abstract, then the
    # body of a letter, which has no headings until its acknowledgements or references.
    split = header_end(text, matches[0][2])
    front = clean_latex_text(text[:split], macros)
    body = clean_latex_text(text[split:matches[0][2]], macros)
    if not front:  # no title block before the body: all of it is front matter, as without a split
        front, body = body, ""
    for heading, plain in (("Front matter", front), ("Main text", body)):
        if plain:
            sections.append({"section_id": f"sec_{len(sections) + 1:03d}", "level": 1, "heading": heading, "text": plain})
    for position, (command, heading, _, end) in enumerate(matches):
        index = len(sections) + 1
        next_start = matches[position + 1][2] if position + 1 < len(matches) else len(text)
        sections.append({
            "section_id": f"sec_{index:03d}",
            "level": SECTION_LEVELS[command],
            "heading": clean_heading(heading, macros) or f"Section {index}",
            "text": clean_latex_text(text[end:next_start], macros),
        })
    return sections


def parse_latex(flat_tex: str, package_tex: str = "") -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Return sections, equations (linked to their section) and warnings.

    ``package_tex`` holds the local packages the document loads (see local_packages):
    their macros are expanded too, and the document's own definitions win.
    """
    text = strip_latex_comments(flat_tex)
    macros = package_macros(package_tex) | simple_macros(text)
    aliases = section_macros(text)
    with_placeholders, equations = extract_equations(strip_definitions(text), macros)
    sections = extract_sections(with_placeholders, macros, aliases)
    for equation in equations:
        placeholder = equation.pop("placeholder")
        equation["section_id"] = next(
            (s["section_id"] for s in sections if placeholder in s["text"]), None
        )
    warnings = []
    if not sections:
        warnings.append("no sections extracted")
    if not equations:
        warnings.append("no display equations extracted")
    return sections, equations, warnings


# Step entry point

def parse_paper(arxiv_id: str, paper_dir: Path, *, timeout_seconds: int) -> dict[str, Any]:
    """Download and parse one paper; failures are recorded in the record, not raised."""
    paper: dict[str, Any] = {
        "paper_id": paper_id_for(arxiv_id), "arxiv_id": arxiv_id, "title": "",
        "status": "failed", "sections_count": 0, "equations_count": 0,
        "errors": [], "warnings": [],
    }
    sections: list[dict[str, Any]] = []
    equations: list[dict[str, Any]] = []
    paper_dir.mkdir(parents=True)
    try:
        paper.update(fetch_metadata(arxiv_id, timeout_seconds=timeout_seconds))
        source_root = download_source(arxiv_id, paper_dir / "source", timeout_seconds=timeout_seconds)
        main_tex = select_main_tex_file(source_root)
        if main_tex is None:
            raise SourceError("no .tex file in the e-print")
        flat_tex = flatten_latex_file(main_tex, source_root)
        (paper_dir / "flat.tex").write_text(flat_tex, encoding="utf-8")
        package_tex, paper["local_packages"] = local_packages(flat_tex, source_root)
        sections, equations, paper["warnings"] = parse_latex(flat_tex, package_tex)
        if any(section["text"] for section in sections):
            paper["status"] = "partial" if paper["warnings"] else "success"
        else:
            paper["errors"].append("parsing produced no text")
    except (requests.RequestException, ET.ParseError, SourceError, OSError) as exc:
        paper["errors"].append(f"{type(exc).__name__}: {exc}")
    paper["sections_count"] = len(sections)
    paper["equations_count"] = len(equations)
    write_json(paper_dir / "sections.json", sections)
    write_json(paper_dir / "equations.json", equations)
    write_json(paper_dir / "paper.json", paper)
    return paper


def run_parsing(*, ids_file: Path, output_dir: Path, timeout_seconds: int) -> dict[str, Any]:
    ids = read_id_list(ids_file)
    output_dir = create_output_dir(output_dir)
    papers = []
    for index, arxiv_id in enumerate(ids, start=1):
        paper = parse_paper(arxiv_id, output_dir / "papers" / paper_id_for(arxiv_id),
                            timeout_seconds=timeout_seconds)
        print(f"[{index}/{len(ids)}] {arxiv_id}: {paper['status']}", flush=True)
        papers.append(paper)
    write_jsonl(output_dir / "papers.jsonl", papers)
    summary = {
        "papers": len(papers),
        "status_counts": dict(Counter(paper["status"] for paper in papers)),
        "sections": sum(paper["sections_count"] for paper in papers),
        "equations": sum(paper["equations_count"] for paper in papers),
        "failed": {paper["arxiv_id"]: paper["errors"] for paper in papers if paper["status"] == "failed"},
    }
    write_manifest(output_dir, step="parse", params={"timeout_seconds": timeout_seconds},
                   inputs={"ids_file": ids_file}, summary=summary)
    return summary
