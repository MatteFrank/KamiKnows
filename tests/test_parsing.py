import gzip
import io
import tarfile

import pytest

from kamiknows import parsing
from kamiknows.common import read_jsonl, read_manifest

LATEX = r"""\documentclass{article}
\begin{document}
\title{Ignored}
\section{Introduction}
We use a GAN \cite{goodfellow}. % a comment
\begin{equation} E = m c^2 \end{equation}
\subsection{Setup}
Cost is 5\% lower.
\section*{Acknowledgments}
Thanks.
\end{document}
"""


def test_parse_latex_sections_and_equations():
    sections, equations, warnings = parsing.parse_latex(LATEX)
    assert [(s["heading"], s["level"]) for s in sections] == [
        ("Introduction", 1), ("Setup", 2), ("Acknowledgments", 1)]
    assert "[REF]" in sections[0]["text"] and "comment" not in sections[0]["text"]
    assert "[EQUATION_001]" in sections[0]["text"]
    assert equations[0]["section_id"] == "sec_001" and "placeholder" not in equations[0]
    assert warnings == []


def test_section_headings_with_nested_braces():
    tex = (r"\begin{document}\section{Detector\label{sec:det}} A."
           r"\section{\texorpdfstring{$H\to\gamma\gamma$ channel}{H->gg channel}} B."
           r"\subsection*{Results} C.\end{document}")
    sections = parsing.extract_sections(tex)
    assert [(s["heading"], s["level"], s["text"]) for s in sections] == [
        ("Detector", 1, "A."), ("H->gg channel", 1, "B."), ("Results", 2, "C.")]


def test_section_headings_expand_simple_macros_and_drop_footnotes():
    tex = ("\\newcommand\\cf{\\textsc{CaloFlow}}\\def\\Wjets{W+jets}\\newcommand{\\ck}[1]{CK: #1}"
           "\\providecommand{\\beq}{\\begin{equation}}\\begin{document}"
           "\\section{\\cf} A.\\subsection{Sampling from \\cf} B.\\subsubsection{\\Wjets{} background} C."
           "\\section{Gluon fusion\\footnote{D.~de Florian, {M.} Grazzini}} D.\\section{\\beq x} E.\\end{document}")
    assert [s["heading"] for s in parsing.extract_sections(tex)] == [
        "CaloFlow", "Sampling from CaloFlow", "W+jets background", "Gluon fusion", "x"]


def test_tex_symbol_table_is_available():
    # The symbol table comes from a private matplotlib module: fail loudly if it changes.
    assert len(parsing.TEX_SYMBOLS) > 500
    assert {"eta": "η", "pm": "±", "to": "→", "times": "×"}.items() <= parsing.TEX_SYMBOLS.items()
    assert "hat" in parsing.ACCENTS and "hat" not in parsing.TEX_SYMBOLS


@pytest.mark.parametrize("latex,text", [
    (r"the short direction ($\eta$) of the first layer", "the short direction (η) of the first layer"),
    (r"$m_H = 125.09 \pm 0.24$~GeV in $H\to\gamma\gamma$", "m_H = 125.09 ± 0.24 GeV in H→γγ"),
    (r"$\sigma\sim 10\,\mathrm{fb}$, $\Delta\phi < \pi/2$, $\leq 3\times10^{-4}$", "σ∼ 10 fb, Δϕ < π/2, ≤ 3×10^(-4)"),
    (r"$E_{\rm inc}$ and $p_{T}$", "E_inc and p_T"),
    (r"Schr\"odinger, \'etude, \c{c}a, $\hat{x}$, \AA", "Schrödinger, étude, ça, x̂, Å"),
    (r"$\frac{1}{2}$, $\frac{a+b}{\sqrt{x}}$, $\log(x)$", "1/2, (a+b)/(√x), log(x)"),
    (r"5\%, \$3, \{a\}, 3--5 and \emph{a}\unknown{b}", "5%, $3, {a}, 3–5 and a b"),
])
def test_clean_latex_text_keeps_symbols(latex, text):
    assert parsing.clean_latex_text(latex) == text


def test_clean_latex_text_expands_the_authors_macros():
    macros = {"cf": r"\textsc{CaloFlow}", "Hgg": r"\ensuremath{H\to\gamma\gamma}"}
    assert parsing.clean_latex_text(r"\cf\ and the \Hgg{} channel", macros) == "CaloFlow and the H→γγ channel"


def test_local_class_and_packages_give_unit_macros(tmp_path):
    (tmp_path / "cms-tdr.cls").write_text(
        "\\usepackage{ptdr-definitions}\n\\def\\@maketitle{x}\n"
        "\\renewcommand{\\maketitle}{\\@maketitle\\thispagestyle{empty}}\n\\newcommand{\\cf}{Package}\n")
    (tmp_path / "ptdr-definitions.sty").write_text(
        "\\newcommand{\\GeV}{\\ensuremath{\\,\\text{Ge\\hspace{-.08em}V}}\\xspace}\n"
        "\\newcommand{\\TeV}{\\ensuremath{\\,\\text{Te\\hspace{-.08em}V}}\\xspace}\n"
        "\\newcommand{\\fbinv} {\\mbox{\\ensuremath{\\,\\text{fb}^\\text{$-$1}}}\\xspace}\n"
        "\\def\\eta{\\ensuremath{\\etaa}}\n")
    (tmp_path / "unused.sty").write_text("\\newcommand{\\GeV}{WRONG}\n")
    flat = ("\\documentclass[cmspaper]{cms-tdr}\n\\newcommand{\\cf}{Document}\n\\begin{document}\\maketitle"
            "\\section{Results} A mass near 125\\GeV. An integrated luminosity of 17.3\\fbinv, "
            "collected at 8\\TeV with \\cf, $|\\eta|<2.5$.\\end{document}")
    package_tex, packages = parsing.local_packages(flat, tmp_path)
    sections, _, _ = parsing.parse_latex(flat, package_tex)
    assert packages == ["cms-tdr", "ptdr-definitions"]
    assert [(s["heading"], s["text"]) for s in sections] == [(
        "Results", "A mass near 125 GeV. An integrated luminosity of 17.3 fb^(-1), "
                   "collected at 8 TeV with Document, |η|<2.5.")]


def test_local_packages_named_with_a_path_prefix(tmp_path):
    (tmp_path / "latex").mkdir()
    (tmp_path / "latex" / "atlasdoc.cls").write_text("\\RequirePackage{\\APHY@atlasdir atlasunit}\n")
    (tmp_path / "atlasunit.sty").write_text(
        "\\newcommand*{\\electronvolt}{\\text{e\\kern-0.1em V}}\n"
        "\\newcommand*{\\GeV}{\\ensuremath{\\text{G\\electronvolt}}}\n")
    package_tex, packages = parsing.local_packages("\\documentclass[PAPER]{\\ATLASLATEXPATH atlasdoc}", tmp_path)
    assert packages == ["atlasdoc", "atlasunit"]
    assert parsing.clean_latex_text("125~\\GeV", parsing.package_macros(package_tex)) == "125 GeV"


def test_unit_macros_read_as_plain_units():
    macros = parsing.simple_macros(
        "\\def\\GeV{\\ifmmode {\\mathrm{\\ Ge\\kern -0.1em V}}\\else \\textrm{Ge\\kern -0.1em V}\\fi}"
        "\\let\\gev=\\GeV")
    text = r"125~\GeV, $p_\mathrm{T} > 20$~\gev\ cut, 13\,\giga\electronvolt, \upgamma"
    assert parsing.clean_latex_text(text, macros) == "125 GeV, p_T > 20 GeV cut, 13 GeV, γ"


def test_definitions_and_header_noise_in_the_body_are_dropped():
    tex = ("\\begin{document}\\RCS$Revision: 164557 $\n\\RCS$HeadURL: svn+ssh://svn.cern.ch/x.tex $\n"
           "\\hyphenation{had-ron-i-za-tion}\n\\newcommand{\\ifb}{\\ensuremath{\\mathrm{fb^{-1}}}}\n"
           "\\newcommand{\\be}{\\begin{equation}}\n\\newcommand{\\ee}{\\end{equation}}\n"
           "\\newcommand{\\ck}[1]{CK: #1}\n\\abstract{We use 5\\ifb.}\n"
           "\\hypersetup{pdfauthor={CMS Collaboration},pdftitle={A title}}\n\\maketitle\n"
           "Body text.\\section*{Acknowledgments} Thanks.\\end{document}")
    sections, equations, _ = parsing.parse_latex(tex)
    assert [(s["section_id"], s["heading"], s["text"]) for s in sections] == [
        ("sec_001", "Front matter", "We use 5 fb^(-1)."), ("sec_002", "Main text", "Body text."),
        ("sec_003", "Acknowledgments", "Thanks.")]
    assert equations == []


def test_macros_that_only_start_a_section_are_headings():
    tex = ("\\def\\textbfx#1{\\section{#1}}\\newcommand{\\sub}[1]{\\subsection*{#1}}\\begin{document}"
           "\\begin{abstract}A.\\end{abstract}\\maketitle\\textbfx{Introduction} B.\\sub{Setup} C.\\end{document}")
    sections = parsing.extract_sections(tex)
    assert [(s["heading"], s["level"], s["text"]) for s in sections] == [
        ("Front matter", 1, "A."), ("Introduction", 1, "B."), ("Setup", 2, "C.")]


def test_text_before_first_section_is_front_matter():
    tex = r"\begin{document}We observe a new boson. \section*{Acknowledgments} Thanks.\end{document}"
    sections = parsing.extract_sections(tex)
    assert [(s["section_id"], s["heading"], s["text"]) for s in sections] == [
        ("sec_001", "Front matter", "We observe a new boson."), ("sec_002", "Acknowledgments", "Thanks.")]


def test_adjacent_inline_maths_are_not_a_display_equation():
    tex = ("\\begin{document}\\section{Signal} tails ($<$$10\\%$) of the peak.\n\n"
           "\\section{Background} A fit $$ b = 1 $$ here.\\end{document}")
    sections, equations, _ = parsing.parse_latex(tex)
    assert [s["heading"] for s in sections] == ["Signal", "Background"]
    assert [e["raw_latex"] for e in equations] == ["$$ b = 1 $$"]
    assert equations[0]["section_id"] == "sec_002"


def test_false_display_openings_do_not_swallow_sections():
    tex = ("\\begin{document}\\section{Title page} Copyright\\\\[1mm] CERN.\n\n"
           "\\providecommand{\\beq}{\\begin{equation}}\n\n"
           "\\section{Physics} A fit \\[ b = 1 \\] here.\n\n\\section{More} End \\begin{equation} x \\end{equation}"
           "\\end{document}")
    sections, equations, _ = parsing.parse_latex(tex)
    assert [s["heading"] for s in sections] == ["Title page", "Physics", "More"]
    assert [(e["raw_latex"], e["section_id"]) for e in equations] == [
        ("\\[ b = 1 \\]", "sec_002"), ("\\begin{equation} x \\end{equation}", "sec_003")]


def test_comment_lines_inside_a_display_equation_keep_it_whole():
    tex = ("\\begin{document}\\section{Model} The loss\n\\begin{equation}\n  V = a\n"
           "  % b + c\n  %\n  + d\n\\end{equation}\nis minimised.\\end{document}")
    sections, equations, _ = parsing.parse_latex(tex)
    assert len(equations) == 1 and "+ d" in equations[0]["raw_latex"]
    assert "% b" not in equations[0]["raw_latex"]
    assert sections[0]["text"] == "The loss [EQUATION_001] is minimised."


def test_bibliography_starts_references_section():
    tex = ("\\begin{document}\\section{Results} Text.\\printbibliography "
           "{\\Large The ATLAS Collaboration} G. Aad\\section{Appendix} More.\\end{document}")
    sections = parsing.extract_sections(tex)
    assert [(s["heading"], s["text"]) for s in sections] == [
        ("Results", "Text."), ("References", "The ATLAS Collaboration G. Aad"), ("Appendix", "More.")]


def test_main_tex_ignores_commented_preamble(tmp_path):
    (tmp_path / "authlist.tex").write_text(
        "%\\documentclass{article}\n%\\begin{document}\n" + "A. Author,\n" * 5000)
    (tmp_path / "higgs.tex").write_text(LATEX)
    assert parsing.select_main_tex_file(tmp_path).name == "higgs.tex"


def test_main_tex_is_master_that_inputs_chapters(tmp_path):
    (tmp_path / "report.tex").write_text(
        "\\documentclass{book}\\begin{document}\\input{chapter1}\\input{chapter2}\\end{document}")
    (tmp_path / "chapter1.tex").write_text("\\section{One} " + "text " * 4000)
    (tmp_path / "chapter2.tex").write_text("\\section{Two} " + "text " * 4000)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "note.tex").write_text(
        "\\documentclass{article}\\begin{document}" + "note " * 5000 + "\\end{document}")
    assert parsing.select_main_tex_file(tmp_path).name == "report.tex"


def test_flatten_inlines_inputs(tmp_path):
    (tmp_path / "main.tex").write_text("\\documentclass{article}\\input{body}")
    (tmp_path / "body.tex").write_text("BODY \\input{missing}")
    flat = parsing.flatten_latex_file(tmp_path / "main.tex", tmp_path)
    assert "BODY" in flat and "% unresolved input: missing" in flat


def test_unpack_tar_and_single_gzipped_tex(tmp_path):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        data = LATEX.encode()
        info = tarfile.TarInfo("paper/main.tex")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    root = parsing.unpack_source(buffer.getvalue(), tmp_path / "a")
    assert parsing.select_main_tex_file(root).name == "main.tex"

    (tmp_path / "b").mkdir()
    root = parsing.unpack_source(gzip.compress(LATEX.encode()), tmp_path / "b")
    assert (root / "source.tex").exists()

    (tmp_path / "c").mkdir()
    with pytest.raises(parsing.SourceError):
        parsing.unpack_source(b"%PDF-1.5 ...", tmp_path / "c")


def test_ids_and_paper_ids(tmp_path):
    ids = tmp_path / "ids.txt"
    ids.write_text("# corpus\narXiv:1705.02355v2\nhttps://arxiv.org/abs/2106.05285v3  # note\n1705.02355v2\n")
    assert parsing.read_id_list(ids) == ["1705.02355v2", "2106.05285v3"]
    assert parsing.paper_id_for("1705.02355v2") == "1705_02355v2"


def test_arxiv_get_waits_between_requests_and_retries_rate_limit(monkeypatch):
    class Response:
        def __init__(self, status_code, headers=None):
            self.status_code, self.headers = status_code, headers or {}

    responses = [Response(429, {"Retry-After": "7"}), Response(200)]
    sleeps = []
    monkeypatch.setattr(parsing.requests, "get", lambda url, **kwargs: responses.pop(0))
    monkeypatch.setattr(parsing.time, "sleep", sleeps.append)
    monkeypatch.setattr(parsing.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(parsing, "_last_request", 99.0)

    assert parsing.arxiv_get("https://arxiv.org/e-print/1").status_code == 200
    assert sleeps == [2.0, 7.0, 3.0]


def test_arxiv_get_returns_last_rate_limited_response(monkeypatch):
    class Response:
        status_code, headers = 503, {}

    monkeypatch.setattr(parsing.requests, "get", lambda url, **kwargs: Response())
    monkeypatch.setattr(parsing.time, "sleep", lambda seconds: None)
    assert parsing.arxiv_get("https://arxiv.org/e-print/1").status_code == 503


def test_run_parsing_records_failures(tmp_path, monkeypatch):
    def fake_download(arxiv_id, source_dir, *, timeout_seconds):
        if arxiv_id == "2222.00002v1":
            raise parsing.SourceError("e-print is a PDF")
        source_dir.mkdir(parents=True)
        (source_dir / "main.tex").write_text(LATEX)
        return source_dir

    monkeypatch.setattr(parsing, "fetch_metadata", lambda arxiv_id, timeout_seconds: {"title": f"T {arxiv_id}"})
    monkeypatch.setattr(parsing, "download_source", fake_download)
    ids = tmp_path / "ids.txt"
    ids.write_text("1111.00001v1\n2222.00002v1\n")
    summary = parsing.run_parsing(ids_file=ids, output_dir=tmp_path / "run", timeout_seconds=5)
    assert summary["status_counts"] == {"success": 1, "failed": 1}
    papers = read_jsonl(tmp_path / "run" / "papers.jsonl")
    assert papers[1]["errors"] == ["SourceError: e-print is a PDF"]
    assert read_manifest(tmp_path / "run", "parse")["summary"]["sections"] == 3
    with pytest.raises(FileExistsError):
        parsing.run_parsing(ids_file=ids, output_dir=tmp_path / "run", timeout_seconds=5)
