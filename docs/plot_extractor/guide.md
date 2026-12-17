# Plot extraction guide

Plot extraction turns the figures of the parsed papers into numerical evidence
that the normal text pipeline can retrieve and cite. The generator (Qwen,
Mistral) never looks at an image: each plot becomes a text chunk that
describes it (caption, axes, units, a few characteristic numbers) and links
its digitized values, and `generate.py --solver` computes the numbers a
question needs from those values with deterministic operations.

```text
parse ──> inventory ──> classify ──> calibrate ──> digitize ──> chunk --digitized-dir ──> retrieve ──> generate ──> review
                                        │              │
                                   review.html    digitization-review (source vs reconstruction)
```

All modes are subcommands of one CLI, `scripts/extract_plots.py`. Each mode
reads the previous run directory and writes a new one with a `manifest.json`,
like every other step. [The slides](KamiKnows_plot_extraction.pdf) walk through
the same chain with examples; [QA results](qa_results.md) reports what the
evaluation questions currently show.

## 1. Inventory

```bash
python scripts/extract_plots.py inventory \
  --parsed-dir outputs/parsed_fastcalo \
  --output-dir outputs/figures_fastcalo_inventory_v1
```

Reads `flat.tex` and the source tree of an existing parse run (nothing is
downloaded again). For every `figure` environment it records the caption, the
LaTeX label and each `\includegraphics` file, resolved against `\graphicspath`
and hashed with SHA-256. The older macros `\epsfig{file=...}`,
`\psfig{figure=...}`, `\epsfbox{...}` and `\epsffile{...}` are read as
`\includegraphics` (their `width`, `height`, `angle` keys become layout
options; `graphics_command` records the macro as written). Accepted files: PNG,
JPEG, PDF, EPS, PS, SVG.

EPS and PS files are converted to PDF with Ghostscript (`-dSAFER -dEPSCrop
-dAutoRotatePages=/None`) when they are classified, calibrated and digitized;
each step converts the same bytes, so all see the same page and coordinates.
A multi-page PDF is likewise reduced to the page LaTeX shows
(`\includegraphics[page=N]`, page 1 by default). The PDFs are cached by the
source SHA-256 in `converted/` inside the run directory; `source_conversion`
(Ghostscript version, both hashes) and `page_selection` (page, page count,
hashes) in the calibration report and in the digitized record say what was
read. The source file is never changed. Ghostscript writes closed four-line
paths, such as plot frames, as quadrilaterals: an upright one is read as a
rectangle, so its frame is found like any other.

- `figures.jsonl`: one record per figure, with its `source_assets`
  (`<paper>::figure::0001::asset::01`, path, format, hash, LaTeX layout options).
- `panels.jsonl`: `subfigure` panels, when the paper declares them.
- `diagnostics.jsonl`: unresolved files, skipped macros, conditionals.

One figure can have several assets (one file per panel) and one asset can
itself contain several panels: these counts differ. For the five fastcalo
papers: 58 figures, 224 asset references, 217 distinct files, all resolved.

## 2. Classify

```bash
sbatch scripts/run_ollama.slurm scripts/extract_plots.py classify \
  --classifier vision --model gemma4:31b --think off --describe-skipped \
  --inventory-dir outputs/figures_fastcalo_inventory_v1 \
  --parsed-dir outputs/parsed_fastcalo \
  --output-dir outputs/figures_fastcalo_classified_vision_v1
```

Decides what each asset is, so that calibration knows what to look for.

- `--classifier vision` (default) renders every asset to PNG and sends it,
  one asset per request, to a local Ollama vision model (Gemma 3 4B). The model
  returns a JSON prediction: role (`plot`, `diagram`, `legend`,
  `visual_comparison`), representation (`histogram_1d`, `histogram_2d`,
  `line_plot`, `scatter_plot`, `bar_chart`), single or multi-panel, and whether
  each axis shows numbers and units. It needs a GPU, hence the SLURM runner.
  Representation `mixed` with role `plot` means several quantitative encodings
  on the same axes (for example step histograms with point markers): it is
  calibrated like any plot whose axes the PDF establishes, and its digitized
  record carries the flag `multiple_representations_some_series_may_be_missing`,
  since series of a kind the backends do not read (point markers) are not
  extracted. Role `mixed` (a plot together with non-numeric parts) still goes to
  classification review.
- `--classifier text` uses caption and LaTeX keywords only (CPU, no model).
- `--describe-skipped` also asks for a short description of non-numerical
  assets (diagrams); descriptions are stored but not ingested as evidence.
- `--think on|off` asks a reasoning vision model (e.g. Gemma 4) to think, or
  not, before answering; omitted, the model default applies. The reasoning is
  stored in `thinking` next to each raw answer and counts against
  `--num-predict` (default 768), which a thinking run must raise; descriptions
  then get the same budget. `--timeout-seconds` (default 180) is per request.

The prompt is saved in the run (`prompt.txt`) and every raw answer in
`asset_predictions.jsonl`. Model predictions are hints for routing: they never
supply numbers and never veto what the PDF itself shows.

## 3. Calibrate

```bash
python scripts/extract_plots.py calibrate \
  --classified-dir outputs/figures_fastcalo_classified_vision_v1 \
  --inventory-dir outputs/figures_fastcalo_inventory_v1 \
  --parsed-dir outputs/parsed_fastcalo \
  --output-dir outputs/calibrations_fastcalo_auto_v1
```

Calibration finds, for each quantitative asset, the mapping from page
coordinates to physical values. It is fully automatic; `--figure-ids` and
`--asset-ids` restrict it to a subset.

1. **Source inspection.** The PDF content is inspected (not the extension):
   `vector` (paths and text), `hybrid` (vector axes around an embedded image,
   typical for heatmaps) or `raster` (a bitmap).
2. **Frames and ticks.** Plot frames are detected from vector rectangles; tick
   marks along each frame edge are matched to the nearest numeric text labels.
3. **Scale fit.** Tick positions and values are fitted with a linear and a
   log10 model; a fit is accepted only with at least three consistent labels.
   With two labels the labels decide: two powers of ten give a log axis; no
   power of ten, or a value <= 0, gives a linear axis if the ticks between
   them are evenly spaced; one power of ten needs log-spaced minor ticks. When
   no tick is found, a second attempt accepts zero-length ticks and longer ones
   (`tick_detection: relaxed`). An unreadable glyph (U+FFFD, U+FFFF) before a
   number is read as a minus only if the axis then grows in the usual
   direction. Multipliers such as
   `×10³` and units in brackets are recorded separately, and so is the axis
   title: the PDF text beside the axis that is neither a tick label nor a
   multiplier (e.g. `Jet p T [GeV]`). The title follows the data into each
   series (`axis_titles`) and the plot chunk ("X titled ... in GeV"); a title
   drawn as outlines has no PDF text and stays empty. A printed title does
   not always say what the axis is: when two axes share one ("Cell ID") or
   one has none, the plot chunk says that the paper text has to tell which
   quantity each axis measures.
   **Stacked panels.** A main plot with a ratio panel under it (or a column
   of a grid) prints the x numbers only under the bottom panel. Panels whose
   left and right sides agree within 3 pt and that are at most 25 pt apart
   form a column; the bottom panel's x axis is copied to a panel above it
   only when every labelled tick of the bottom panel has a tick at the same
   position (within 0.5 pt) on that panel, recorded as `shared_from_panel`.
   When the lower panels are shorter than the top one, the top panel has
   `panel_role: main` and each lower one `ratio`, `pull` or `significance`,
   read from its y title (`y_title_text`), or `lower_panel` when the title
   says nothing or is not PDF text. Every panel keeps its own y axis, and
   digitization reads each panel with its own axes; the role follows its
   series.
4. **Colour bar.** 2D maps also need a calibrated colour bar (the Z axis).
5. **OCR fallback.** When the PDF has no usable text (raster images, labels
   drawn as outlines), RapidOCR reads the labels; OCR proposals need the same
   consistent anchors and stay marked as unverified.

Outputs: `calibration_proposals.json` (the mappings digitization consumes),
`calibration_diagnostics.jsonl` (every asset with its status and reasons) and
`review.html`, with the detected labels and fits drawn on each asset. Assets
without a reliable mapping are not guessed: they get statuses such as
`needs_review_axes`, `needs_review_ocr` or `needs_review_classification`.
When the model sees no plot (role `diagram`, `image`, `legend` or
`visual_comparison`, or class `diagram`/`image` with no `plot` or `mixed`
role) and the PDF independently has no axis frame with ticks, the two agree
and the asset is `skipped_class` without review; a disagreement still goes to
review.
`calibration-review` re-renders the HTML of an existing run.

## 4. Digitize

```bash
python scripts/extract_plots.py digitize --backend auto \
  --classified-dir outputs/figures_fastcalo_classified_vision_v1 \
  --inventory-dir outputs/figures_fastcalo_inventory_v1 \
  --parsed-dir outputs/parsed_fastcalo \
  --calibration-file outputs/calibrations_fastcalo_auto_v1/calibration_proposals.json \
  --output-dir outputs/plots_fastcalo_auto_v1
```

Applies each calibration to the asset and extracts the values.

| Source | Backend | What is extracted |
|---|---|---|
| Vector curves and step histograms | `pymupdf` | PDF path coordinates mapped through the X/Y axes; step histograms keep their plateaus as displayed intervals |
| Hybrid 2D maps | `pymupdf` | colour blocks of the embedded image mapped through X/Y and the colour bar |
| Raster images | `raster` | coloured traces or constant-colour blocks from pixels, with OCR-based axes (prototype) |

`--backend auto` picks the backend from the calibration and falls back from
native geometry to pixels when the vector route is unsupported; a forced
backend never switches silently. `digitized_data.jsonl` holds one record per
asset with its series, units, axis scales, calibration, source hash and quality
flags. Failed or skipped assets stay as explicit records with a reason.

A multi-panel asset is digitized panel by panel, each with its own axes;
series are named `panel_<n>_...`. Panels that cannot be read are listed in
`panels_skipped` with the reason, and the record is flagged
`multipanel_some_panels_not_digitized`.

### Which vector paths are data

Calibration also chooses, among the vector paths of the figure, the ones that
are data series (`infer_series`); digitization reads exactly those paths. Axes,
ticks, legend boxes and legend samples are paths too, so the selection is
deliberately strict. A path is a **step histogram** when, read with
`step_profile`, it has only horizontal and vertical segments, never goes back in
x, and has at least two visible steps over at least a quarter of the frame
width. Otherwise an unfilled, connected path lying inside the frame is a
**line**. Each rule answers a way real plots are drawn:

- **Histograms in pieces.** Plotting libraries (matplotlib, ROOT) break a
  stroked histogram where bins are not drawn, typically empty bins on a log
  axis: the path drops to a baseline below the frame and restarts after the
  gap. The pieces of one path are read as one histogram, as long as no piece
  goes back in x. Requiring one connected polyline would drop most histograms
  with empty bins (all the `sum_pred` figures of arXiv:1805.00850).
- **Filled histograms.** A filled histogram is one polygon that runs along the
  steps and returns along a baseline. The way out is the histogram; the way back
  must be a single horizontal line at or below every step. A fill that returns
  at varying height is a band or an arbitrary shape and is refused: reading its
  lower edge as a histogram would invent values.
- **Bins below the frame.** A step drawn entirely below the frame is not
  displayed (an empty bin on a log axis has no finite height). Its interval is
  stored in `below_range_intervals`, without a value; the card and the solver
  say so. A step above the frame or across its sides is refused, because its
  height is clipped and unknown.
- **Two steps, a quarter of the width.** A legend box is a filled rectangle,
  which reads as a one-step histogram, and a legend sample is a short line. Both
  thresholds keep them out. The price: a real histogram narrower than a quarter
  of the frame is not selected (two narrow GAN outlines in Figure 3 of
  arXiv:1705.02355 are missing for this reason).
- **Fill and outline.** A histogram is often drawn twice, as a fill and as its
  outline. When two paths have the same visible steps they are one series and
  the outline is kept. Two paths of the same colour with different steps stay
  two series: in the CaloGAN figures the filled histogram is Geant4 and the
  outline of the same colour is the GAN.
- **Curves in pieces.** Old PostScript draws one curve as many one- or
  two-segment paths. Pieces of the same colour and width that meet end to end
  are joined; a junction of three or more stops the join. A curve drawn thick
  as parallel thin copies is kept once. A curve and its legend sample in one
  path are separated (`subpath`). Points within 0.5 pt of the frame count as
  inside it.

When the tick labels of a vector PDF are drawn as outlines rather than text,
the axes come from OCR, but the curves are still selected from the vector
paths. Reading them from pixels instead would lose precision and cannot
separate overlapping coloured histograms. `calibration_source:
ocr_axis_ticks` keeps it visible that the axes are unverified.

Inspect the result before using it:

```bash
python scripts/extract_plots.py digitization-review \
  --digitized-dir outputs/plots_fastcalo_auto_v1 \
  --output-dir outputs/plots_fastcalo_visual_v1
```

`review.html` shows each source next to a plot redrawn only from the extracted
numbers, plus an overlay; `report.pdf` and `exports.zip` (CSV/SVG) contain the
same material.

## 5. Ingest into the chunks

```bash
python scripts/chunk.py sentence --parsed-dir outputs/parsed_fastcalo \
  --exclude-backmatter --digitized-dir outputs/plots_fastcalo_auto_v1 \
  --output-dir outputs/chunks_fastcalo_sentence_plots_v1
```

`--digitized-dir` (one digitization run, holding every digitized plot whatever
its kind) adds plot chunks next to the
text chunks of any chunker; the text chunks are unchanged. **One plotted image,
one chunk, one digitized record**: a plot, or one panel of a multi-panel
figure. A **series** is one extracted object of that image: a curve or
histogram of one colour, or the cells of one heatmap. One image can hold
several series (a blue and a red histogram), and one figure can span several
images (six heatmap panels).

The chunk describes the plot so that retrieval can find it, and never holds
the extracted values:

| Line | Example (Figure 1 of arXiv:1805.00850v2) |
|---|---|
| figure and image | `Plot: Figure 1 of arXiv:1805.00850v2, single image.` |
| panel position and figure layout | `Panel position: bottom-left panel (explicit source layout).` (multi-panel figures only) |
| caption and original LaTeX caption | the original keeps symbols the cleaned caption drops (e.g. `$\gamma$`) |
| paper discussion | the sentences of the paper that cite the figure |
| type and axes | `Type: 1D histogram (drawn steps); 2 series.` / `Axes: X in GeV (linear), Y in A.U. (log10).` |
| one line per series | `- blue curve: 246 bins; X from 40 to 2540 GeV; maximum 0.005347 A.U. at X = 45 GeV.` |
| caveat | `Values estimate the displayed figure, not the original measurements; ...` |

The characteristic numbers (ranges, maximum, tied maxima such as
`(2 tied cells, first shown)`, bins drawn below the plotted range) are computed
with `kamiknows.compute`, the same code that answers the questions, so a card
and an answer cannot disagree.

Series are named by their legend label, else by their colour and how they are
drawn: `purple curve`, `blue filled area`. The name is what lets the planner
match a series to the caption or legend ("the blue histogram"), so:

- **Colour names come from the hue**, in basic words (red, orange, yellow,
  green, cyan, blue, purple, magenta, grey, black). Naming by the dominant RGB
  channel only finds red, green and blue: matplotlib purple `(0.79, 0.16,
  0.84)` has two strong channels and orange `(1.0, 0.76, 0.24)` too, and both
  would get no name.
- **A filled shape has its colour in the fill**, a stroked one in the stroke;
  the name says which (`filled area` or `curve`). In Figure 3 of
  arXiv:1705.02355 a blue fill (e⁺ Geant4) and a blue outline (e⁺ GAN) are
  different data; "blue curve" for both would make them indistinguishable.
- **Repeated names get a number** (`blue curve 1`, `blue curve 4`) when two
  series of one image would otherwise share a name.

Example of a card line with bins below the range: `- blue filled area: 66
bins; X from 215.4 to 1e+05; maximum 1.9e-05 at X = 475.1; 33 more bins drawn
below the plotted range (values not displayed).`

Every plot chunk carries `plot_link`: the digitized record (`asset_id`,
`data_id`, `extraction_status`, the SHA-256 of `digitized_data.jsonl`) and,
for each series, its compute handle (`<asset_id>/<series_id>`), label and
whether its values are usable. For a multi-panel figure, `figure_panels` lists
every panel with its position and handles, so that a retrieved panel leads to
the panel the question means. A plot that could not be digitized gets a chunk
too, saying why (`Data status: plot not digitized (extraction status:
needs_calibration) ...`), so a question about it finds it instead of a wrong
plot that has values.

Panel positions are added only when the LaTeX source establishes the rows, and
are left out of `retrieval_text` so that position words do not steer ranking.
The chunker refuses a run whose data or source hashes no longer match, or
that records the same image twice. On the fastcalo corpus the digitization of
all 224 images (Gemma 4 31B classification, axis titles) gives 224 plot
chunks (164 with data, 60 not digitized), next to 110 text chunks.

Why this layout: earlier layouts put the values in the chunks (a summary plus
blocks of 24 rows per series, 451 plot chunks). Retrieval worked, but 4B and
7B models could not look values up in the long tables: questions on values
other than the peak were answered 0 times out of 8. The values now stay in
`digitized_data.jsonl` and are computed on demand (step 6).

## 6. Retrieve, generate, review

Plot chunks compete with text chunks in the same index; ranking uses the
question text only. With `expected_plot_sources` annotations in the questions
file, the retrieval summary reports separately whether the required
asset/series was retrieved, directly or through the `figure_panels` of a
retrieved panel of the same figure.

At most one plot chunk per figure enters the passages
(`retrieve.py --max-plots-per-figure`, default 1). The panels of a
multi-panel figure share caption and discussion and score almost alike: without
the cap, the six panels of one figure could take all five slots and push out
the figure the question names (Figure 12 instead of Figure 1 of 1805.00850).
The best-ranked panel represents its figure, and its `figure_panels` give the
planner every other panel.

`generate.py --solver` turns the plot chunks into numbers: the model writes a
JSON plan over the operations of `kamiknows.compute`, the plan runs on the
data linked to the retrieved chunks, and the results join the passages as one
more citable passage of type `computed` (see README, "Step 4: generate", and
"Compute"). Without `--solver`, the model only has the card: ranges, maxima,
axes, units.

The prompt lists the passages and then restates the question, which long
contexts need. `generate.py --num-ctx` (default 32768 tokens) fixes the model
context so that long prompts are not cut by a smaller server default; an
answer whose prompt has more characters than `--num-ctx` and for which Ollama
evaluated fewer tokens than a quarter of those characters is flagged
`prompt_truncated_at_context_limit`.

## Supported inputs and limits

- Values describe what the figure displays. Original bin edges, event counts,
  hidden points and experimental uncertainties cannot be recovered, and the
  evidence says so.
- Legend-to-series association is not automatic: series are named by their
  colour and drawing (curve or filled area), and the caption or legend must say
  what each one means.
- Broken axes, overlapping pixel traces, 3D plots and ambiguous layouts stop
  calibration or extraction with a reason rather than producing numbers.
- Figures cropped or rotated by `\includegraphics` (a non-zero `trim`, a
  `viewport` or a non-zero `angle`) need the visible region to be stated
  explicitly; they are reported, not digitized. A zero trim such as
  `trim={0cm 0 0cm 0cm}` shows the whole source and is not a crop.
- Histograms narrower than a quarter of the frame are not selected
  automatically (see "Which vector paths are data").
- Old figures included with `angle=90` or `angle=-90` (frequent with
  `\epsfig`/`\psfig`) are rotated by LaTeX: like any non-zero `angle`, they are
  reported, not digitized. Tick labels in Type 3 bitmap fonts (old dvips EPS)
  are not PDF text, so those axes need OCR or manual review.

On the fastcalo corpus one automatic run with the Gemma 4 31B classification
and the axis titles digitizes 164 of the 224 images (562 series: 57 2D maps,
331 step histograms, 174 curves). The other 60 report why: 19 are not plots
(diagrams and legends, confirmed by the PDF), 18 are cropped or rotated by
LaTeX, 17 have tick labels that are not PDF text (outlines or bitmaps, OCR
unverified), 2 have ambiguous axes, 4 others (an ambiguous colour bar,
incomplete paths). The same code with the Gemma 3 4B classification digitizes
161; no value shared with earlier runs changed.
- Agreement between source and reconstruction is a visual check, not a
  scientific validation against original data.

## Optional: original data and benchmark

`recover` reads original numerical sources when they exist: PGFPlots tables
in the LaTeX source, or HEPData tables mapped explicitly to a figure
(`--hepdata-map`, offline unless `--enable-hepdata-network`). `benchmark`
compares a digitization run with independent reference values (`--ground-truth-file`
or a `recover` run). Neither is needed for the QA chain above.

## Code

| Module (`kamiknows/plot_extractor/`) | Responsibility |
|---|---|
| `latex.py`, `assets.py`, `inventory.py` | figure environments, captions, labels, asset resolution |
| `classification.py` | text and vision classifiers, Gemma prompt, rendering |
| `calibration.py` | frames, ticks, scale fits, colour bars, OCR fallback, selection of the data paths (`infer_series`) |
| `digitization.py` | axis mapping, step histograms in pieces or filled (`step_profile`), PyMuPDF and raster extraction |
| `pipeline.py`, `records.py` | run orchestration, provenance, output records |
| `recovery.py` | PGFPlots and HEPData recovery |
| `validation.py` | structural checks, calibration and digitization reports, benchmark |

Chunk creation for plots is in `kamiknows/chunking.py`, figure linking in
`kamiknows/retrieval.py`. Tests are offline (synthetic PDFs, a fake Ollama).

## Models on the cluster

Gemma, Qwen and Mistral share the Ollama store in
`/storage-hpc/kamiknows/models/ollama`; `scripts/run_ollama.slurm` starts a
private server for each job. A new model is installed once with
`ollama pull <model>` against that store (or by submitting any job with
`OLLAMA_PULL_MODEL=<model>`); never copy files into `blobs/` by hand.
