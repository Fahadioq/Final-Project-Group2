// Individual final project report, DATS 6303 (Group 2). Compile from this folder:
//   typst compile alexander-silberman-final-project.typ
// Figures: python alexander-silberman-individual-project/Code/report_figures.py (from the repo root)

#set document(title: "Building the data for cross-generator detection on OpenFake", author: "Alexander Silberman")
#set page(paper: "us-letter", margin: 1in, numbering: "1")
#set text(size: 11pt)
#set par(justify: true)
#set heading(numbering: "1.1")
#set math.equation(numbering: "(1)")
#show figure.where(kind: table): set figure.caption(position: top)
#set figure(placement: auto)
#show table: set par(justify: false)
#show link: underline

// Marks what still needs the author's input; remove every one before submitting.
#let todo(body) = box(fill: rgb("#fff3cd"), inset: 4pt, radius: 2pt)[*TODO:* #body]

#align(center)[
  #text(16pt, weight: "bold")[Building the data for cross-generator detection on OpenFake]
  #v(4pt)
  Individual final project report \
  DATS 6303 Deep Learning and Fundamentals of AI, Group 2 \
  #v(4pt)
  Alexander D. Silberman \
  2026-12-08
]

= Introduction

Detectors of AI-generated images often fail on generators they were not trained on. Our group studies this on
OpenFake @livernoche2025openfake @openfake_card: 2.3 million training images from real sources (LAION, Pexels)
and dozens of image and video generators, plus validation, test, Reddit and supplementary splits, about 4 TB in
all. We train ResNet-50 detectors @he2016resnet on controlled subsets to ask how detection transfers between
generator families, how much of it rests on file-format and size shortcuts, whether a second head can route
unseen generators to an "unknown" class, and how detectors fare on newer generators.

The work has three roles. Muhannad Alhamoudi (Modeling) built the loader, the two-head detector, training,
evaluation, inference and the run queue; Fahad Aloqayli (Analysis and App) the metrics, the metadata-only
baseline, the transfer matrices, the figures and the Streamlit app. I had the *Data* role: streaming the
dataset, choosing which images to keep, storing them as fixed-size crops, mapping generators to families, and
writing the split files. All of the runs trained and tested on those files, and each run is named after its split
(e.g. `baseline_all_families_resnet50_s0`).

= Methods

The dataset is twenty times larger than our instance's free disk (184 GB), real and fake images differ in
ways unrelated to generation (@sec-results), and the experiments need splits that do not leak. Each constraint
called for a method.

*Hash-threshold sampling.* Each shard is downloaded, processed once and deleted, so the keep decision is made
while it streams past. Every image $r$ gets $u(r) = H(r) \/ 2^64$ from a 64-bit BLAKE2b hash @rfc7693 of its id
and is kept if it is eligible (croppable to 256 by 256 without upscaling) and $u(r) < p_b$, where $p_b$ is the keep probability of its bucket $b$ (one per generator string or real source). Since $u$
depends only on the image, the selection is independent of shard order and parallelism, and any kept set can
be trimmed later to a smaller uniform sample by keeping the lowest $u$ ("hash rank"). Per-bucket targets
$T_b$ come from a water-filling allocation of a family cap across its fine-tuned variations: for instance, the Stable Diffusion XL family has the fine-tunings base SDXL, Juggernaut, RealVis, etc., each with different numbers of images. We want the family to contain as even of a distribution of fine-tunings as possible, so small fine-tunings are accepted in full, and the rest of the family is evenly split between the other fine-tunings. This way, no single fine-tuning
dominates. For the 608 training shards, which are random samples of the split, I updated each bucket's threshold
before every shard according to how far the bucket still was from its target. The evaluation splits are small and
partly grouped by generator, so for them I used fixed thresholds set from each bucket's exact row count.

*One preprocessing path.* Real and fake images share one decoder, resampler and crop rule. The main view (C)
downscales images above 2 megapixels by $s = sqrt(10^6 \/ (W H))$ and then center-crops 256 by 256, so a
20-megapixel photo is not compared at finer detail than a 1-megapixel fake. A native crop (N) and a
short-side resize (R, like the OpenFake paper) are stored for comparison.

*JPEG quality from headers.* For every row I parsed the header without decoding: format, size, subsampling,
EXIF, and the JPEG quality, which files do not store. IJG-based encoders @ijg_libjpeg scale the standard
luminance table @itu_t81 to $T_Q = "clip"(floor((T_"std" S(Q) + 50) \/ 100), 1, 255)$ with $S(Q) = 5000 \/ Q$
below 50 and $200 - 2Q$ above, so I estimate

$ hat(Q) = op("arg min", limits: #true)_(Q in {1, ..., 100}) sum_(i=1)^64 abs(tilde(T)_"obs" [i] - tilde(T)_Q [i]) $ <eq-jpeg>

on sorted tables $tilde(T)$; on Pillow-encoded tests it is within 2 of the true quality.

*Splits.* Each training family contributes its 8,000 lowest-$u$ fakes; reals are matched in number, half LAION
and half Pexels, also by hash rank, so every run's reals are a subset of the baseline's. The development set is
5% by prompt hash, which keeps a real image and the fakes made from its caption together. The
attribution head learns its "unknown generator" class by outlier exposure @hendrycks2019oe: each family's $m$
generators are sorted by count $n_((1)) <= dots <= n_((m))$ and the smallest $k^*$ are held back,

$ k^* = op("arg min", limits: #true)_(0 <= k < m) abs(1 / N sum_(j=1)^k n_((j)) - 0.15). $ <eq-holdback>

Test images whose hashes (SHA-256) appear in a run's training data are dropped from its test sets.

= My work in detail

#figure(
  {
    set par(justify: false)
    let step(title, body) = rect(width: 100%, inset: 5pt, radius: 3pt, stroke: 0.6pt + luma(140))[
      #text(9pt, weight: "bold")[#title] \ #text(8.5pt)[#body]]
    let arrow = align(center + horizon, text(14pt)[$arrow.r$])
    grid(columns: (1fr, auto, 1fr, auto, 1fr, auto, 1fr), column-gutter: 4pt, align: horizon,
      step[Hugging Face Hub][parquet shards, about 5 GB each],
      arrow,
      step[NVMe landing][at most 6 shards; deleted after use],
      arrow,
      step[Pass 1, every row][metadata, header features, keep decision],
      arrow,
      step[Pass 2, kept rows][decode once; C, N, R views to EBS],
    )
  },
  caption: [The streaming pipeline. Only the index, the views and a manifest of finished shards are kept.],
) <fig-pipeline>

The pipeline (@fig-pipeline, `Code/etl/`) downloads shards @hfhub to the instance's NVMe drive and hands them to
3 worker processes. A worker reads a shard one row group at a time with PyArrow @arrow, indexes every row, then
decodes only the kept images and writes their views as uint8 arrays. Outputs are written under temporary names
and renamed when complete. Each finished shard is logged in a manifest; on restart the driver checks every
entry against the files on disk and reprocesses incomplete shards, which caught one partial copy between
instances.

I also wrote the generator taxonomy (119 strings mapped to canonical names and families), the census that the
group used to choose seven training families, and the evaluation-pool ETL. In the editing supplement each
edited image comes with the real photo it was edited from; I store each photo as a separate real image. Finally,
`make_splits.py` writes 16 split files: `baseline/all_families`, `single_family/<family>` (plus
`sdxl_with_anime`, a style ablation checked to share its reals with `single_family/sdxl`) and
`leave_one_out/without_<family>`. Nine tests cover the JPEG estimate, the views, the selection math, a
synthetic end-to-end shard and the split invariants; the Modeling loader reads the real split files.

= Results <sec-results>

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    stroke: none,
    table.hline(),
    table.header([Pool], [Files], [Rows indexed], [Images stored], [Fakes / reals used]),
    table.hline(stroke: 0.5pt),
    [Core train], [608], [2,300,034], [167,188], [56,000 / 56,000],
    [Core validation], [15], [58,453], [31,372], [17,076 / 8,984],
    [Core test], [13], [91,397], [19,761], [7,111 / 9,000],
    [Reddit test], [5], [36,087], [16,088], [7,500 / 7,111],
    [Supplement, text-to-image], [8], [13,000], [4,173], [4,000 / 0],
    [Supplement, editing], [22 of 144], [48,400], [16,030], [3,234 / 3,161],
    table.hline(),
  ),
  caption: [Data produced. "Used" is the training set (train and dev) or test set of the `baseline/all_families`
    split. Editing rows count each edit and its source photo.],
) <tab-data>

*Streaming and selection.* @tab-data summarizes the data. The 3.28 TB training split went through the instance
in two passes totaling 418 minutes with no failed shards; decoding only the kept 7% of images (about 156 ms
each) is what made that possible, while parsing every header took about 6 seconds per shard. The stored views
take 71 GB. The families were very unequal (254,038 SDXL images against 11,280 video frames), and the selection
brought each to between 8,535 and 12,816 kept images. 22% of LAION images were too small to crop without
upscaling, and 7,431 pure-noise images from a test pipeline (`tiny-random-sana`) were excluded. The five
evaluation pools took 71 minutes, and each landed within a few percent of its plan.

#figure(
  image("figures/shortcut_cues.svg", width: 100%),
  caption: [Header features of the training split (all 2.3 million rows): share saved as PNG, megapixels
    (median, 10th to 90th percentile, log scale), and share with both sides divisible by 64. Blue circles are
    real images, orange squares fakes.],
) <fig-cues>

*Shortcut cues.* @fig-cues shows how strongly real and fake images differ in ways unrelated to
generation. 99.1% of reals are JPEGs, while 0% (video frames) to 100% (SD 3.5) of fakes are PNGs. The median
real image has 2.07 megapixels (90th percentile 24.9) against 0.40 to 1.05 for the fake families. Only 7% of
reals have both sides divisible by 64, against 66% to 100% of most fake families. A detector could learn these
cues instead of generation artifacts. The C view removes size and dimensions, and the Modeling role's random
JPEG re-encoding of both classes removes format.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    stroke: none,
    table.hline(),
    table.header([Test set], [PNG (fake / real)], [Median MP (fake / real)], [Header AUROC], [CNN AUROC]),
    table.hline(stroke: 0.5pt),
    [Core validation], [43% / 1%], [1.04 / 0.67], [0.9997], [0.986],
    [Core test], [30% / 0%], [1.05 / 0.19], [0.972], [0.919],
    [Reddit test], [0% / 0%], [1.46 / 9.1], [0.902], [0.933],
    [Editing supplement], [100% / 37%], [1.05 / 1.05], [0.725], [0.868],
    table.hline(),
  ),
  caption: [Header cues per test set (every indexed image; editing: edits against their source photos), and the
    AUROC of the group's header-only classifier and of the all-families ResNet-50 CNN (mean of 3 seeds) on
    identical rows, averaged over lineage groups that each balance fakes against reals.],
) <tab-shortcuts>

*Shortcut tests.* The cues carry into the test sets (@tab-shortcuts), and they are enough to detect most
fakes. A classifier that sees only header features reaches AUROC 0.9997 on core validation, above the ResNet-50
trained on pixels (0.986), and 0.972 on core test against 0.919. Its best single feature is whether the height
is a multiple of 64. The CNN wins only where the cues fade: on Reddit every image is a JPEG and few have
dimensions divisible by 64, and in the editing set the source photos have the same size as their edits. Two
tests on the pixel model point the same way (seed 0 only). Re-encoding only the fakes as JPEG at quality 75
lowered the share of fakes the baseline detects at its threshold from 93.9% to 90.5% over the seven families,
and on held-out families from 76.9% to 71.1% (SD 3.5: 70.3% to 52.7%), although training already equalized
JPEG. And native crops without JPEG equalization (N) scored highest on held-out families (mean AUROC 0.975,
against 0.943 for C and 0.925 for R), as expected if N leaves the size and compression cues in place, though N
also keeps finer detail. The size flip, which would density-cap only the reals, was not run, and the team
cancelled the downscaled-view robustness test.

*Splits.* The baseline trains on 56,000 fakes and 56,000 reals, a single family on 8,000 of each, and
leave-one-out on 48,000; every split also has 2,584 COCO, YFCC and FFHQ photos from the editing supplement as
`unknown-real` examples, masked out of the real/fake loss. The hold-back rule of @eq-holdback held back 13% to
18% of five families and none of SD 3.5 (one generator) and FLUX.2 (three of equal size), which keeps FLUX.2
klein 4B known so the held-out klein 9B can be attributed to it. I departed from the plan in one place: a known
class needs 300 training images, not 500, because SDXL's 18 generators have about 420 each and 500 would have
made 85% of SDXL "unknown".

*Data quality.* 375 core-validation images (0.6%) are byte-identical to training images (188 LAION, 16 Pexels,
171 fakes), so a model could be tested on images it trained on; the leakage check removes 11 to 40 of them per
split. And across all 22 editing files, every one of the 24,200 edits is a PNG while 63% of their source photos
are JPEGs, so the editing test set carries a format shortcut of its own.

= Summary and conclusions

I built the data side of the project: a streaming pipeline that indexed 2.3 million training images and
247 thousand evaluation rows with a fraction of the dataset's size in disk, a reproducible hash-threshold
sample of 167,188 training images and five test sets, a single preprocessing path with a density cap, a header
table with JPEG quality for every row, and 16 split files. The main lesson is that in OpenFake the format, size
and dimensions of a file separate real from fake more plainly than any generation artifact: a classifier given
only the file header beat the pixel-based detector in distribution (AUROC 0.9997 against 0.986). Preprocessing
therefore decides what a detector can learn, and even a curated benchmark can leak across its splits. One gap
is mine: the taxonomy's autoencoder entries are still marked for verification, so the group did not run the
planned analysis of whether a shared autoencoder predicts transfer. With more time I would verify them,
detect near-duplicates with a perceptual hash, build release-date splits for the forward-in-time stretch
experiment, and stream more of the editing supplement.

= Code from the internet

The course formula is $(c - m) / (c + a) times 100$ ($c$ lines copied from the internet, $m$ of them
modified, $a$ added). My code is 2,229 lines in 17 files, copied into this project's `Code/` folder
(`etl/`, `common/`, `tests/test_etl.py`, `scripts/`, `report_figures.py`). The only outside code used is the JPEG table and IJG scaling rule in
`etl/header_feats.py` (about 6 lines). Claude Opus 5.5 was utilized heavily in the development of the code, however. 

According to Prof. Jafari on 2026-12-07, he will calculate this number himself.

#bibliography("refs.bib", title: "References", style: "apa")
