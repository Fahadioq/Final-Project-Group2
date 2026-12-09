// Final group project report, DATS 6303 (Group 2). Compile from this folder:
//   typst compile final-group-project-report.typ
// Figures: python Final-Group-Project-Report/make_figures.py (from the repo root) rebuilds figures/.
// Code listings (the separate appendix): typst compile --root .. code-appendix.typ
// Every number below comes from results/ (committed outputs of the 68 runs) or from the three individual reports.

#set document(
  title: "Cross-Generator Generalization in AI-Generated Image Detection",
  author: ("Fahad Aloqayli", "Muhannad Alhamoudi", "Alexander D. Silberman"),
)
#set page(paper: "us-letter", margin: 1in, numbering: "1")
#set text(size: 11pt)
#set par(justify: true)
#set heading(numbering: "1.1")
#set math.equation(numbering: "(1)")
#show figure.where(kind: table): set figure.caption(position: top)
#set figure(placement: auto)
#show table: set par(justify: false)
#show table: set text(size: 9.5pt)
#show link: underline

#let pm = $plus.minus$

#align(center)[
  #set par(justify: false)
  #text(16pt, weight: "bold", hyphenate: false)[Cross-Generator Generalization in AI-Generated Image Detection]
  #v(4pt)
  Final group project report \
  DATS 6303 Deep Learning and Fundamentals of AI, Group 2 \
  #v(4pt)
  Fahad Aloqayli, Muhannad Alhamoudi and Alexander D. Silberman \
  2026-12-09
]

= Introduction

Image generators now produce photorealistic pictures, and new ones appear every few months. A detector of
AI-generated images is therefore useful only if it also works on generators it never saw in training, and
detectors are known to fail there. Our project measures this directly. On the OpenFake benchmark
@livernoche2025openfake we grouped the generators into seven families, trained CNN detectors on controlled
subsets of them, and tested on families and generators that were left out. We asked four questions:

+ How well does detection transfer from one generator family to another, and what does leaving a family out of
  training cost?
+ How much of a detector's score rests on file-level shortcuts (format, size, dimensions) instead of traces of
  generation?
+ Does a second head that names the generator help detection, and can it flag unseen generators as unknown?
+ How robust are the detectors to JPEG compression?

The work was split into three roles (@fig-overview). Alexander Silberman (Data) streamed the 4 TB dataset,
chose and stored the images, mapped generators to families and wrote the split files. Muhannad Alhamoudi
(Modeling) built the data loader, GPU augmentation, the two-head detector, training, evaluation, the
inference API and the run queue, and ran all 68 training runs. Fahad Aloqayli (Analysis and App) wrote the
metrics, the transfer and leave-one-out tables, a header-only shortcut classifier, the attribution analysis,
the figures and a Streamlit app.

#figure(
  {
    set par(justify: false)
    let step(title, who, body) = rect(width: 100%, inset: 5pt, radius: 3pt, stroke: 0.6pt + luma(140))[
      #text(8.5pt, weight: "bold")[#title] \ #text(7.5pt, style: "italic")[#who] \ #text(7.5pt)[#body]]
    let arrow = align(center + horizon, text(12pt)[$arrow.r$])
    grid(columns: (1fr, auto, 1fr, auto, 1fr, auto, 1fr, auto, 1fr), column-gutter: 3pt, align: horizon,
      step[OpenFake][Hugging Face Hub][about 4 TB of Parquet shards, 119 generator strings],
      arrow,
      step[Streaming ETL][Data][index every row; keep 256 by 256 views of a sample; split files],
      arrow,
      step[Training][Modeling][memory-mapped views, GPU augmentation, two-head CNN],
      arrow,
      step[Evaluation][Modeling][five test sets, JPEG sweep, format flip],
      arrow,
      step[Analysis and app][Analysis and App][metrics, header-only baseline, figures, Streamlit],
    )
  },
  caption: [The project pipeline and the role that built each stage. Only the image index, the stored views,
    the split files, the runs and their per-image predictions are kept; the dataset itself never is.],
) <fig-overview>

In short, the detectors are near-perfect on generators like those in training and weaker on newer ones.
Leaving one family out of training costs at most 0.05 AUROC for six families, but FLUX.2 falls from 0.955 to
0.589 on its newest generator. File headers alone separate real from fake as well as or better than the CNNs on
OpenFake's core sets, and a detector that is not trained against the format cue learns it. The second head
costs about 0.01 AUROC on the newest generators and rarely flags truly new ones as unknown.

@sec-data describes the data and how we sampled it, @sec-network the networks and training algorithm,
@sec-setup the experiments and metrics, @sec-results the results, and @sec-summary our conclusions. The code
is in the repository's `Code/` folder @group_repo, and its listings form a separate appendix (@sec-appendix).

= Description of the data set <sec-data>

OpenFake @livernoche2025openfake @openfake_card pairs real photographs from LAION and Pexels with images from
119 generator strings: open-source diffusion models and their fine-tunes, proprietary services, and frames
from video generators. It has a training split of 2.3 million images (`core/train`, 3.28 TB), validation and
test splits, a Reddit split collected in the wild, and two v2.1 supplements with newer text-to-image and
image-editing generators, about 4 TB in all (CC BY-NC 4.0). Our taxonomy maps every generator string to a
canonical generator and a family. From a census of the training split we kept seven training families (figure
labels in parentheses): Stable Diffusion 1.x/2.x (`sd12`), SDXL (`sdxl`), SD 3.5 (`sd35`), FLUX.1 (`flux1`),
FLUX.2 (`flux2`), proprietary models such as DALL-E 3 and GPT-image-1 (`proprietary`), and video frames
(`video`). Diffusion transformers outside these families form a test-only group (`other_dit`).

We test on five sets: `core_validation` (mostly the generators seen in training), `core_test` (OpenFake's
held-out generators: newer models of our families and of `other_dit`), `reddit_test` (images found online),
`supplement_edit` (edited images against the photos they were edited from) and `supplement_t2i` (fakes only,
from the newest text-to-image generators).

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
  caption: [Data produced by the streaming pipeline. "Used" is the training set (train and dev) or the test set
    of the `baseline/all_families` split. Editing rows count each edit and its source photo.],
) <tab-data>

*Streaming and sampling.* The dataset is about twenty times larger than the free disk of our instance
(184 GB), so each shard was downloaded to the instance's local NVMe drive, processed once and deleted
@hfhub @arrow. A first pass indexes every row and parses its file header without decoding the image
(format, size, EXIF, and the JPEG quality, which files do not store, so we matched each file's luminance table
to the IJG @ijg_libjpeg scalings of the standard table @itu_t81); a second pass decodes only the kept images. The keep decision is a hash threshold. Image $r$ gets
$u(r) = H(r) \/ 2^64$ from a 64-bit BLAKE2b hash @rfc7693 of its id and is kept if $u(r) < p_b$, where $p_b$
is the keep probability of its bucket $b$ (one bucket per generator string or real source). The
per-bucket targets spread each family's cap evenly over its fine-tunes, so that no single fine-tune dominates a
family. Because $u$ depends only on the image, the sample does not depend on shard order or parallelism, and
any kept set can be cut to a smaller uniform sample by keeping the lowest $u$. @tab-data summarizes the result.
The 3.28 TB training split passed through the instance in 418 minutes with no failed shard and was reduced to
167,188 stored images (71 GB); the families, which ranged from 11,280 video frames to 254,038 SDXL images,
each kept between 8,535 and 12,816. The five evaluation pools took another 71 minutes.

*One preprocessing path.* Real and fake images share one decoder, resampler and crop rule. The main view, C,
downscales images above 2 megapixels by $s = sqrt(10^6 \/ (W H))$ and then takes the central 256 by 256 crop,
so a 20-megapixel photo is not compared at finer detail than a 1-megapixel fake. Two alternative views are
stored for comparison: N, a native-resolution crop, and R, a short-side resize to 256 like the OpenFake paper.

#figure(
  image("figures/shortcut_cues.svg", width: 100%),
  caption: [Header features of the training split (all 2.3 million rows): share saved as PNG, megapixels
    (median and 10th to 90th percentile, log scale), and share with both sides divisible by 64. Blue circles
    are real images, orange squares fakes.],
) <fig-cues>

*Shortcut cues.* @fig-cues shows that real and fake files differ in ways that have nothing to do with how the
picture was made. 99.1% of real images are JPEGs, while 0% (video frames) to 100% (SD 3.5) of a fake family's
images are PNGs. The median real image has 2.07 megapixels against 0.40 to 1.05 for the fake families, and
only 7% of real images have both sides divisible by 64, against 66% to 100% of most fake families. A detector
can learn these cues instead of traces of generation @grommelt2024fakejpeg. The C view removes size and
dimensions; format is removed during training (@sec-network).

*Splits.* We wrote 16 split files, named after the experiments they serve: `baseline/all_families`,
`single_family/<family>` (plus `single_family/sdxl_with_anime`, a style ablation) and
`leave_one_out/without_<family>`. Each training family contributes its 8,000 lowest-$u$ fakes, and reals are
matched in number, half LAION and half Pexels, so the baseline trains on 56,000 fakes and 56,000 reals, a
single family on 8,000 of each, and a leave-one-out split on 48,000. The development (dev) set is 5% of the
training data chosen by prompt hash, which keeps a real image and the fakes generated from its caption on the
same side. Test images whose SHA-256 appears in a run's training data are dropped from that run's test sets.

= Deep learning network and training algorithm <sec-network>

*Background.* Wang et al. @wang2020cnndetection showed that a ResNet-50 trained on a single GAN, with blur and
JPEG augmentation, detected images from other CNN generators, and ResNet-50 has been the standard baseline
for this task since. Diffusion models changed the picture: their traces can depend on the denoiser and the
autoencoder, which differ between families. OpenFake's own baseline is a SwinV2 transformer
@livernoche2025openfake. We used CNNs instead, because traces of generation are small, local, repeating pixel
patterns that convolutions capture well, because the results compare directly with the detection literature,
and because every run had to fit on one GPU shared by three people.

*Backbones.* ResNet-50 @he2016resnet (25.6 million parameters) is built from residual blocks. Each block learns
a correction $cal(F)$ to its input instead of a whole new mapping,

$ bold(y) = cal(F)(bold(x), {W_i}) + bold(x), $ <eq-residual>

so gradients pass through the identity path and all 50 layers can be trained. ConvNeXt-Tiny @liu2022convnext
(28.6 million parameters) keeps this design but adopts choices from vision transformers: a patchify stem, 7 by
7 depthwise convolutions, inverted bottlenecks, LayerNorm and GELU. Our ResNet-50 weights were pretrained on
ImageNet-1k and our ConvNeXt-T weights on ImageNet-22k (about 14 million images), both loaded from timm
@timm. Global average pooling turns the last feature map into a vector of 2,048 (ResNet-50) or 768
(ConvNeXt-T) features.

#figure(
  image("figures/two_head_detector.png", width: 85%),
  caption: [The two-head detector. Images are stored once as 256 by 256 arrays and augmented on the GPU, so
    nothing is decoded during training. Both heads are linear layers on the shared backbone's features.],
) <fig-model>

*Two heads.* The detector (@fig-model) has two linear heads on the shared features $bold(h)$. The binary head
gives one logit $z$ and $p_"fake" = sigma(z) = 1 \/ (1 + e^(-z))$. The attribution head gives $K$ logits $a_k$
and a softmax over the sources,

$ P(k | bold(x)) = e^(a_k) / (sum_(j=1)^K e^(a_j)), $ <eq-softmax>

where the classes are every known generator with at least 300 training images, the known real sources (LAION
and Pexels), "unknown-generator" and "unknown-real" ($K = 44$ in the baseline). The loss adds the two tasks,

$ cal(L) = (sum_i m_i "BCE"(p_i, y_i)) / (sum_i m_i) + lambda dot 1 / abs(A) sum_(i in A) -log P(c_i | bold(x)_i),
  quad lambda = 0.5, $ <eq-loss>

with $"BCE"(p, y) = -[y log p + (1 - y) log(1 - p)]$, label $y = 1$ for fakes and $c_i$ the source class.
The mask $m_i$ is 0 for auxiliary photos used only to teach "unknown-real", so every run's detector sees the
same real pool, and $A$ is the set of images with an attribution target. Both "unknown" classes are learned by
outlier exposure @hendrycks2019oe. For "unknown-real", 2,584 COCO, YFCC and FFHQ photos from the editing
supplement are added to every split. For "unknown-generator", each family's $m$ generators are sorted by count,
$n_((1)) <= dots <= n_((m))$, and the smallest $k^*$ are relabelled,

$ k^* = op("arg min", limits: #true)_(0 <= k < m) abs(1 / N sum_(j=1)^k n_((j)) - 0.15), $ <eq-holdback>

which held back 13% to 18% of five families and none of SD 3.5 (one generator) and FLUX.2 (three of equal
size). Setting the attribution head aside ($K = 0$) gives the binary-only model of our ablation.

*Training algorithm.* We fine-tune the whole network with AdamW @loshchilov2019adamw, which applies weight
decay directly to the weights instead of through the gradient. With gradient $bold(g)_t$,

$ bold(m)_t = beta_1 bold(m)_(t-1) + (1 - beta_1) bold(g)_t, quad
  bold(v)_t = beta_2 bold(v)_(t-1) + (1 - beta_2) bold(g)_t^2, \
  bold(theta)_t = bold(theta)_(t-1) - eta_t (hat(bold(m))_t / (sqrt(hat(bold(v))_t) + epsilon)
  + lambda_"wd" bold(theta)_(t-1)), $ <eq-adamw>

where $hat(bold(m))_t$ and $hat(bold(v))_t$ are the bias-corrected moments. The backbone and the new heads
form two parameter groups: the pretrained backbone gets a peak learning rate of $10^(-4)$, so its ImageNet
features change slowly, and the randomly initialized heads $10^(-3)$. The learning rate rises linearly for one
epoch of $W$ steps and then follows a cosine decay to zero @loshchilov2017sgdr,

$ eta_t = eta_"max" dot cases(
  t \/ W & "if" t < W,
  1/2 [1 + cos(pi (t - W) \/ (T - W))] & "otherwise",
) $ <eq-schedule>

over $T$ steps in total. The warm-up keeps the first updates small while the heads are still random.

*Format equalization.* Augmentation runs on the GPU: a random 224 by 224 crop of the stored view, a horizontal
flip, and JPEG compression at a random quality from 65 to 95 applied to real and fake images alike
@torchvision_io. The last step is our answer to the format shortcut of @fig-cues: if both classes are JPEGs of
similar quality, "JPEG means real" no longer works. We call the main protocol C+FE (C view, format
equalization), and compare it with N (native crops, no equalization) and R+FE (resized, equalized);
@tab-protocols defines all three.

*A control that sees no pixels.* To measure how far file properties alone go, the Analysis role trained a
gradient-boosted tree classifier @pedregosa2011sklearn on 12 header features only: format, width, height,
megapixels, aspect ratio, whether each side is a multiple of 64, bytes per pixel, JPEG quality,
chroma subsampling, and the presence of EXIF and ICC data. It was trained on 2,176,701 rows of the training
split and is scored on exactly the test images of the CNN baseline.

= Experimental setup <sec-setup>

*Implementation.* Everything is written in PyTorch @pytorch_docs with timm backbones @timm and runs on one
AWS g5.xlarge instance: an NVIDIA A10G with 24 GB, 4 vCPUs, 16 GB of RAM and 184 GB of free disk. With four
CPU cores, decoding PNG and JPEG files during training would starve the GPU, so the loader reads the stored
uint8 views as NumPy memory maps @numpy_memmap, and fetching an image is an array slice. All augmentation runs
on the GPU (406 images per second with the JPEG step, 690 without), and training uses bf16 mixed precision.
Every run writes its configuration, metrics, checkpoint, dev threshold and one prediction per test image; a
queue script runs every experiment in turn on the shared GPU, skips finished runs and resumes after a crash.
The 68 runs took about 21 GPU-hours. Before the real data existed, all stages were tested on a synthetic store
with the same file layout; the repository has 134 unit tests (Data 9, Modeling 31, Analysis and App 94).

#figure(
  table(
    columns: (2.4em, 1.45in, 1fr, 2.4em),
    align: (left, left, left, right),
    stroke: none,
    inset: (x: 4pt, y: 4.5pt),
    table.hline(),
    table.header([ID], [Experiment and split], [Question, training data and models], [Runs]),
    table.hline(stroke: 0.5pt),
    [E0], [All-families baseline \ `baseline/` \ `all_families`],
      [#emph[The reference for every comparison: how well are seen and newer generators detected?] All seven
      families, 56,000 fakes and 56,000 reals. ResNet-50 and ConvNeXt-T, 3 seeds each.], [6],
    [E1], [Train on one family \ `single_family/<family>`],
      [#emph[How far does detection transfer between families?] One family, 8,000 fakes and 8,000 reals, scored
      on every family: the transfer matrix. ResNet-50, seed 0, one run per family.], [7],
    [E1], [Style ablation \ `single_family/` \ `sdxl_with_anime`],
      [#emph[Does a detector learn style instead of generation traces?] As the SDXL run, but about 1,800 of the
      8,000 fakes are SDXL anime and illustration fine-tunes, which every other run keeps for testing only. Same
      reals and seed.], [1],
    [E2], [Leave one family out \ `leave_one_out/` \ `without_<family>`],
      [#emph[What does a family cost when it is left out?] Six families, 48,000 fakes and 48,000 reals; the gap
      (@eq-gap) is taken against E0 on the same test images and seed. ResNet-50 with 3 seeds and ConvNeXt-T with
      seed 0, for each of the seven families.], [28],
    [E3.1], [Header-only classifier (shortcut audit)],
      [#emph[Can file properties alone tell real from fake?] Gradient-boosted trees on 12 header features of
      2,176,701 training rows, no pixels; scored on the exact test images of E0.], [--],
    [E3.2], [Pixel protocols N and R+FE (shortcut audit)],
      [#emph[Does the CNN learn the shortcuts when it is allowed to?] E0 and the seven E2 splits retrained with
      protocol N and with protocol R+FE (@tab-protocols). ResNet-50, seed 0.], [16],
    [E3.3], [Format flip (shortcut audit)],
      [#emph[Does a trained CNN rely on file format?] No training: the seed-0 E0 and E2 models (C+FE) and the
      N and R+FE baselines re-score the test sets with only the fakes JPEG-compressed at quality 75. The
      planned size flip (density-capping only the reals) was not run.], [--],
    [E4], [JPEG robustness],
      [#emph[How robust are the detectors to compression?] No training: the eight seed-0 C+FE models of E0 and
      E2 re-score every test set with every image JPEG-compressed at quality 95, 85, 75, 60 and 50.], [--],
    [E5], [Binary-only ablation (attribution head)],
      [#emph[Does the attribution head change detection?] E0 (3 seeds) and the seven E2 splits (seed 0)
      retrained without the attribution head ($K = 0$). The head itself is evaluated in every two-head run.],
      [10],
    [E6], [Forward in time],
      [#emph[Do the detectors keep up with newer generators?] No training: every run scores `supplement_t2i`
      and `supplement_edit`, whose generators are newer than the training data. Training on release-date
      splits was not run.], [--],
    table.hline(),
    [], [*Total*], [], [*68*],
    table.hline(),
  ),
  caption: [Experiments. The IDs E0 to E6 are those of our project plan and appear in the names of the result
    files. Unless stated, a run uses ResNet-50, protocol C+FE (@tab-protocols) and both heads. "--": evaluation
    only, no CNN training run.],
) <tab-experiments>

#figure(
  table(
    columns: (auto, 1fr, auto, 1fr),
    align: (left, left, left, left),
    stroke: none,
    inset: (x: 4pt, y: 4.5pt),
    table.hline(),
    table.header([Protocol], [View: how the 256 by 256 input is made], [Format \ equalization],
      [Real/fake cues left in the pixels]),
    table.hline(stroke: 0.5pt),
    [*C+FE* (main)], [C, "controlled": images above 2 megapixels are downscaled to 1 megapixel (the density
      cap), then the central 256 by 256 crop is taken],
      [Yes], [Neither size nor format: pixel density is capped, and both classes are JPEG-compressed],
    [*N*], [N, "native": the central 256 by 256 crop at the original resolution; differs from C only for images
      above 2 megapixels], [No],
      [Both: large real photos are seen at finer detail than fakes, and real JPEGs carry compression artifacts
      that PNG fakes lack],
    [*R+FE*], [R, "resized": the whole image is resized so that its short side is 256 (aspect ratio kept), then
      center-cropped; close to OpenFake's own preprocessing], [Yes],
      [Format is removed, but the downscaling factor depends on the original size, which differs by class],
    table.hline(),
  ),
  caption: [Pixel protocols. A protocol is a stored view (@sec-data) plus a training rule. Format equalization
    (FE) JPEG-compresses every training image, real or fake, at a random quality from 65 to 95 on the GPU. At
    test time all protocols see the central 224 by 224 crop of their view.],
) <tab-protocols>

*Experiments.* @tab-experiments lists every experiment with the ID it has in our project plan, the split it
trains on and the question it answers; the IDs also appear in the names of the result files and figures. The
experiments are built so that each comparison changes one thing. E0 is the reference. E1 and E2 change only
the training families: a family contributes the same 8,000 fakes (its lowest hash ranks) to every split that
contains it, and every split's reals are a subset of E0's, so a difference between runs comes from the
families and not from a different sample. The E1 style ablation changes only the mix of styles within SDXL, to
check that a detector does not learn "anime means fake" against photographic reals; this is why anime and
illustration fine-tunes are otherwise test-only. E3 audits shortcuts three ways: whether file headers alone
suffice (E3.1), what a CNN learns when the shortcuts are left in (E3.2), and whether a trained CNN breaks when
the format cue is reversed at test time (E3.3). E4 and E6 need no training: they re-score saved models on
compressed and on newer images. E5 removes the attribution head and nothing else.

*Protocols.* @tab-protocols defines the protocols. The main protocol, C+FE, takes away both cues of
@fig-cues: the C view caps pixel density, so a 20-megapixel photo is not seen at finer detail than a
1-megapixel fake, and format equalization makes every training image a JPEG, so "JPEG means real" no longer
works. N leaves both cues in, as a naive forensic pipeline would; it shows what a detector learns when it is
allowed to cheat. R+FE removes the format cue but resizes instead of cropping, like the OpenFake paper. A
fourth protocol in our plan, C without FE, would have isolated the effect of JPEG equalization alone; it was
not run.

*Run names and seeds.* Each run is named after its split, backbone and seed, with a suffix for a variant:
`_viewN`, `_viewR` or `_binary` (for example `leave_one_out_without_flux2_resnet50_s0_viewN`). A seed changes
the random initialization of the heads, the order of the training images and the random crops, flips and JPEG
qualities; it does not change the split. Three seeds were run for E0 and the ResNet-50 E2 runs, where the
headline numbers and the smallest differences are; the other experiments have one seed to fit the GPU budget,
and their differences are read against E0's seed-to-seed standard deviation (at most 0.005 AUROC).

#figure(
  table(
    columns: (auto, 1fr),
    align: (left, left),
    stroke: none,
    table.hline(),
    table.header([Setting], [Value]),
    table.hline(stroke: 0.5pt),
    [Input], [Random 224 by 224 crop of the stored 256 by 256 view, horizontal flip, JPEG at quality 65 to 95
      (both classes); evaluation uses the center crop],
    [Optimizer], [AdamW; learning rate $10^(-4)$ (backbone) and $10^(-3)$ (heads); weight decay 0.05],
    [Schedule], [Minibatch 128; at most 6 epochs; 1 warm-up epoch, then cosine decay to zero],
    [Model selection], [Dev AUROC after every epoch; best epoch kept; early stopping after 2 epochs without
      improvement],
    [Other], [bf16 mixed precision; no dropout; loss weight $lambda = 0.5$ for the attribution head],
    table.hline(),
  ),
  caption: [Training settings, the same for every run unless an experiment changes one.],
) <tab-settings>

*Training parameters and overfitting.* @tab-settings gives the settings, which are the same for every run so
that runs differ only in their data. Minibatches of 128 images are used throughout. The learning rates follow
common practice for fine-tuning a pretrained network: small for the backbone and ten times larger for the new
heads; they were not tuned on any test set. Overfitting is controlled in four ways. The model and its threshold
are chosen on the dev set only, which is split by prompt so that near-duplicates never sit on both sides;
training stops early when dev AUROC stops improving; the random crop, flip and JPEG augmentations vary every
epoch; and training images are removed from every test set by hash. Extrapolation is not something we avoid
but what we measure: the held-out families, the newer generators of `core_test` and the supplements, and the
Reddit images are all outside the training distribution. The key experiments were repeated with 3 seeds.

*Metrics.* Each detector outputs a score $p_"fake"$. Our main metric is AUROC, the probability that a random
fake $x^+$ scores higher than a random real image $x^-$,

$ "AUROC" = P(p_"fake"(x^+) > p_"fake"(x^-)), $ <eq-auroc>

which is 0.5 for guessing and 1 for a perfect ranking and needs no threshold. For yes-or-no decisions each run
fixes one threshold on its dev set by Youden's J @youden1950,
$tau = op("arg max", limits: #true)_t ["TPR"(t) - "FPR"(t)]$, and keeps it on every test set. At $tau$ we report
the detection rate (TPR, the share of fakes called fake) and F1. The cost of leaving family $f$ out of
training is the generalization gap, computed on the same test images and the same seed,

$ Delta_f = "AUROC"_"baseline" (f) - "AUROC"_("without" f) (f). $ <eq-gap>

AUROC is reported in two forms, and each table or figure says which: *pooled* over every image of a test set,
or *per family*, where a family's fakes are scored against an equal number of real images from the same set,
so that large families do not hide small ones. Per-family metrics carry 95% bootstrap confidence intervals
(1,000 resamples), and results over seeds are given as mean #pm standard deviation. `supplement_t2i` has no
real images, so only its detection rate at $tau$ is defined.

= Results <sec-results>

== The all-families baseline (E0)

@tab-baseline shows the baseline trained on all seven families. Both networks are almost perfect on
`core_validation`, whose generators they saw in training, and clearly weaker on `core_test`, whose generators
are newer. The standard deviation over the three seeds is at most 0.005 AUROC, so differences of 0.01 or more are
larger than the seed-to-seed variation. ConvNeXt-T is better
on every set, and most of all where generalization is needed: 5 points (0.05 AUROC) higher on `core_test`.
The newest text-to-image generators are the hardest case: the baselines detect only 64% to 68% of them at
their threshold. The attribution head does not help detection: the binary-only ResNet-50 is within 0.5 points on
three sets but 1.2 points better on `core_test` (0.881 against 0.870), in all three seeds (@sec-head).

#figure(
  table(
    columns: (auto, auto, auto, auto),
    align: (left, right, right, right),
    stroke: none,
    table.hline(),
    table.header([Test set], [ResNet-50, two heads], [ResNet-50, binary only], [ConvNeXt-T, two heads]),
    table.hline(stroke: 0.5pt),
    [`core_validation`], [0.983 #pm 0.000], [0.982 #pm 0.000], [0.996 #pm 0.001],
    [`core_test`], [0.870 #pm 0.003], [0.881 #pm 0.005], [0.922 #pm 0.003],
    [`reddit_test`], [0.933 #pm 0.001], [0.928 #pm 0.002], [0.950 #pm 0.004],
    [`supplement_edit`], [0.860 #pm 0.002], [0.857 #pm 0.003], [0.911 #pm 0.002],
    table.hline(stroke: 0.5pt),
    [`supplement_t2i` (detection rate)], [0.644 #pm 0.011], [0.651 #pm 0.010], [0.679 #pm 0.039],
    table.hline(),
  ),
  caption: [Pooled AUROC of the all-families baseline, mean #pm sd over 3 seeds. The last row is the share of
    fakes detected at the dev threshold, since that set has no real images.],
) <tab-baseline>


== Training on one family (E1)

@fig-transfer shows that a detector trained on one family mostly learns that family. The diagonal is between
0.92 and 1.00, while the off-diagonal cells range from 0.54 to 0.98 with a mean of 0.79. Transfer is also
asymmetric: the SD 3.5 detector scores 0.99 on SD 3.5 but 0.65 on video, and the video detector 1.00 on video
but 0.54 on SD 3.5. Proprietary models and SDXL are the best teachers (mean off-diagonal 0.85 and 0.83),
video and SD 3.5 the worst (0.71 and 0.74). A high score on one generator therefore says little about the rest.
Training on all families gives 0.96 to 1.00 on every family, but that run also has seven times as many fakes
(56,000 against 8,000), so this comparison does not separate breadth of training data from its amount; an
all-families split cut to 8,000 fakes would, and was not run.

*Style ablation.* Anime and illustration fine-tunes are kept out of every other split so that a detector cannot
learn "anime means fake" against photographic reals. The SDXL detector that never saw them already detects the four
anime generators of `core_validation` with AUROC 0.956 to 0.986, and Illustrious in `core_test` with 0.981. Adding
about 1,800 of them to its training raises these to 0.979 to 0.989 and 0.985, and changes the photographic SDXL
generators of `core_validation` by at most 0.014 (one seed). The SDXL detector did not depend on style, and keeping these fine-tunes
out of training costs little.

#figure(
  image("figures/e1_transfer_auroc.png", width: 80%),
  caption: [Transfer matrix: ResNet-50 trained on one family (rows) or on all of them (top row), tested on each
    family's fakes against an equal number of real images (columns), per-family AUROC on `core_validation`.
    Outlined: the training family. `other_dit` is never used for training. One seed (baseline row: 3).],
) <fig-transfer>


== Leaving one family out (E2)

With six families in training, the seventh is usually still detected (@fig-loo): six families lose 0.05 AUROC
or less. FLUX.2 is the exception, falling from 0.994 to 0.845 on `core_validation`. On `core_test` the drop is
larger. Its FLUX.2 images come from FLUX.2 klein 9B, a model that is in no training set; with the FLUX.2
family in training the baseline still detects them well (AUROC 0.955), but without it AUROC falls to 0.589,
little better than guessing (gap 0.366 #pm 0.019, 3 seeds). At the fixed threshold, the detection rate falls
from 91% to 15% and F1 from 0.883 to 0.245. ConvNeXt-T falls from 0.976 to 0.730 (one seed): better, but the
same failure. Why FLUX.2 fails is open. It is the newest family and has a new autoencoder, but in our taxonomy SD
3.5's autoencoder is shared by no other training family either, and SD 3.5 loses only 0.048 when left out, so a
new autoencoder alone does not explain the drop. What the result does show is that a small average cost of
leaving a family out can hide a large one for a single family.

#figure(
  image("figures/e2_loo_held_out.png", width: 85%),
  caption: [Leave one family out: per-family AUROC on `core_validation` of each family when it is in training
    (baseline, blue) and when it is left out (orange), ResNet-50, mean of 3 seeds. The number above each pair
    is the change in AUROC; error bars are its sd over seeds.],
) <fig-loo>


== Shortcuts (E3)

*File headers alone (E3.1).* The cues of @fig-cues carry into the test sets, and they are enough to detect most fakes
(@tab-shortcut). The header-only classifier reaches AUROC 0.9997 on `core_validation`, above both CNNs, and
0.972 on `core_test`, above both again; per family it matches or beats both CNNs on four of the five
`core_test` families (FLUX.2: 1.000 against 0.955 and 0.971). It also flags all 4,000 of the newest
text-to-image fakes, against two in three for the CNNs, but that set has no real images, so this is not a
detection result: a model that flagged every file would score the same, and the header model also flags 99.4% of
the editing fakes, every one of them a PNG. The CNNs win only where the cues fade: on Reddit no image is a PNG and few
have dimensions divisible by 64, and in the editing set the source photos have the same size as their edits. The most important header
features were megapixels, height and JPEG quality, and the best single rule, "fake if the height is a multiple
of 64", reaches 0.875 balanced accuracy on dev but only 0.592 on `core_test`. On this benchmark a high CNN
score alone does not prove that the CNN uses image content.

#figure(
  table(
    columns: (auto, auto, auto, auto),
    align: (left, right, right, right),
    stroke: none,
    table.hline(),
    table.header([Test set], [Header only], [ResNet-50], [ConvNeXt-T]),
    table.hline(stroke: 0.5pt),
    [`core_validation`], [0.9997], [0.986 #pm 0.000], [0.996 #pm 0.001],
    [`core_test`], [0.972], [0.919 #pm 0.003], [0.952 #pm 0.003],
    [`reddit_test`], [0.902], [0.933 #pm 0.001], [0.950 #pm 0.004],
    [`supplement_edit`], [0.725], [0.868 #pm 0.002], [0.936 #pm 0.001],
    table.hline(stroke: 0.5pt),
    [`supplement_t2i` (detection rate)], [1.000], [0.644 #pm 0.011], [0.679 #pm 0.039],
    table.hline(),
  ),
  caption: [The header-only classifier against the CNN baselines on identical test images: per-family AUROC,
    averaged over the families of each set (CNNs: mean #pm sd over 3 seeds). The header-only model sees no
    pixels. The last row is the share of fakes called fake; that set has no real images, so it is not a detection
    result.],
) <tab-shortcut>


#figure(
  image("figures/format_flip.png", width: 80%),
  caption: [Format flip: pooled AUROC of the three pixel protocols (baseline, seed 0) before and after
    JPEG-compressing only the fakes at quality 75, so that they look like the JPEG real photos. C = C+FE
    (main protocol), R = R+FE (resized), N = native crops without format equalization.],
) <fig-flip>

*Does the CNN use them? (E3.2, E3.3)* The format flip (@fig-flip) answers this for the CNN. Protocol N, trained without
format equalization, looks best on clean data (0.923 on `core_test` against 0.872 for C), and it also scores
highest on held-out families (mean per-family AUROC on `core_validation`, seed 0: 0.975 against 0.943 for C and
0.925 for R). But once only
the fakes are made into JPEGs, N collapses to 0.668 on `core_test` and loses 0.164 on Reddit: it had learned
"JPEG means real". Protocol C loses 0.015 and 0.016. For C this loss is about what compression itself costs:
on `core_validation` its mean per-family AUROC drops from 0.986 to 0.979 when only the fakes are compressed
and to 0.977 when every image is. Protocol C+FE therefore does not rely on the format cue, and its lower clean
score is the honest one. Which of its two changes removed the cue is not isolated: format equalization, or the
density cap, which resamples about half of the real photos and so also disturbs their JPEG block grid. Telling
them apart needs protocol C without FE, which was not run.

Protocol R+FE behaves differently. Pooled over each set (seed 0), it is above C on `core_test` (0.892 against
0.872) but well below it on Reddit (0.845 against 0.934) and on the editing set (0.727 against 0.859), the two sets
where, as noted above, the file cues fade. R shrinks every image to a short side of 256, so how much an image is
shrunk depends on its original size, which differs between reals and fakes in training (@tab-protocols). This
pattern is what a detector that learned that size cue would show; the planned size flip, which would test it
directly, was not run.

== JPEG robustness (E4)

@fig-jpeg shows that compression within the training range (quality 65 to 95) costs little, and below it the
detectors degrade gradually rather than collapse. From uncompressed to quality 50, the baseline's mean
per-family AUROC falls from 0.986 to 0.954 on `core_validation` and from 0.920 to 0.878 on `core_test`. Held-out
families lose more, from 0.943 to 0.885 on average, and held-out FLUX.2 from 0.846 to 0.778. The detection rate
at the fixed threshold falls faster than AUROC (on `core_test`, from 74% to 58% of fakes at quality 50),
because the threshold was set on uncompressed dev images: compression shifts all scores toward "real".

#figure(
  image("figures/e4_jpeg_robustness.png", width: 100%),
  caption: [JPEG robustness: per-family AUROC on `core_validation` with every test image JPEG-compressed at the
    quality on the x axis ("orig" = uncompressed), for the baseline (trained on the family, blue) and the
    leave-one-out model without that family (orange), ResNet-50 seed 0. The y axis starts at 0.7.],
) <fig-jpeg>


== The attribution head (E5) <sec-head>

The second head is not free for detection. On `core_test` the binary-only model is better in all eight
comparisons we have, the baseline with three seeds and the seven leave-one-out splits with one, by 0.006 to 0.019
AUROC; on Reddit and the editing set the two-head model is better in 15 of 16, by at most 0.011, and on
`core_validation` the two are within 0.003. One reading, which we did not test, is that naming the training
generators ties the shared features more closely to them, at the expense of the newest ones.

@tab-attr shows what the second head buys. For generators it was trained on, ConvNeXt-T names the exact
generator 70% of the time and the right family 79% of the time, against 49% and 59% for ResNet-50, though
ConvNeXt-T varies more between seeds. The "unknown-generator" class works mainly for the generators the model
already saw labelled as unknown (38% and 61%). Of the genuinely unseen generators, only 22% (ResNet-50) and
28% (ConvNeXt-T) are sent to "unknown"; the rest are attributed to the closest known generator. Keeping these
two groups apart matters: counted together, the seed-0 rates are 26% and 32%, which overstates open-set
recognition. This is the same fingerprint problem as in the transfer and leave-one-out results, and we treat
the open-set results as exploratory.

#figure(
  table(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    stroke: none,
    table.hline(),
    table.header([Measure], [ResNet-50], [ConvNeXt-T]),
    table.hline(stroke: 0.5pt),
    [Known-generator fakes: names the exact generator (12,289 images)], [0.487 #pm 0.004], [0.705 #pm 0.062],
    [Known-generator fakes: names a generator of the right family], [0.593 #pm 0.002], [0.790 #pm 0.064],
    [Known-generator fakes sent to "unknown-generator"], [0.106 #pm 0.006], [0.094 #pm 0.032],
    [Outlier-exposure generators sent to "unknown-generator" (2,387)], [0.377 #pm 0.010], [0.611 #pm 0.015],
    [Truly unseen generators sent to "unknown-generator" (9,511)], [0.221 #pm 0.013], [0.281 #pm 0.041],
    table.hline(),
  ),
  caption: [Attribution head of the baseline, mean #pm sd over 3 seeds. Rows 1 to 4: `core_validation`; row 5:
    `core_validation` and `core_test`. Outlier-exposure generators are the small generators relabelled
    "unknown-generator" in training (@eq-holdback). Chance is about 1/40.],
) <tab-attr>


== The app

The Streamlit app @streamlit (@fig-app) makes the results usable. Detect scores an uploaded image with any
finished run through the inference API, using the same view, crop and threshold as the evaluation. Shortcut
lens shows the file's header features and the header-only verdict next to the CNN's. Stress test compresses or
shrinks the image and scores it again, and Results shows the figures and tables of this report with their
status. Predictions always come from a finished run's own checkpoint, never from mock numbers. The photo in
@fig-app is real, yet the ConvNeXt-T baseline calls it fake with $p_"fake" = 1.000$ and attributes it to a
video generator. One image proves little, but it is a reminder that high AUROC on the benchmark's test sets
does not guarantee a correct verdict on a new photo.

#figure(
  image("figures/app_detect.png", width: 100%),
  caption: [The Detect page of the Streamlit app on the course GPU, scoring a real photograph: the uploaded
    image, its C view and the
    224 by 224 center crop that the model receives, $p_"fake"$, the run's dev threshold $tau$, the verdict, and
    the top classes of the attribution head (run `baseline_all_families_convnext_tiny_s0`). The verdict is a
    false positive.],
) <fig-app>


= Summary and conclusions <sec-summary>

*Results.* A CNN trained on six of the seven families usually still detects the seventh, at a cost of 0.05 AUROC
or less, but not FLUX.2: without it in training, AUROC on its newest model falls from 0.955 to 0.589, for a
reason we have not established. Training on one family transfers poorly (mean off-diagonal AUROC 0.79);
training on all families makes detection broad, though that run also has seven times as many fakes. ConvNeXt-T,
with better pretraining, beats ResNet-50 everywhere and most where generalization is needed, but does not fix the
FLUX.2 failure. On OpenFake, file headers alone detect fakes about as well as the CNNs on the core sets. A
detector trained on native crops without format equalization learns "JPEG means real"; our main protocol, which
caps pixel density and compresses both classes, does not, though we did not isolate which of the two removes the
cue. The attribution head names known generators well with ConvNeXt-T, but it costs about 0.01 AUROC on the
newest generators and sends only about a quarter of truly new generators to "unknown".

*What we learned.* Data preparation decided what the detectors could learn: a single preprocessing path, a
density cap and format equalization mattered as much as the choice of network, and the stress tests changed
our conclusions more than any architecture did. Storing each image once and augmenting on the GPU is what made
68 runs possible on four CPU cores. A score is only meaningful next to a control: comparing models on
identical images and seeds, fixing thresholds on the dev set only, and separating outlier-exposure generators
from unseen ones each changed a reported number.

*Limitations.* Some experiments have one seed (single-family, ConvNeXt-T leave-one-out, the N and R protocols
and the binary-only leave-one-out). The size flip and protocol C without FE were not run, and dataset-level resize
robustness was cancelled. The open-set results are exploratory, and an energy-score baseline was not possible because the runs
saved probabilities rather than logits. Some autoencoder entries of our taxonomy are still marked for
verification. 375 `core_validation` images (0.6%) are byte-identical to training images; our hash check removes
them from each run's test sets. And in the editing supplement every edit is a PNG while 63% of their source
photos are JPEGs, so that test set carries a format shortcut of its own.

*Future work.* Run the size flip, protocol C without FE and an all-families split cut to 8,000 fakes, and save
logits; add seeds and train ConvNeXt-T longer (its best epoch was
usually one of the last two); try inputs that keep high-frequency detail (frequency features, or a backbone
without early downsampling); build a better unknown-generator score; verify the taxonomy and test whether a
shared autoencoder predicts transfer; detect near-duplicates with a perceptual hash; and build forward-in-time
splits by generator release date.

= References

The code we adapted from outside sources, as counted in the individual reports, comes from documentation
examples: PyTorch mixed precision, data
loading, AdamW, LambdaLR and checkpointing @pytorch_docs; GPU JPEG in torchvision @torchvision_io; model
creation in timm @timm; NumPy memory maps @numpy_memmap; and the standard JPEG luminance table and IJG
quality scaling @itu_t81 @ijg_libjpeg. The OpenFake repository @openfake_code and CNNDetection
@cnndetection_code informed our design but no code was copied from them. Our code: @group_repo.

#bibliography("refs.bib", title: none, style: "apa")

= Appendix: code <sec-appendix>

All code is in the repository's `Code/` folder @group_repo, whose `README.md` gives the order in which to run
it. The documented listings of every source file form a separate appendix, `code-appendix.pdf`, in this
folder. The main modules are:

#figure(
  table(
    columns: (auto, auto, 1fr),
    align: (left, left, left),
    stroke: none,
    table.hline(),
    table.header([Path], [Role], [Purpose]),
    table.hline(stroke: 0.5pt),
    [`etl/stream.py`, `etl/shard.py`], [Data], [Streaming driver and per-shard worker: index every row, store views],
    [`etl/selection.py`], [Data], [Hash-threshold sampler and per-bucket targets],
    [`etl/views.py`, `etl/header_feats.py`], [Data], [C, N and R views; header features and JPEG quality],
    [`etl/make_splits.py`], [Data], [The 16 split files, dev split, hold-back (@eq-holdback), leakage check],
    [`data/memmap_dataset.py`, `data/gpu_aug.py`], [Modeling], [Memory-mapped loader; GPU crop, flip and JPEG],
    [`models/`, `train.py`], [Modeling], [Backbones, two-head detector and loss (@eq-loss), training loop],
    [`evaluate.py`, `inference.py`], [Modeling], [Test sets, JPEG sweep, format flip; API used by the app],
    [`scripts/run_experiments.sh`], [Modeling], [Queue of all 68 runs and the robustness passes],
    [`analysis/metrics.py`, `analysis/transfer_matrix.py`], [Analysis], [Per-family metrics, transfer matrix,
      leave-one-out gaps],
    [`analysis/shortcut_baseline.py`], [Analysis], [Header-only classifier],
    [`analysis/attribution.py`, `analysis/figures.py`], [Analysis], [Attribution head analysis; figures],
    [`app/`], [App], [Streamlit app: Detect, Shortcut lens, Stress test, Results],
    table.hline(),
  ),
  caption: [Main modules of `Code/` and the role that wrote them.],
  placement: none,
) <tab-code>
