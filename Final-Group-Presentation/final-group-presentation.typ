// Final group presentation, DATS 6303 (Group 2): a 10-minute talk built from the final group report.
// Compile from this folder (the root must be the repository, to reach the report's figures):
//   typst compile --root .. final-group-presentation.typ
// Timing comments ("~45 s") add up to about 10.5 minutes before the demo. The course asks for 12 to 15 minutes,
// so plan the live demo for 3 to 4 minutes; the last slide is a screenshot to fall back on if the instance is down.
// Every number is from the report. Orange marks a warning or a weak result; bold blue marks a good one.

#let navy = rgb("#1f3a5f")
#let blue = rgb("#2a7de1")
#let orange = rgb("#f07030")
#let ink = rgb("#1d2733")
#let muted = rgb("#5b6b7d")
#let pale = rgb("#eef4fb")
#let fig(name) = "../Final-Group-Project-Report/figures/" + name

#set document(
  title: "Cross-Generator Generalization in AI-Generated Image Detection",
  author: ("Fahad Aloqayli", "Muhannad Alhamoudi", "Alexander D. Silberman"),
)
#set page(
  paper: "presentation-16-9",
  margin: (x: 1.5cm, top: 1.2cm, bottom: 1.3cm),
  footer: context {
    set text(10pt, fill: muted)
    let n = counter(page).get().first()
    if n > 1 [
      Group 2 #sym.dot.c Cross-generator generalization in AI-generated image detection
      #h(1fr) #n / #counter(page).final().first()
    ]
  },
)
#set text(font: "Inter", size: 18pt, fill: ink)
#set par(justify: false, leading: 0.55em)
#set list(spacing: 0.75em, marker: text(fill: blue)[#sym.square.filled])
#set enum(spacing: 0.75em)
#show math.equation: set text(font: "Fira Math")
#show raw: set text(font: "DejaVu Sans Mono", size: 0.85em)
#set table(stroke: none, inset: (x: 7pt, y: 5pt))
#show table: set text(size: 15pt)

#let slide(title, body, tag: none) = page({
  text(26pt, weight: "bold", fill: navy, title)
  if tag != none {
    h(0.5em)
    text(16pt, fill: muted, tag)
  }
  v(-0.35em)
  line(length: 3.5cm, stroke: 3pt + blue)
  v(0.35em)
  body
})
#let callout(body) = block(fill: pale, inset: 12pt, radius: 5pt, width: 100%, body)
#let big(number, label, color: blue) = block(below: 0.9em)[
  #text(30pt, weight: "bold", fill: color, number) \
  #text(14pt, fill: muted, label)
]
#let hl(body) = text(fill: orange, weight: "bold", body)
#let good(body) = text(fill: blue, weight: "bold", body)

// ---------------------------------------------------------------------------------------------------------
// 1. Title (~20 s)
#page(footer: none, {
  set align(horizon)
  text(13pt, fill: blue, weight: "bold")[DATS 6303 DEEP LEARNING #sym.dot.c GROUP 2 #sym.dot.c DECEMBER 2026]
  v(0.4em)
  text(34pt, weight: "bold", fill: navy)[Cross-Generator Generalization \ in AI-Generated Image Detection]
  v(0.2em)
  line(length: 5cm, stroke: 3pt + blue)
  v(0.3em)
  text(20pt, fill: muted)[Does a fake-image detector still work on generators it never saw?]
  v(1.4em)
  grid(columns: 3, column-gutter: 2.2em, row-gutter: 0.3em,
    text(weight: "bold")[Fahad Aloqayli], text(weight: "bold")[Muhannad Alhamoudi],
    text(weight: "bold")[Alexander D. Silberman],
    text(14pt, fill: muted)[Analysis and App], text(14pt, fill: muted)[Modeling], text(14pt, fill: muted)[Data],
  )
})

// ---------------------------------------------------------------------------------------------------------
// 2. Problem and questions (~45 s)
#slide[The problem][
  #grid(columns: (1fr, 1.15fr), column-gutter: 1.5em,
    [
      New image generators appear every few months. A detector is useful only if it also catches images from
      generators it was never trained on.

      #v(0.4em)
      We train CNN detectors on controlled subsets of the OpenFake benchmark: some generator families in,
      others held out, then test on what was left out.
    ],
    callout[
      #text(weight: "bold", fill: navy)[Four questions]
      #v(0.2em)
      + *Transfer:* does detection carry over to unseen generator families?
      + *Shortcuts:* does the detector read the file (format, size) instead of the image?
      + *Attribution:* can a second head name the generator, or flag an unknown one?
      + *Robustness:* what does JPEG compression do?
    ],
  )
]

// ---------------------------------------------------------------------------------------------------------
// 3. Data (~50 s)
#slide[Data: 4 TB of OpenFake on a 184 GB disk][
  #grid(columns: (1.35fr, 1fr), column-gutter: 1.5em,
    {
      set text(13pt)
      let step(title, body) = rect(width: 100%, inset: 6pt, radius: 4pt, stroke: 0.8pt + muted, fill: white)[
        #text(weight: "bold", fill: navy, title) \ #body]
      let arrow = align(center, text(14pt, fill: blue)[#sym.arrow.b])
      stack(spacing: 2pt,
        step[Stream each shard once][download to NVMe, process, delete; never store the dataset],
        arrow,
        step[Index all 2.3 million rows][file header of every image; keep a hash-based sample of 7%],
        arrow,
        step[Store 256 by 256 views][one preprocessing path for real and fake; split files per experiment],
      )
    },
    [
      #set block(below: 0.6em)
      #big[2.3 M][training images streamed in 7 hours]
      #big[167,188][images kept (71 GB), the rest discarded]
      #big[8,000][fakes per family, matched by as many reals]
    ],
  )
  #v(0.2em)
  #set text(14pt)
  #grid(columns: (1fr, 1.9fr), column-gutter: 1.5em,
    [*7 training families:* SD 1/2, SDXL, SD 3.5, FLUX.1, FLUX.2, proprietary, video],
    [
      *5 test sets:* seen generators, newer generators, Reddit, and two newer supplements (OpenFake v2.1):
      #v(-0.3em)
      - *Text-to-image:* 4,000 fakes from the newest generators; no real images
      - *Editing:* 3,234 edited images vs. the 3,161 real photos they were edited from
    ],
  )
]

// ---------------------------------------------------------------------------------------------------------
// 4. Shortcut cues (~45 s)
#slide[Real and fake files differ before you look at a pixel][
  #v(-0.4em)
  #align(center, image(fig("shortcut_cues.svg"), width: 84%))
  #v(-0.5em)
  #set text(14pt)
  #grid(columns: (1fr, 1fr, 1fr, 1.1fr), column-gutter: 1em,
    [*Format:* 99% of reals are JPEG; fake families 0% to 100% PNG],
    [*Size:* median real 2.1 MP; fake families 0.4 to 1.05 MP],
    [*Shape:* sides divisible by 64 for 7% of reals, 66% to 100% of most fakes],
    text(fill: orange, weight: "bold")[A detector can learn the file instead of the image.],
  )
]

// ---------------------------------------------------------------------------------------------------------
// 5. Model and training (~50 s)
#slide[Model: one CNN, two heads][
  #align(center, image(fig("two_head_detector.png"), width: 74%))
  #grid(columns: (1fr, 1fr), column-gutter: 1.5em,
    [
      #set text(14pt)
      - *Backbones:* ResNet-50 and ConvNeXt-T, ImageNet-pretrained (timm)
      - *Loss:* $cal(L) = "BCE"_"real/fake" + 0.5 dot "CE"_"source"$
      - *Attribution classes:* known generators, real sources, "unknown-generator", "unknown-real" (outlier
        exposure)
    ],
    [
      #set text(14pt)
      - *Training:* AdamW, warm-up then cosine, minibatch 128, early stopping on dev AUROC
      - *Format equalization (FE):* JPEG at quality 65 to 95 on #emph[both] classes
      - 4 CPUs, 1 GPU: memory-mapped views and GPU augmentation; #good[68 runs in about 21 GPU-hours]
    ],
  )
]

// ---------------------------------------------------------------------------------------------------------
// 6. Experiments and protocols (~50 s)
#slide[Experiments][
  #grid(columns: (1.25fr, 1fr), column-gutter: 1.4em,
    table(
      columns: (auto, 1fr, auto),
      align: (left, left, right),
      table.hline(stroke: 1pt + navy),
      table.header([*ID*], [*Experiment*], [*Runs*]),
      table.hline(stroke: 0.5pt + muted),
      [E0], [All-families baseline (2 backbones, 3 seeds)], [6],
      [E1], [Train on one family: transfer matrix], [8],
      [E2], [Leave one family out], [28],
      [E3], [Shortcut audit: header-only, protocols, flip], [16],
      [E4], [JPEG robustness], [eval],
      [E5], [Binary-only ablation (no 2nd head)], [10],
      [E6], [Newer generators (supplements)], [eval],
      table.hline(stroke: 0.5pt + muted),
      [], [*Total training runs*], [*68*],
      table.hline(stroke: 1pt + navy),
    ),
    [
      #callout[
        #text(weight: "bold", fill: navy)[Pixel protocols]
        #set text(14pt)
        #v(0.15em)
        *C+FE* (main): cap at 1 MP, center crop; JPEG both classes. #emph[Removes size and format cues.] \
        #v(0.2em)
        *N:* native crop, no FE. #emph[Leaves both cues in.] \
        #v(0.2em)
        *R+FE:* resize like OpenFake; JPEG both classes.
      ]
      #v(0.3em)
      #text(14pt)[*Metric:* F1 at a threshold $tau$ fixed on the dev set (Youden's J), each family's fakes against as
        many reals. 0.5 = coin flip, 0.67 = call everything fake, 1 = perfect.]
    ],
  )
]

// ---------------------------------------------------------------------------------------------------------
// 7. E0 baseline (~45 s)
#slide(tag: "E0")[All-families baseline: strong on seen generators][
  #grid(columns: (1.2fr, 1fr), column-gutter: 1.5em,
    [
      #table(
        columns: (auto, auto, auto),
        align: (left, right, right),
        table.hline(stroke: 1pt + navy),
        table.header([*F1*], [*ResNet-50*], [*ConvNeXt-T*]),
        table.hline(stroke: 0.5pt + muted),
        [Seen generators], [0.938], [0.969],
        [Newer generators], [0.833], [#good[0.885]],
        [Reddit (in the wild)], [0.857], [0.875],
        [Editing supplement], [0.751], [#good[0.850]],
        table.hline(stroke: 0.5pt + muted),
        [Newest text-to-image, caught], [64%], [68%],
        table.hline(stroke: 1pt + navy),
      )
      #text(12pt, fill: muted)[F1 at the dev threshold for each family, averaged over the families of each set;
        mean of 3 seeds (sd at most 0.010).]
    ],
    [
      - Both networks are strong on generators they trained on.
      - ConvNeXt-T is better everywhere: #good[+5 points] on newer generators, #good[+10] on edits.
      - Weakest family: newer proprietary models, F1 #hl[0.70] and 0.79.
      - The newest generators: only #hl[two in three] fakes caught.
    ],
  )
]

// ---------------------------------------------------------------------------------------------------------
// 8. E1 transfer (~45 s)
#slide(tag: "E1")[Train on one family: it learns that family][
  #grid(columns: (1.15fr, 1fr), column-gutter: 1.2em,
    image(fig("e1_transfer_f1.png"), width: 100%),
    [
      #v(0.4em)
      #big[0.83 to 0.98][F1 on the diagonal: its own family]
      #big([0.58], [mean F1 on the other families (lowest 0.07); calling everything fake scores 0.67],
        color: orange)
      - SD 3.5 #sym.arrow.r video: 0.30; video #sym.arrow.r SD 3.5: 0.07
      - Training on all families: 0.88 to 0.97 everywhere, but with 7 times the fakes
    ],
  )
]

// ---------------------------------------------------------------------------------------------------------
// 9. E2 leave one out (~60 s)
#slide(tag: "E2")[Leave one family out: FLUX.2 breaks][
  #grid(columns: (1.35fr, 1fr), column-gutter: 1.2em,
    [
      #image(fig("e2_loo_held_out_f1.png"), width: 100%)
      #text(12pt, fill: muted)[F1 on the seen-generator test set (`core_validation`), ResNet-50, mean of 3 seeds.]
    ],
    [
      - SDXL and video lose #good[0.02 or less]; four families about #hl[0.10 to 0.13].
      - #emph[Newer]-generator test set, FLUX.2 klein 9B:
      #callout[
        #text(15pt)[F1] #h(1fr) #text(20pt, weight: "bold")[0.883 #sym.arrow.r #text(fill: orange)[0.245]] \
        #text(15pt)[Fakes caught] #h(1fr) #text(20pt, weight: "bold")[91% #sym.arrow.r #text(fill: orange)[15%]]
      ]
      - ConvNeXt-T: 0.916 #sym.arrow.r 0.282
      - Why is open: SD 3.5's autoencoder is unshared too; it loses 0.13, FLUX.2 0.22.
    ],
  )
]

// ---------------------------------------------------------------------------------------------------------
// 10. E3.1 header-only (~50 s)
#slide(tag: "E3")[Shortcut audit: on the core sets, headers beat the CNN][
  #grid(columns: (1.6fr, 1fr), column-gutter: 1.2em,
    [
      #table(
        columns: (auto, auto, auto, auto),
        align: (left, right, right, right),
        table.hline(stroke: 1pt + navy),
        table.header([*F1*], [*Header only*], [*ResNet-50*], [*ConvNeXt-T*]),
        table.hline(stroke: 0.5pt + muted),
        [Seen generators], [#hl[0.994]], [0.938], [0.969],
        [Newer generators], [#hl[0.929]], [0.833], [0.885],
        [Reddit], [0.765], [0.857], [0.875],
        [Editing supplement], [0.841], [0.751], [0.850],
        table.hline(stroke: 0.5pt + muted),
        [Newest t2i, caught], [100%], [64%], [68%],
        table.hline(stroke: 1pt + navy),
      )
      #text(12pt, fill: muted)[Same test images for all three; F1 of each family at each model's own dev threshold,
        averaged. Header only: 12 file features, no pixels. The t2i set has no real images, so flagging every file
        would also catch 100%.]
    ],
    [
      - Gradient-boosted trees on #emph[file properties only] beat both CNNs on OpenFake's core sets.
      - Top features: megapixels, height, JPEG quality.
      - The CNNs win clearly only on Reddit. On edits, headers reach 0.84 by calling PNGs fake: every edit is one.
      #callout[A high CNN score alone does not prove the CNN sees the image.]
    ],
  )
]

// ---------------------------------------------------------------------------------------------------------
// 11. E3.3 format flip (~50 s)
#slide(tag: "E3")[Format flip: native crops learn "JPEG means real"][
  #grid(columns: (1.3fr, 1fr), column-gutter: 1.2em,
    [
      #image(fig("format_flip_f1.png"), width: 100%)
      #text(12pt, fill: muted)[F1 before and after JPEG-compressing only the fakes (quality 75), baseline, seed 0.
        C = C+FE, R = R+FE, N = native crop without FE.]
    ],
    [
      - *N* looks best on clean newer generators: F1 0.873 vs 0.838.
      - Make the fakes JPEGs and N #hl[collapses to 0.397] (Reddit: #hl[0.332]).
      - *C+FE* loses 0.03 to 0.04, about what compressing every image costs.
      #callout[C+FE does not rely on format: its lower score is the honest one.]
      #text(13pt, fill: muted)[Whether the 1 MP cap or FE removes the cue is untested (no C-without-FE run).]
    ],
  )
]

// ---------------------------------------------------------------------------------------------------------
// 12. E4 and E5 (~50 s)
#slide(tag: "E4, E5")[JPEG robustness and the attribution head][
  #grid(columns: (1fr, 1fr), column-gutter: 1.6em,
    [
      #text(weight: "bold", fill: navy)[JPEG robustness] #text(14pt, fill: muted)[(E4)]
      #v(0.2em)
      #text(15pt)[Every test image at JPEG quality 50 (training used 65 to 95). F1, seed 0:]
      #v(0.1em)
      #table(
        columns: (1fr, auto),
        align: (left, right),
        table.hline(stroke: 1pt + navy),
        [Seen generators], [0.938 #sym.arrow.r 0.846],
        [Newer generators], [0.838 #sym.arrow.r 0.739],
        [Held-out families], [0.844 #sym.arrow.r #hl[0.693]],
        table.hline(stroke: 1pt + navy),
      )
      #set text(15pt)
      - Degrades gradually; worst: held-out SD 3.5, 0.81 #sym.arrow.r #hl[0.45]
      - F1 falls because $tau$ was set on uncompressed images: 74% #sym.arrow.r 58% of newer fakes caught
    ],
    [
      #text(weight: "bold", fill: navy)[The attribution head] #text(14pt, fill: muted)[(E5)]
      #v(0.2em)
      #table(
        columns: (1fr, auto, auto),
        align: (left, right, right),
        table.hline(stroke: 1pt + navy),
        table.header([], [*ResNet-50*], [*ConvNeXt-T*]),
        table.hline(stroke: 0.5pt + muted),
        [Names the exact generator], [49%], [70%],
        [Names the right family], [59%], [79%],
        [Unseen generator #sym.arrow.r "unknown"], [22%], [#hl[28%]],
        table.hline(stroke: 1pt + navy),
      )
      #set text(15pt)
      - Good at #emph[known] generators; new ones mostly go to the closest known one
      - Costs no detection F1: within 0.007 on newer generators, ahead on Reddit and edits in 13 of 16 comparisons
    ],
  )
]

// ---------------------------------------------------------------------------------------------------------
// 13. Conclusions (~60 s)
#slide[Conclusions][
  #grid(columns: (1.2fr, 1fr), column-gutter: 1.5em,
    [
      + Leaving a family out costs 0.01 to 0.22 F1; on FLUX.2's newest model F1 falls 0.883 #sym.arrow.r
        #hl[0.245], for a reason still open.
      + Training on all families makes detection broad; better pretraining (ConvNeXt-T, +5 F1 points on newer
        generators) helps but does not fix FLUX.2.
      + On OpenFake, #hl[file headers are a strong shortcut]. Without format equalization, the CNN learns it: F1
        0.873 #sym.arrow.r 0.397 once fakes are JPEGs.
      + The attribution head costs no detection F1 but rarely flags truly new generators.
    ],
    [
      #callout[
        #text(weight: "bold", fill: navy)[What we learned]
        #set text(15pt)
        #v(0.1em)
        Data preparation decided what the detectors could learn, and controls changed our conclusions more than
        the choice of network.
      ]
      #v(0.2em)
      #set text(14pt)
      *Next:* the size flip and C-without-FE runs, all families at 8,000 fakes, more seeds, saved logits for
      open-set scores, splits by generator release date.
    ],
  )
]

// ---------------------------------------------------------------------------------------------------------
// 14. Demo (~3 to 4 min, live)
#page(footer: none, align(center + horizon, text(44pt, weight: "bold", fill: navy)[Streamlit Demo]))

// ---------------------------------------------------------------------------------------------------------
// 15. Backup, if the live demo is unavailable
#slide[Demo backup: a fake photo, called fake][
  #grid(columns: (1.75fr, 1fr), column-gutter: 1.2em,
    image(fig("app_detect.png"), width: 100%),
    [
      #set text(15pt)
      - Detect page: upload, C view, model input, $p_"fake"$, dev threshold $tau$, top sources.
      - ConvNeXt-T baseline: $p_"fake" = 1.000$, attributed to a video generator.
      #callout[One image proves little, but high benchmark scores do not guarantee a correct verdict on a new
        photo.]
    ],
  )
]
