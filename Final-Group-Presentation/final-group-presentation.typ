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
      generators it was #hl[never trained on].

      #v(0.4em)
      We train CNN detectors on #emph[controlled subsets] of the OpenFake benchmark: some generator families in,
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
      #text(14pt)[*Metric:* AUROC (0.5 = guessing, 1 = perfect). Threshold $tau$ fixed on the dev set (Youden's J).]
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
        table.header([*Pooled AUROC*], [*ResNet-50*], [*ConvNeXt-T*]),
        table.hline(stroke: 0.5pt + muted),
        [Seen generators], [0.983], [0.996],
        [Newer generators], [0.870], [#good[0.922]],
        [Reddit (in the wild)], [0.933], [0.950],
        [Editing supplement], [0.860], [0.911],
        table.hline(stroke: 0.5pt + muted),
        [Newest text-to-image, caught], [64%], [68%],
        table.hline(stroke: 1pt + navy),
      )
      #text(12pt, fill: muted)[Pooled over every image of each set, mean of 3 seeds (sd at most 0.005).]
    ],
    [
      - Both networks are almost perfect on generators they trained on.
      - ConvNeXt-T is better everywhere, #good[+5 points] on newer generators.
      - The newest generators: only #hl[two in three] fakes caught.
      - Without the second head, ResNet-50 is #hl[1.2 points better] on newer generators, in all 3 seeds.
    ],
  )
]

// ---------------------------------------------------------------------------------------------------------
// 8. E1 transfer (~45 s)
#slide(tag: "E1")[Train on one family: it learns that family][
  #grid(columns: (1.15fr, 1fr), column-gutter: 1.2em,
    image(fig("e1_transfer_auroc.png"), width: 100%),
    [
      #v(0.4em)
      #big[0.92 to 1.00][on the diagonal: its own family]
      #big([0.79], [mean AUROC on the other families (lowest 0.54)], color: orange)
      - SD 3.5 #sym.arrow.r video: 0.65; video #sym.arrow.r SD 3.5: 0.54
      - Training on all families: 0.96 to 1.00 everywhere, but with 7 times the fakes
    ],
  )
]

// ---------------------------------------------------------------------------------------------------------
// 9. E2 leave one out (~60 s)
#slide(tag: "E2")[Leave one family out: FLUX.2 breaks][
  #grid(columns: (1.35fr, 1fr), column-gutter: 1.2em,
    [
      #image(fig("e2_loo_held_out.png"), width: 100%)
      #text(12pt, fill: muted)[Seen-generator test set (`core_validation`), ResNet-50, mean of 3 seeds.]
    ],
    [
      - Six families lose #good[0.05 or less] when left out.
      - #emph[Newer]-generator test set, FLUX.2 klein 9B:
      #callout[
        #text(15pt)[AUROC] #h(1fr) #text(20pt, weight: "bold")[0.955 #sym.arrow.r #text(fill: orange)[0.589]] \
        #text(15pt)[Fakes caught] #h(1fr) #text(20pt, weight: "bold")[91% #sym.arrow.r #text(fill: orange)[15%]]
      ]
      - ConvNeXt-T: 0.976 #sym.arrow.r 0.730
      - Why is open: SD 3.5's autoencoder is unshared too, yet it loses only 0.05.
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
        table.header([*Per-family AUROC*], [*Header only*], [*ResNet-50*], [*ConvNeXt-T*]),
        table.hline(stroke: 0.5pt + muted),
        [Seen generators], [#hl[0.9997]], [0.986], [0.996],
        [Newer generators], [#hl[0.972]], [0.919], [0.952],
        [Reddit], [0.902], [0.933], [0.950],
        [Editing supplement], [0.725], [0.868], [0.936],
        table.hline(stroke: 0.5pt + muted),
        [Newest t2i, caught], [100%], [64%], [68%],
        table.hline(stroke: 1pt + navy),
      )
      #text(12pt, fill: muted)[Same test images for all three; each family's AUROC, averaged (so not the pooled
        numbers of the baseline slide). Header only: 12 file features, no pixels. The t2i set has no real images,
        so flagging every file would also catch 100%.]
    ],
    [
      - Gradient-boosted trees on #emph[file properties only] beat both CNNs on OpenFake's core sets.
      - Top features: megapixels, height, JPEG quality.
      - The CNNs win only where the cues fade (Reddit, edits).
      #callout[A high CNN score alone does not prove the CNN sees the image.]
    ],
  )
]

// ---------------------------------------------------------------------------------------------------------
// 11. E3.3 format flip (~50 s)
#slide(tag: "E3")[Format flip: native crops learn "JPEG means real"][
  #grid(columns: (1.3fr, 1fr), column-gutter: 1.2em,
    [
      #image(fig("format_flip.png"), width: 100%)
      #text(12pt, fill: muted)[Pooled AUROC before and after JPEG-compressing only the fakes (quality 75), seed 0.
        C = C+FE, R = R+FE, N = native crop without FE.]
    ],
    [
      - *N* looks best on clean newer generators: 0.923 vs 0.872.
      - Make the fakes JPEGs and N #hl[collapses to 0.668].
      - *C+FE* loses 0.015, about what compression itself costs.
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
      #text(15pt)[Every test image at JPEG quality 50 (training used 65 to 95). Per-family AUROC, seed 0:]
      #v(0.1em)
      #table(
        columns: (1fr, auto),
        align: (left, right),
        table.hline(stroke: 1pt + navy),
        [Newer generators, AUROC], [0.920 #sym.arrow.r 0.878],
        [Held-out families, AUROC], [0.943 #sym.arrow.r 0.885],
        [Newer generators, fakes caught], [74% #sym.arrow.r #hl[58%]],
        table.hline(stroke: 1pt + navy),
      )
      #set text(15pt)
      - Degrades gradually; no collapse
      - Fakes caught fall faster than AUROC: $tau$ was set on uncompressed images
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
      - Not free: it costs 0.006 to 0.019 AUROC on newer generators, in all 8 comparisons
    ],
  )
]

// ---------------------------------------------------------------------------------------------------------
// 13. Conclusions (~60 s)
#slide[Conclusions][
  #grid(columns: (1.2fr, 1fr), column-gutter: 1.5em,
    [
      + Leaving a family out usually costs 0.05 or less, but FLUX.2's newest model falls 0.955
        #sym.arrow.r 0.589, for a reason still open.
      + Training on all families makes detection broad; better pretraining (ConvNeXt-T) helps but does not fix
        FLUX.2.
      + On OpenFake, #hl[file headers are a strong shortcut]. Without format equalization, the CNN learns it.
      + The attribution head costs about 1 point on newer generators and rarely flags truly new ones.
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
#slide[Demo backup: a real photo, called fake][
  #grid(columns: (1.75fr, 1fr), column-gutter: 1.2em,
    image(fig("app_detect.png"), width: 100%),
    [
      - The Detect page: uploaded image, its C view, the 224 by 224 model input, $p_"fake"$, the dev threshold
        $tau$ and the attribution head's top classes.
      - ConvNeXt-T baseline: $p_"fake" = 1.000$, attributed to a video generator.
      #callout[One image proves little, but high benchmark AUROC does not guarantee a correct verdict on a new
        photo.]
    ],
  )
]
