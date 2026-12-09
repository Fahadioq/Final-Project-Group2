// Code appendix of the group report: the documented listings of every source file in Code/.
// Compile from this folder (the root must be the repository, so that ../Code can be read):
//   typst compile --root .. code-appendix.typ
// The files are read verbatim at compile time; recompile after the code changes. Tests (Code/tests/) are not listed.

#set document(
  title: "Code appendix: Cross-Generator Generalization in AI-Generated Image Detection",
  author: ("Fahad Aloqayli", "Muhannad Alhamoudi", "Alexander D. Silberman"),
)
#set page(paper: "us-letter", margin: (x: 0.75in, y: 0.8in), numbering: (..n) => "A-" + str(n.pos().first()))
#set text(size: 10pt)
#set par(justify: true)
#set heading(numbering: none)
#show raw.where(block: true): set text(size: 7pt)
#show raw.where(block: true): it => {
  // line numbers for listings only, not for inline code
  show raw.line: l => {
    box(width: 2.6em, align(right, text(fill: luma(150))[#l.number]))
    h(0.8em)
    l.body
  }
  block(width: 100%, inset: (y: 4pt), it)
}

// (path under Code/, language, role, purpose)
#let files = (
  ("README.md", "markdown", "all", "Run order, layout and ownership of the code"),
  ("common/paths.py", "python", "shared", "Paths of the data on disk"),
  ("common/schemas.py", "python", "shared", "Contracts between roles: index, split, run and prediction schemas"),
  ("configs/etl_core_train.yaml", "yaml", "Data", "Family caps, view recipe and runtime of the training-split ETL"),
  ("configs/etl_eval.yaml", "yaml", "Data", "Evaluation pools"),
  ("configs/splits.yaml", "yaml", "Data", "Census-gate decisions and split rules"),
  ("etl/selection.py", "python", "Data", "Hash-threshold sampler and per-bucket targets"),
  ("etl/header_feats.py", "python", "Data", "Header features and JPEG quality, without decoding"),
  ("etl/views.py", "python", "Data", "The C, N and R views"),
  ("etl/shard.py", "python", "Data", "Per-shard worker: index every row, decode kept rows, write views"),
  ("etl/stream.py", "python", "Data", "Streaming driver: download, dispatch, manifest, resume"),
  ("etl/census.py", "python", "Data", "Census tables of the training split"),
  ("etl/contact_sheet.py", "python", "Data", "Visual check of a generator string"),
  ("etl/make_splits.py", "python", "Data", "The 16 split files, dev split, hold-back and leakage check"),
  ("scripts/mount_nvme.sh", "bash", "Data", "Mount the instance store"),
  ("scripts/run_etl.sh", "bash", "Data", "Run one ETL pass or pool"),
  ("scripts/stage_data.sh", "bash", "Data", "Copy views to the NVMe drive before training"),
  ("scripts/gpu_run.sh", "bash", "Data", "Queue a command behind the shared GPU lock"),
  ("scripts/wait_pid.sh", "bash", "Data", "Wait for another process to finish"),
  ("configs/train_base.yaml", "yaml", "Modeling", "Training settings shared by every run"),
  ("data/memmap_dataset.py", "python", "Modeling", "Memory-mapped loader joining split files and the index"),
  ("data/gpu_aug.py", "python", "Modeling", "GPU crop, flip and JPEG; evaluation transforms"),
  ("data/standin.py", "python", "Modeling", "Synthetic store with the same layout, for tests"),
  ("models/backbones.py", "python", "Modeling", "ResNet-50 and ConvNeXt-T from timm"),
  ("models/heads.py", "python", "Modeling", "Two-head detector and its loss"),
  ("models/runs.py", "python", "Modeling", "AUROC, dev threshold, prediction, run directories"),
  ("train.py", "python", "Modeling", "Training loop"),
  ("evaluate.py", "python", "Modeling", "Test sets, JPEG sweep and format flip"),
  ("inference.py", "python", "Modeling", "Inference API used by the app"),
  ("scripts/run_experiments.sh", "bash", "Modeling", "Queue of every experiment"),
  ("analysis/run_catalog.py", "python", "Analysis", "Finished runs and their files"),
  ("analysis/metrics.py", "python", "Analysis", "Per-generator and per-family metrics with bootstrap CIs"),
  ("analysis/transfer_matrix.py", "python", "Analysis", "Transfer matrix, leave-one-out gaps, style ablation"),
  ("analysis/shortcut_baseline.py", "python", "Analysis", "Header-only classifier"),
  ("analysis/attribution.py", "python", "Analysis", "Attribution and open-set analysis"),
  ("analysis/figures.py", "python", "Analysis", "Report figures"),
  ("analysis/make_mock_run.py", "python", "Analysis", "Synthetic runs for building and testing the analysis"),
  ("app/Home.py", "python", "App", "Streamlit app: home page"),
  ("app/app_utils.py", "python", "App", "Run selection, live predictions, reading analysis outputs"),
  ("app/pages/1_Detect.py", "python", "App", "Detect page"),
  ("app/pages/2_Shortcut_lens.py", "python", "App", "Shortcut lens page"),
  ("app/pages/3_Stress_test.py", "python", "App", "Stress test page"),
  ("app/pages/4_Results.py", "python", "App", "Results page"),
  ("requirements.txt", "text", "all", "Python packages"),
  ("requirements-app.txt", "text", "App", "Packages of the Streamlit app"),
)

#let lines-of(path) = read("../Code/" + path).split("\n").len() - 1

#align(center)[
  #set par(justify: false)
  #text(15pt, weight: "bold", hyphenate: false)[Code appendix: Cross-Generator Generalization in AI-Generated
    Image Detection]
  #v(4pt)
  Final group project report, DATS 6303 Deep Learning and Fundamentals of AI, Group 2 \
  Fahad Aloqayli, Muhannad Alhamoudi and Alexander D. Silberman
]

This appendix lists the source code of the project, file by file, in the order in which it runs: shared
contracts, the data pipeline (Data role), training, evaluation and inference (Modeling role), and the
analysis and Streamlit app (Analysis and App role). Each file is documented by its own module docstring and
comments. The listings are read from the repository's `Code/` folder when this document is compiled, so they
are exactly the code that produced the report. The 134 unit tests in `Code/tests/` and the execution record
`Code/VALIDATION.md` are not listed; they are in the repository.

#table(
  columns: (auto, auto, 1fr, auto),
  align: (left, left, left, right),
  stroke: none,
  table.hline(),
  table.header([File], [Role], [Purpose], [Lines]),
  table.hline(stroke: 0.5pt),
  ..files.map(((path, lang, role, purpose)) => (
    text(8.5pt, raw(path)), text(8.5pt, role), text(8.5pt, purpose), text(8.5pt, str(lines-of(path))),
  )).flatten(),
  table.hline(stroke: 0.5pt),
  [*Total*], [], [], [*#files.map(f => lines-of(f.at(0))).sum()*],
  table.hline(),
)

#for (path, lang, role, purpose) in files {
  v(6pt)
  heading(level: 1, raw("Code/" + path))
  text(9pt, style: "italic")[#role: #purpose]
  raw(read("../Code/" + path), lang: if lang == "text" { none } else { lang }, block: true)
}
