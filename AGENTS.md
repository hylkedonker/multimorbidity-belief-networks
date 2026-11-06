# Agent & Developer Guidelines

## Naming & Organization Convention

Reusable model code lives in the installable package `src/omninomial_belief_net/`. Pipeline tasks, assets, and artifacts share one name: a zero-padded sequence number plus a short descriptive slug, usually a verb and an object (`<NN_slug>`).

```
.
├── src/omninomial_belief_net/ # Installable package (`omninomial-belief-net`)
├── analysis/                  # Tasks: executable scripts and notebooks in pipeline order
│   ├── 01_classify.ipynb
│   ├── 02_baseline.py
│   ├── ...
│   ├── 09_figures.py
│   ├── 10_dial.py
│   ├── 11_dial_figures.py
│   ├── 12_task.py
│   ├── 13_sensitivity_analysis.ipynb
│   └── 14_annotate.ipynb
├── assets/                    # Static (read-only) input files
└── artifacts/                 # Task outputs organized by matching task subfolder
    ├── 01_classify/
    ├── 09_figures/
    ├── 10_dial/
    ├── 11_dial_figures/
    ├── 12_task/
    ├── 13_sensitivity_analysis/
    └── 14_annotate/
```

- **Tasks (`analysis/<NN_slug>.{py,ipynb}`):** Numbered sequentially so execution order is lexicographical. Inserting or reordering a step renumbers all subsequent tasks and their matching `assets/<NN_slug>/` and `artifacts/<NN_slug>/` folders.
- **Assets (`assets/<NN_slug>/...`):** Read-only static inputs consumed by a task.
- **Artifacts (`artifacts/<NN_slug>/...`):** Outputs produced by `<NN_slug>` (checkpoints, TSV summaries, publication figures) and consumed by downstream tasks.

## Code & Figure Standards

- **Fail fast on assumptions:** Data analyses are not production services. State invariants with `assert` and fail loudly rather than catching hypothetical corner cases.
- **Docstrings:** Use Google-style docstrings. Put types in type annotations, not in docstring argument descriptions. Enclose symbols in a single pair of backticks (e.g., `x_train`).
- **Publication figures:** Export vector formats (`.pdf`, `.svg`, `.eps`) alongside `.png`. Size figures near the PMLR text width (`6.0`–`6.8` in) with `8`–`10` pt typography so rendered text aligns with the LaTeX manuscript font size.
