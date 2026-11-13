---
version: alpha
name: Tugas Besar 2 IF3070 Figures
description: Shared visual rules for every figure, video, and table in the notebook and the report.
colors:
  scratch: "#2563EB"
  sklearn: "#F97316"
  reference: "#64748B"
  positive: "#DC2626"
  negative: "#16A34A"
  background: "#FFFFFF"
  text: "#1E293B"
typography:
  title:
    fontFamily: DejaVu Sans
    fontSize: 14pt
    fontWeight: 700
  axis-label:
    fontFamily: DejaVu Sans
    fontSize: 11pt
  tick:
    fontFamily: DejaVu Sans
    fontSize: 9pt
figure:
  single: 8x5 in
  wide: 12x5 in
  dpi: 150
components:
  comparison-bar:
    scratchColor: "{colors.scratch}"
    sklearnColor: "{colors.sklearn}"
  identity-line:
    color: "{colors.reference}"
    lineStyle: dashed
  confusion-matrix:
    colormap: Blues
---

## Overview

This project has no user interface. The visual rules cover plots, the tree image, the Naive Bayes graph, and the log-loss video, so five people produce figures that look like one report. The website schema is adapted: `rounded` and `spacing` are replaced by `figure`.

## Colors

- `{colors.scratch}` for every from-scratch model, in every figure.
- `{colors.sklearn}` for every scikit-learn model.
- `{colors.reference}` for reference lines such as the identity line and the zero-residual line.
- `{colors.positive}` and `{colors.negative}` for the two classes. Use them only for classes.
- `{colors.background}` for the figure background and `{colors.text}` for all text.

## Typography

Use the matplotlib default font, DejaVu Sans, with the `title`, `axis-label`, and `tick` sizes. Every figure has a title, labeled axes with units where they exist, and a legend when it shows more than one series.

## Layout

Use `figure.single` for one plot and `figure.wide` for two plots side by side, with the from-scratch model on the left and scikit-learn on the right. Save at `figure.dpi`.

Save files as `output/<task>/<algorithm>_<content>.<ext>`, where `<task>` is `classification` or `regression`. Example: `output/regression/linreg_residuals.png`.

## Elevation & Depth

Not used. Figures are flat, with no shadows and no 3D effects.

## Shapes

In the tree image and the Naive Bayes graph, draw decision and feature nodes as rectangles and class or leaf nodes as ellipses.

## Components

- `comparison-bar` shows one metric for a from-scratch model next to its scikit-learn counterpart.
- `identity-line` marks perfect prediction in predicted-versus-actual plots and zero in residual plots.
- `confusion-matrix` uses one sequential colormap and prints the count in every cell.

## Do's and Don'ts

- **Do** — Keep one color per role across all figures, so blue always means from-scratch.
- **Do** — Report the same metric with the same number of decimals in a table and in its figure.
- **Don't** — Use red and green for anything except the two classes.
- **Don't** — Paste a screenshot of a notebook cell into the report. Save the figure to `output/` and insert that file.
