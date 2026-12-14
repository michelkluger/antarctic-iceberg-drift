# Build: 5-slide talk deck, "Antarctic iceberg drift" (deadline: today 14:45 Swiss time)

The talk is a 10-min "project of your choice" in a job interview, in front of data scientists, starting 15:00.
They want to see both ML and engineering/ops challenges. Few slides, very little text, big pictures.

## Output
- ONE self-contained file: C:/Users/miche/iceberg-drift/talk/deck.html (images embedded as base64 or relative paths in the same folder).
- Arrow keys / click to change slides; 16:9; looks right fullscreen in Edge (screen-shared on Zoom).
- Light background, one accent colour (green #2f6b3a works with the map), system sans-serif, huge numbers.
- Max ~15 words of text per slide, plus a title. No bullet walls, no speaker notes.
- Check it: open it in headless Edge (playwright, channel="msedge"), screenshot every slide, look at them.
  No Python on PATH: use  uv run --no-project --python 3.13 --with playwright python -I script.py

## Assets (already in C:/Users/miche/iceberg-drift/talk/)
- raw.png: every iceberg track 1978-2026, coloured by year (purple = old, yellow = recent).
- arrows.png: learned drift field (arrows + shading = drift speed).
- cloud_0.png ... cloud_4.png: the map with 200 simulated paths from one drop point.
  Use cloud_1.png: the cloud travels 515 km along the coastal current in 60 days (best one). Backup: cloud_2.png (349 km).
- Live dashboard (link on last slide): https://michelkluger.github.io/antarctic-iceberg-drift/forces/

## Slides
1. **Where will this iceberg be in 30 days?**
   Image: raw.png (large). Small line: "48 years of satellite tracks · 155k daily positions · 285 icebergs". Name: Michel Kluger.
2. **Learn the equation, not a black box**
   Image: arrows.png. Show the equation big:  dv = F(x) dt − Γ v dt + noise,  dx = v dt
   Three tiny tags: "F = 237 smooth bumps" · "velocity memory ≈ 2.5 days" · "Stochastic Force Inference (SFI)".
3. **Tested on years it never saw**
   Left: cloud_1.png (caption: "200 possible paths, 60 days"). Right: horizontal bar chart (HTML/SVG, thin bars, value at bar end):
   Stays put 93 km · Sparse model (13 terms) 72 km · **This model 70 km** (accent colour) · + known winds 68 km.
   Under it: "Trained 1978–2013 · 377 forecasts of 55 icebergs, 2014–2017 · 90% area holds 88% of real positions".
4. **Engineering: measure first**
   Four big-number tiles:
   "16 GB → crash" (first full run) · "63× faster sparse search, same answer" · "5× faster scoring" · "< 1 s: 200 paths × 365 days in the browser".
   One small line: "Profiled, fixed, benchmarked; patches + repro guide handed to the library author."
5. **What's next**
   Three short lines: "Only 25% better than 'stays put': eddies and grounding remain" ·
   "Compare with a physics drift model" · "Paper draft in progress".
   Big link/QR-style text: the live dashboard URL.

## Facts (don't invent others)
- Data: BYU/NASA scatterometer iceberg database, 154,645 daily positions, 285 icebergs, 1978–2026.
- Model: underdamped SFI, model-free preset, 237 Gaussian drift bumps (400 km spacing), 2x2 friction, noise.
- 30-day median error on 2014–2017: 69.7 km (stays put 93 km); 90% area holds 88%.
- PASTIS sparse model: 13 bumps, 72.3 km, 90% area holds 98% (too wide). Known winds: 68.2 km. Ocean-model currents: no better.
- Do NOT mention "SFI-private" or anything from the private repo.
