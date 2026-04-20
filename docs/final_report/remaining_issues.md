# Final Report — Remaining Issues

> Issues already fixed: dataset resplit, per-class F1, full robustness table,
> dual latency figures, quantization cost, fast adaptation result, AL cold-start
> explanation, T1 F1/accuracy divergence, Specter2 claim removed.

---

## 🟡 Moderate (Still Open)

### M1 — No Hyperparameter Sweep Summary
`results/sweep_results.json` (~65 KB) exists but is never referenced.
The report only says "optimal hyperparameters identified by grid search."
**Fix:** Add a sentence or small table in §3.1 listing the key selected values
(LR = 3e-5, Focal γ = 2.0, dropout = 0.3/0.2) and what alternatives were rejected.

### M2 — HITL Flag-Rate Cost Not Quantified
§5.1 states ~35% of a 60-sample batch is flagged but never gives the human-time
cost. M4 report estimates ~5.8 min per 100 citations (at 10 s/sample).
**Fix:** Add one sentence with the cost estimate to §5.1.

---

## 🟢 Minor (Low Priority)

### Mi1 — Milestone Summary Table Duplicated
Table in §3.3 and narrative in §6.3 carry virtually the same content.
**Fix:** Remove §3.3 table, fold into §3.2 progress narrative.

### Mi2 — No Figures Embedded
Six result plots exist in `results/` but neither `.md` nor `.tex` embeds them:
- `learning_curve.png`
- `cl_metric_plot.png`
- `al_efficiency_plot.png`
- `robustness_curve.png`
- `cl_efficiency_plot.png`
- `monitoring_dashboard.png`

**Fix:** Embed at minimum learning curve + CL trajectory in the `.tex` version.

### Mi3 — Limitations Section Is Near-Verbatim From M4
§7 maps almost 1-for-1 to M4 "Remaining Limitations."
**Fix:** Rewrite as cross-milestone synthesis (e.g., "Milestone 1 identified
partial abstract coverage; four milestones later, this remains the binding
constraint on key-citation F1").

### Mi4 — No Published Baseline / SOTA Comparison
0.7068 macro F1 is not contextualized against published work.
The binary key/not-key task has no direct published benchmark — that fact
itself should be stated in §1 or §7.

### Mi5 — Missing References (Markdown version)
- SciCite dataset paper (Cohan et al., 2019) is cited in LaTeX but missing
  from the Markdown reference list (§8).
- Semantic Scholar / OpenAlex APIs (abstract enrichment) are uncited in both.

---

## Conditional (Pending ACT2 / MTL Experiments)

If ACT2 / multi-task learning experiments yield significant improvements,
add a new §3.5 or §6.4 section documenting:
- ACT2 dataset description (size, label space, class balance)
- Multi-task architecture (dual-head: influence binary + function 6-class)
- Training results vs. SciCite-only baseline
- Whether MTL on ACT2 improves key-citation F1 gap
