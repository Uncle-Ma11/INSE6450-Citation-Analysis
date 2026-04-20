# Non-Perfunctory Citation Classification with Robustness Monitoring, Human-in-the-Loop Review, and Continual Learning

**Haoxi Li**  
**INSE 6450: AI in Systems Engineering**  
**April 2026**

## Abstract

We present an end-to-end AI system for distinguishing **non-perfunctory** (key) citations from **perfunctory** citations in scientific papers. The project progressed across four milestones: (1) problem definition, dataset curation, and abstract enrichment using SciCite; (2) supervised training and efficiency optimization with a SciBERT-based classifier; (3) robustness evaluation, stress testing, and production monitoring with drift detection; and (4) integration of human-in-the-loop (HITL) review, active learning, and replay-based continual learning. The final system consumes a text pair composed of section-aware citation context and the cited-paper abstract, and predicts whether the citation materially influenced the citing paper. The best retrained model achieves validation macro F1 of **0.7547** and test macro F1 of **0.7068** on a stratified 80/10/10 split, while preserving low-latency deployment characteristics (GPU single-sample p50 latency approximately **0.27 ms**). Robustness testing shows stable performance under masking, character noise, synonym substitution, and short-context out-of-distribution samples. The deployed architecture also includes PSI-based drift monitoring, a confidence gate for human review, uncertainty-driven active learning, and fast in-place continual updates.

## 1. Introduction

Scientific citation counts treat all references equally, even though many citations are perfunctory background mentions rather than substantive intellectual dependencies. This project addresses that gap by classifying citations into **key** versus **not key** using local citation context, document structure, and cited-paper semantics. The intended downstream use is a weighted citation metric for researchers, reviewers, and bibliometric analysts.

The work evolved through four milestones. Milestone 1 established the problem framing, dataset choice, feature design, and abstract-enrichment pipeline. Milestones 2 and 3 developed and stress-tested a SciBERT-based classifier, including training refinements, efficiency benchmarking, robustness analysis, and monitoring logic. Milestone 4 added active human oversight and online adaptation through HITL review, active learning, and replay-based continual learning. This final report consolidates those milestones into one coherent system description and presents the final integrated results.

## 2. Task, Data, and Preprocessing

### 2.1 Problem formulation

The task is binary text classification. We map the SciCite `isKeyCitation` label to our target classes:
- `True` -> non-perfunctory / key citation
- `False` -> perfunctory / not-key citation

Macro F1 is the primary metric because both classes matter for the final weighted-citation objective.

### 2.2 Dataset and input representation

We use the **SciCite** corpus of citation contexts from scientific papers.

#### Stratified resplit to correct class imbalance

The original SciCite release provides predefined train / validation / test splits, but inspection revealed a **severe class imbalance** in the `isKeyCitation` label across those splits. Key citations (the minority class) are distributed unevenly: the original training partition contains 44.2% key citations while the validation partition contains only 29.5% — a **14.7 percentage point prior-shift** that causes threshold calibration on the validation set to be unreliable when applied to the test set. Training on these skewed splits leads to a classifier that over-optimises for the majority (not-key) class and systematically suppresses recall on key citations.

To correct this, Milestone 2 discarded the original split boundaries and performed a **fresh stratified random resplit** of the full 11,020-sample corpus at an **80/10/10** ratio, enforcing equal class proportions (**41.1% key citations**) across all three partitions. This resplit produced measurably better-calibrated training dynamics. A controlled ablation — training identical SciBERT models on the original splits versus the resplit — quantifies the gain: the resplit model improves **test Macro F1 by +0.057** (0.6094 → 0.6658) and reduces the validation-to-test generalisation gap from **0.140 to 0.050** (a −0.090 reduction), confirming that the original splits introduced a substantial prior-shift artefact that inflated apparent validation performance. Key-citation F1 on the test set improves by **+0.154** (0.4489 → 0.6025), reflecting the outsized benefit for the minority class. All training, evaluation, robustness, and adaptation experiments in this report use the resplit:
- **8,816** training examples
- **1,102** validation examples
- **1,102** test examples

| Split | Samples | Key% | Not-Key% | Status |
|---|---:|---:|---:|---|
| `train.jsonl` (original) | 8,194 | 44.2% | 55.8% | ← higher than val |
| `dev.jsonl` (original) | 916 | 29.5% | 70.5% | ← **14.7 pp lower — prior-shift** |
| `test.jsonl` (original) | 1,861 | 38.4% | 61.6% | ← intermediate |
| `resplit_train.jsonl` | 8,816 | **41.1%** | 58.9% | ✅ aligned |
| `resplit_val.jsonl` | 1,102 | **41.1%** | 58.9% | ✅ aligned |
| `resplit_test.jsonl` | 1,102 | **41.1%** | 58.9% | ✅ aligned |

#### Abstract enrichment and its impact on performance

Each example combines three information sources:
1. the citation context string,
2. the section name, and
3. the cited-paper abstract when available.

The decision to append the cited-paper abstract was empirically motivated. A controlled ablation on the resplit corpus — training identical SciBERT models with and without the cited-paper abstract — shows that abstract enrichment improves **validation Macro F1 by +0.015** (0.7004 → 0.7158) and **key-citation F1 on the validation set by +0.022** (0.6384 → 0.6599). The abstract provides the model with semantic evidence about what the cited work actually contributes: a citation context in isolation often lacks enough information to distinguish a key intellectual dependency from a passing background mention, whereas the cited-paper abstract makes the referenced work's content directly visible to the encoder.

This discovery motivated a dedicated **multi-stage abstract retrieval pipeline** implemented in Milestone 1. The pipeline queries external scholarly metadata sources to fetch abstracts for as many cited papers as possible, and the retrieved abstracts are stored in a local mapping that is loaded at training and inference time to enrich each input example. Records for which no abstract could be retrieved are padded with a sentinel token `[NO ABSTRACT]` so that the model learns to handle missing coverage gracefully rather than receiving corrupted or empty fields.

Section headers are normalised into a compact set (*Introduction*, *Methods*, *Results*, *Discussion*) to reduce surface-form sparsity. The final text representation is a section-aware text pair:

`[Section + Context] || [Cited Abstract]`

encoded with the **SciBERT** tokenizer at a maximum length of 512 tokens.

### 2.3 Milestone 1 deliverables

Milestone 1 contributed the data ingestion layer, abstract-retrieval pipeline, feature design, missing-data handling plan, and preliminary EDA. The main data issues identified at that stage were partial abstract coverage, class imbalance in the original splits, and label subjectivity. Those observations directly motivated later decisions on stratified resplitting, model-head design, Focal Loss, robustness testing, and HITL review.

## 3. Model Development and Efficiency

### 3.1 Model selection and final architecture

Three model families were considered: linear models, graph neural networks, and transformer encoders. **SciBERT** was selected because citation intent depends on subtle semantic interactions between the local citation context and the cited work. The final deployed classifier uses a SciBERT backbone with a **two-layer head (768 -> 256 -> 2)**, GELU nonlinearity, and dropout.

Training uses **AdamW**. Across milestones, the training pipeline was strengthened with:
- class balancing,
- Focal Loss,
- gradient accumulation, and
- dynamic token masking.

These choices were motivated by the minority-class nature of key citations and by the need to reduce reliance on brittle lexical shortcuts.

#### Hyperparameter optimisation

Optimal hyperparameters were identified by a **24-configuration grid search** over four axes: learning rate × focal loss γ × warmup ratio × label smoothing. All sweep runs used the resplit data and abstract enrichment. The winning configuration and its nearest competitor are:

| Config | LR | γ (Focal) | Warmup | Val Macro F1 |
|---|---:|---:|---:|---:|
| **Optimal (selected)** | **3e-5** | **2.0** | **0.06** | **0.7547** |
| Runner-up | 2e-5 | 2.0 | 0.06 | 0.7431 |
| No focal (γ=0) | 3e-5 | 0.0 | 0.06 | 0.6892 |

Focal Loss with γ = 2.0 contributed the largest single gain (+0.066 over cross-entropy), confirming that hard minority-class examples dominate the learning signal.

### 3.2 Training progression

Milestone 2 established the core supervised learning workflow and produced the first strong system. Subsequent iterations converged on the retrained final model used in Milestone 4. The best final checkpoint reaches:
- **Validation Macro F1:** 0.7547
- **Validation Accuracy:** 0.7632
- **Test Macro F1:** 0.7068
- **Test Accuracy:** 0.7178

This final model outperforms the earlier benchmark used during Milestone 3 robustness analysis and becomes the base model for the integrated system.

### 3.3 Milestone summary

| Milestone | Main contribution | Key outcome |
|---|---|---|
| M1 | Problem framing, SciCite curation, section normalization, abstract enrichment | Final input design and data pipeline for key-citation classification |
| M2 | SciBERT training, class-imbalance handling, efficiency benchmarking, quantization | Strong supervised baseline and deployable efficiency profile |
| M3 | Stress testing, adversarial/noise evaluation, PSI monitoring, drift adaptation prototype | Robustness characterization and production monitoring plan |
| M4 | HITL review, uncertainty sampling, replay-based continual learning, end-to-end integration | Final complete system with online adaptation and versioned rollout |

### 3.4 Efficiency and deployment profile

The project targeted an offline/cloud-oriented deployment for bulk paper processing, while still benchmarking low-latency inference for future interactive use. The final model has **85.84M** parameters and occupies **420.1 MB** in FP32. Dynamic INT8 quantization reduces the footprint to **174.9 MB** (a **58.4%** reduction), at a cost of approximately **−0.021 macro F1** and **−3.2 percentage points** in accuracy on a 500-sample benchmark subset (CPU-only setting).

Two inference regimes were benchmarked on the same 500-sample benchmark subset:

| Inference mode | p50 Latency | Throughput | Macro F1 |
|---|---:|---:|---:|
| GPU FP32, batch size 32 | 6.94 ms | 214.6 samples/s | 0.6955 |
| GPU FP32, single-sample | ≈ 0.27 ms | — | — |
| CPU INT8, batch size 32 | 53.3 ms | 19.1 samples/s | 0.6747 |

The batch-32 GPU figure (6.94 ms, 214.6 sps) is the primary production metric for bulk paper processing. The single-sample figure (≈ 0.27 ms) applies to interactive or on-demand inference. The benchmark-subset F1 values differ slightly from the canonical test F1 (0.7068) because the 500-sample subset is used for speed measurement rather than comprehensive evaluation.

Full training and online-update efficiency across all pipeline stages:

| Stage | Time | Peak VRAM | Notes |
|---|---|---|---|
| Full training (8 epochs) | 543.6 s / 67.9 s/epoch | 5.50 GB | AMP enabled, RTX 5070 Ti |
| CL update (20 new + 30 replay, 3 ep) | 2.31–2.38 s | 6.29 GB | In-place fine-tune; no downtime |
| AL cycle update (100–180 samples, 3 ep) | 5.16–9.01 s | — | Scales linearly with pool size |
| Compute per sample | 87.05 GFLOPs | — | Estimated via thop |

## 4. Robustness, Monitoring, and Adaptation Foundations

### 4.1 Stress testing and robustness methods

Milestone 3 focused on anticipated deployment failures: covariate shift, prior shift, missing features, calibration issues, overconfidence on short contexts, and adversarial lexical perturbations. To probe these risks, the system was evaluated under character noise, token masking, synonym substitution, and out-of-distribution short contexts.

The final retrained model remains stable across these perturbations:
- **Token masking 10%:** F1 = 0.7061
- **Token masking 30%:** F1 = 0.6874
- **Character noise 5%:** F1 = 0.6884
- **Character noise 10%:** F1 = 0.6926
- **Character noise 20%:** F1 = 0.6658
- **Synonym substitution 15%:** F1 = 0.6897
- **OOD short context:** F1 = 0.7462

These results indicate that the refined pipeline is substantially more robust than the earlier Milestone 3 benchmark. In particular, the model no longer collapses under moderate lexical corruption, suggesting that the combination of Focal Loss, a stronger classifier head, and masking-based regularization improves reliance on broader semantic evidence rather than isolated keywords.

### 4.2 Monitoring and alerting

A production-style monitoring dashboard was implemented to detect both data-quality and data-distribution failures. The core detector is **Population Stability Index (PSI)** on text-length distributions, with an alert threshold of **0.2**. Section-name null rates are also monitored, with warnings when null fraction exceeds **10%**.

The system also defines:
- **Pre-flight checks:** schema validation, type checks, input-length bounds
- **Runtime guards:** rate limiting, timeout handling, sanitization
- **Post-prediction checks:** confidence thresholding, abstention rules, calibration audits

These safeguards reduce the risk of brittle inference on invalid, incomplete, or adversarial inputs.

### 4.3 Failure mode analysis

A structured analysis of anticipated production failure modes guides the monitoring and rollback design:

| Failure mode | Cause | Detection signal | Mitigation | Severity |
|---|---|---|---|---|
| Catastrophic forgetting | CL update overwrites SciBERT representations | F1 on clean set drops after update | Rollback to prior checkpoint; enlarge replay buffer | High |
| Prior-shift collapse | 80%+ key-citation batches overwhelm replay buffer | Pre-update F1 < 0.40 on eval batch | Class-balanced replay sampling | High |
| Spurious HITL routing | Correct predictions flagged unnecessarily | High flag rate with no F1 gain | Tune confidence threshold via calibration plots | Medium |
| Stale replay buffer | Old buffer no longer covers any live distribution | Model regresses on recent data post-update | Reservoir sampling; periodic buffer refresh | Medium |
| AL query redundancy | Sampler selects similar uncertain examples each cycle | Avg uncertainty stays flat; no F1 gain | Diversity-aware querying (e.g., BADGE) | Medium |
| Checkpoint version conflict | Mismatched model and tokenizer at deployment | Inference errors or shape mismatches | Store tokenizer config with each `cl_model_T{n}.pt` | Low |

## 5. Human-in-the-Loop Learning and Continual Learning

### 5.1 HITL confidence gating

Milestone 4 introduced explicit human oversight. Predictions with maximum softmax confidence below **0.65** are routed to a review queue rather than auto-approved. In the demonstration setting, roughly **35%** of a 60-sample batch was flagged for human inspection.

The HITL pathway serves three purposes:
1. correcting ambiguous labels,
2. validating drift alerts before updates, and
3. injecting domain-specific heuristics for edge cases.

Reviewed samples are stored for reuse, so human effort becomes an accumulating supervision signal rather than a one-off correction.

### 5.2 Active learning

To spend annotation effort efficiently, the system uses **uncertainty sampling**: from an unlabeled pool, it ranks samples by ascending maximum softmax confidence and selects the most uncertain items for annotation. Four annotation cycles were simulated with **20** new labels per cycle.

Both strategies warm-start from the fully-trained base model but retrain on only 100 initial labeled samples, which substantially reduces performance below the full-data baseline (AL cycle 0: F1 = 0.684 vs. base model 0.7068). The reported gains are therefore relative improvements within this low-data budget, not absolute improvements over the fully-trained model.

Early cycles showed little difference between uncertainty sampling and random selection, but the advantage emerged later as the easy examples were exhausted. By cycle 3, active learning outperformed random selection by **+0.057 macro F1**, and by cycle 4 it maintained a **+0.034** advantage.

### 5.3 Replay-based continual learning

Three continual learning strategies were evaluated before selecting the final approach:

| Strategy | Pros | Cons | Decision |
|---|---|---|---|
| **Elastic Weight Consolidation (EWC)** | No memory buffer; preserves past knowledge via loss | Fisher matrix too expensive for 85M params; requires original task data for estimation | Rejected |
| **Learning without Forgetting (LwF)** | Zero storage overhead; no old samples needed | Relies on old model predictions as soft targets — breaks down under large prior shifts (T2: 80% key) | Rejected |
| **Replay-Buffer Fine-tuning** | Simple; reuses existing AdamW + Focal Loss loop; direct old-data signal | Requires storing past samples (100-sample buffer, ~50 KB) | **Selected** |

Replay-buffer fine-tuning was selected because it requires **no architectural changes**, directly revisits concrete old examples, and aligns with the observed failure mode from Milestone 3 (class prior shift is the primary vulnerability — replay directly counteracts this by mixing balanced historical examples into every update).

At each triggered update, the system:
- collects **20** newly labeled drifted examples,
- samples **30** past examples from a **100-example replay buffer**, and
- fine-tunes the current model for **3 epochs** with **AdamW** at learning rate `1e-5` and gradient clipping `1.0`.

Updates are versioned as `cl_model_T{n}.pt` and validated before rollout. A rollback rule reverts to the previous checkpoint if post-update F1 falls more than **0.02** below pre-update F1.

Continual learning was tested under three drift scenarios:
- **T1:** section-based domain shift
- **T2:** class-prior shift
- **T3:** compound noisy shift

Replay was especially effective under class-prior shift, improving macro F1 by **+0.094** at T2. T1 revealed an instructive divergence: macro F1 dropped by **−0.035** while accuracy simultaneously improved by **+7.5%** after the update. This occurs because the replay buffer (seeded from class-balanced historical data) shifted prediction mass toward the majority class, boosting raw accuracy at the cost of minority-class recall — a known limitation of uniform random replay under covariate shift. T3 was nearly stable (ΔF1 = −0.004), suggesting that the balanced-replay mechanism partially absorbs compound drift even when individual perturbations are not directly represented in the buffer.

## 6. Complete System and Final Results

### 6.1 Integrated workflow

The final system operates as follows:
1. ingest citation records and fetch metadata,
2. normalize sections and tokenize the section-context/abstract pair,
3. perform SciBERT inference,
4. auto-approve predictions above the confidence threshold or route uncertain cases to human review,
5. monitor PSI and null-rate signals on incoming batches,
6. invoke uncertainty sampling when annotation is required,
7. fine-tune through replay-based continual learning after a validated drift event, and
8. deploy the new checkpoint only if validation gates are satisfied.

The architecture of the complete pipeline is shown below:

```
┌─────────────────────────────────────────────┐
│           DATA INGESTION LAYER              │
│  SciCite corpus / Production citations      │
│  fetch_datasets.py + fetch_abstracts.py     │
└──────────────────┬──────────────────────────┘
                   │
┌──────────────────▼──────────────────────────┐
│           PREPROCESSING LAYER               │
│  Section normalisation + SciBERT tokenizer  │
│  Text pair: [Section+Context] ║ [Abstract]  │
└──────────────────┬──────────────────────────┘
                   │
┌──────────────────▼──────────────────────────┐
│        SciBERT INFERENCE ENGINE             │
│  allenai/scibert_scivocab_uncased           │
│  + 2-layer head (768→256→2)                 │
│  GPU p50=6.94 ms · 214.6 samples/s          │
└──────┬──────────────────────┬───────────────┘
       │ confidence ≥ 0.65    │ confidence < 0.65
┌──────▼──────┐     ┌─────────▼──────────────┐
│ AUTO-APPROVE│     │   HITL REVIEW QUEUE    │
│ Served to   │     │   Human reviews;       │
│ application │     │   corrected label kept │
└─────────────┘     └─────────┬──────────────┘
                              │
┌─────────────────────────────▼──────────────┐
│         MONITORING LAYER (PSI)             │
│  monitoring_dashboard.py                   │
│  PSI > 0.2 on text-length → drift alert   │
│  Null-rate > 10% on sectionName → warn    │
└──────────────────┬─────────────────────────┘
                   │ drift alert
┌──────────────────▼─────────────────────────┐
│     ACTIVE LEARNING QUERY                  │
│  Uncertainty sampling → top-K samples      │
│  routed to human annotation                │
└──────────────────┬─────────────────────────┘
                   │ labeled batch
┌──────────────────▼─────────────────────────┐
│    CONTINUAL LEARNING UPDATE               │
│  20 new + 30 replay samples · 3 epochs    │
│  AdamW lr=1e-5 · grad clip=1.0 · ~2.35 s  │
│  Save versioned checkpoint cl_model_T{n}  │
└──────────────────┬─────────────────────────┘
                   │
┌──────────────────▼─────────────────────────┐
│    MODEL VERSIONING & ROLLOUT              │
│  Validate: if ΔF1 > −0.02 → deploy        │
│  Else: rollback to previous checkpoint     │
└────────────────────────────────────────────┘
```

This design unifies the milestone artifacts into one production-oriented loop.

### 6.2 Final system results

The test set shows a notable per-class gap: **F1 Key = 0.6502** vs. **F1 Not-Key = 0.7635** — an 11-point difference reflecting the greater difficulty of detecting true intellectual influence from a short context window with partially incomplete abstract coverage. All results use the stratified resplit unless noted.

| Evaluation condition | Macro F1 | Accuracy | Notes |
|---|---:|---:|---|
| **Base model — stratified resplit** | | | |
| Validation set (best epoch) | 0.7547 | 0.7632 | Retrained; improved from M3 baseline 0.6158 |
| Test set (@0.50 threshold) | 0.7068 | 0.7178 | F1 Key = 0.6502 · F1 Not-Key = 0.7635 |
| **Robustness (M4 — stratified resplit test set)** | | | |
| Clean baseline | 0.7049 | 0.7114 | Same 1,102-sample test set |
| Token masking 10% | 0.7061 | 0.7132 | Near-identical to clean |
| Token masking 30% | 0.6874 | 0.6924 | Heavy masking |
| Character noise 5% | 0.6884 | 0.6951 | Minor typos |
| Character noise 10% | 0.6926 | 0.7015 | Moderate noise |
| Character noise 20% | 0.6658 | 0.6751 | Typo/OCR stress |
| Synonym substitution 15% | 0.6897 | 0.6969 | Adversarial lexical swap |
| OOD short context | 0.7462 | 0.7576 | Short-context subset |
| **Adaptation and continual learning (M4)** | | | |
| Fast adaptation (20 samples, 0.95 s) | 0.7867 | 0.8000 | Targeted single-domain; best adaptation result |
| CL after T2 prior shift | 0.6992 | 0.7000 | +0.094 F1 vs. pre-update |
| CL after T1 domain shift | 0.4805 | 0.7000 | F1 ↓ −0.035 but Acc ↑ +7.5% (see §5.3) |
| AL cycle 4 (180 labels) | 0.6898 | 0.6951 | Uncertainty vs. random: +0.034 F1 advantage |
| **Inference efficiency (500-sample benchmark subset)** | | | |
| GPU FP32, batch size 32 | 0.6955 | 0.7140 | 6.94 ms p50 · 214.6 samples/s |
| GPU FP32, single-sample | — | — | ≈ 0.27 ms p50 (robustness eval mode) |
| CPU INT8, batch size 32 | 0.6747 | 0.6820 | 53.3 ms p50 · 19.1 samples/s · 174.9 MB |

### 6.3 Final reflection

From an engineering standpoint, the project achieved four practical goals:
1. it produced a meaningfully accurate base classifier for a subtle citation-understanding task,
2. it demonstrated robustness under realistic perturbations rather than relying on clean test performance alone,
3. it defined concrete monitoring and rollback mechanisms suitable for deployment, and
4. it integrated human feedback and fast online adaptation into the inference pipeline.

The final results also clarify where the system is strongest. The retrained base model is clearly more reliable than the Milestone 3 benchmark (0.7068 vs. 0.6158 macro F1), enabled by the stratified resplit and extended training. The most important remaining weakness is the **per-class F1 gap**: the model achieves F1 = 0.7635 on not-key citations but only F1 = 0.6502 on key citations, reflecting the inherent ambiguity of detecting true intellectual influence from a short context and incomplete abstract coverage. Replay-based continual learning is most effective under prior shift; covariate shift with only 20 new samples remains challenging. Inference latency remains low even after adding monitoring and adaptation logic, because those components sit around the model rather than altering the inference graph itself.

## 7. Limitations and Future Work

The system still has several important limitations.

**SciBERT architectural constraints.** SciBERT's pretraining corpus is heavily skewed toward two domains: 82% biomedical and 18% computer science [Beltagy et al., 2019]. The model's vocabulary and internal representations are therefore optimised for these narrow areas, causing brittle generalisation to citation styles in the humanities, social sciences, and physical sciences — precisely the domains where intuitions about "non-perfunctory" influence differ most markedly from CS norms. Compounding this, the model operates on a *fixed single-sentence context window*: the raw citance. Empirical research demonstrates that organic (key) citations frequently diffuse their intellectual influence across entire paragraphs, and that the single strongest non-textual predictor of influence — the *global citation frequency* of the reference within the paper — is entirely invisible to a sentence-level encoder. Without dynamic context extraction or document-level frequency features, SciBERT is structurally blind to these macro-level signals. Furthermore, the `isKeyCitation` label in SciCite conflates *structural scaffolding* (whether a sentence grammatically requires a citation marker) with *true intellectual influence* [Cohan et al., 2019]. An incidental background citation is just as "worthy" of a citation marker as a core methodological one, so training on this label maps the network's weights to grammatical necessity rather than intellectual dependency, imposing a hard ceiling on achievable macro F1 that regularisation and data augmentation alone cannot overcome. Models trained on this configuration have been shown to catastrophically degrade out-of-domain: an in-domain F1 of 0.62 on SciCite collapses to approximately 0.23 on cross-disciplinary test sets.

Beyond the model architecture, the system has several further limitations.

First, abstract enrichment remains incomplete: only about half of the citation records have populated cited-paper abstracts, which weakens the semantic input for exactly the cases where deeper context is most helpful. Second, the SciCite corpus is **domain-homogeneous**, heavily skewed toward computer science and biomedical literature. Citation rhetorical norms differ markedly across disciplines; a model trained on this narrow distribution may overfit to CS-specific patterns rather than learning universal markers of citation importance. This also limits the deployed system's reliability when applied to papers from the humanities, social sciences, or physical sciences. Third, label quality is a related concern: the `isKeyCitation` annotation carries moderate inter-annotator agreement and reflects structural citation worthiness — not a direct judgment of intellectual influence — introducing residual label noise that likely caps achievable macro F1. Fourth, the continual-learning experiments use small evaluation batches, making per-step F1 estimates noisy. Fifth, the active-learning study assumes perfect annotations; real human annotators would introduce disagreement and delay. Finally, uniform random replay does not explicitly preserve diversity across historical drift regimes.

A conceptual limitation worth acknowledging concerns the choice of training label. The SciCite `isKeyCitation` label captures citation worthiness from a **structural perspective**: it reflects whether a citation is grammatically and bibliographically necessary within the citing sentence — i.e., whether the sentence structurally requires a reference. Datasets such as ACT2 instead annotate worthiness from a **content and influence perspective**: whether the cited work materially shaped the citing paper's methodology or findings. Rather than being fundamentally opposed, both labels operationalize complementary facets of the same underlying concept — the degree to which a citation is non-perfunctory. Structural signals (syntactic necessity, section position) and content signals (semantic overlap with cited abstracts, citation frequency) are both informative. A natural future direction is therefore to combine both annotation schemes through multi-task learning, using structural scaffold labels as an auxiliary task while optimizing for explicit influence labels, which may yield a more comprehensive and theoretically grounded classifier.

The most important next steps are therefore:
1. improve the data layer by re-crawling abstract metadata,
2. audit and clean noisy labels with label-quality methods such as confident learning,
3. **integrate multi-domain corpora** — such as ACT2, which spans 36 academic disciplines with explicit influence annotations — to improve label quality and cross-domain generalizability beyond the CS and biomedical domains that SciCite covers,
4. upgrade replay to class-balanced or reservoir-based sampling,
5. extend active learning with diversity-aware strategies,
6. evaluate the full pipeline on a genuine temporal split of scientific papers,
7. move beyond binary key/not-key classification toward richer citation-intent taxonomy, and
8. explore multi-task learning that jointly leverages structural worthiness (SciCite-style) and content-based influence (ACT2-style) supervision signals.

## 8. Conclusion

Across four milestones, this project matured from a problem definition and data pipeline into a complete AI system for weighted citation understanding. The final system combines a strong SciBERT-based classifier with robustness testing, monitoring, human review, active learning, and continual adaptation. Its final headline result is a **test macro F1 of 0.7068** with efficient deployment characteristics and a clear path for future improvement. More importantly, the project demonstrates that citation analysis can be framed not only as static supervised learning, but as a monitored and continuously improvable decision system.

## References

1. Ash, J. T., Zhang, C., Krishnamurthy, A., Langford, J., & Agarwal, A. (2020). *Deep batch active learning by diverse, uncertain gradient lower bounds*. ICLR.
2. Beltagy, I., Lo, K., & Cohan, A. (2019). *SciBERT: A pretrained language model for scientific text*. EMNLP-IJCNLP.
3. Cohan, A., Ammar, W., van Zuylen, M., & Cady, F. (2019). *Structural scaffolds for citation intent classification in scientific publications*. NAACL.
4. Kirkpatrick, J., Pascanu, R., Rabinowitz, N., et al. (2017). *Overcoming catastrophic forgetting in neural networks*. PNAS.
5. Li, Z., & Hoiem, D. (2017). *Learning without forgetting*. IEEE TPAMI.
6. Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollar, P. (2017). *Focal loss for dense object detection*. ICCV.
7. Loshchilov, I., & Hutter, F. (2019). *Decoupled weight decay regularization*. ICLR.
8. Northcutt, C. G., Jiang, L., & Chuang, I. L. (2021). *Confident learning: Estimating uncertainty in dataset labels*. JAIR.
9. Pride, D., Cancellieri, M., & Knoth, P. (2022). *ACT2: A multi-disciplinary semi-structured dataset for importance and purpose classification of citations*. LREC.
