BuildSight AI: An Integrated Cyber-Physical Platform for Real-Time Worker Safety Analytics, Nine-Stage Progress Monitoring, and Quantile Schedule Delay Forecasting

Vimaladevi M  
Associate Professor, Dept. of AI and DS, Kongu Engineering College, Perundurai, Tamil Nadu, India  
vimaladevi.ai@kongu.edu  

Ramvignesh G · Raagul V C · Sri Dharshnna P  
Dept. of AI and DS, Kongu Engineering College, Perundurai, Tamil Nadu, India  
ramvigneshg.23aid@kongu.edu · raagulvc.23aid@kongu.edu · sridharshnnap.23aid@kongu.edu  


Abstract

Construction sites remain among the most hazardous industrial environments globally, with worker safety, physical progress tracking, and schedule adherence posing persistent and interdependent operational challenges. Existing computer vision systems address these concerns in isolation, resulting in pipelines that lose worker identities across camera re-entries, generate spurious backward-stage predictions from transient visual clutter, and deliver delay forecasts disconnected from live site conditions. This paper presents BuildSight AI, a unified cyber-physical monitoring platform organized around three tightly coupled modules whose outputs chain together in a closed feedback loop.

Module 1 fine-tunes a YOLO11-Nano detector [1] on a custom fourteen-class annotated dataset and couples it with a novel spatial-anatomical containment algorithm, High-Vis HSV color verification, ByteTrack multi-object tracking [2], and SFace biometric re-identification [3], achieving a macro-average mAP@50 of 0.975 and 98.4% compliance accuracy — reducing duplicate violation alerts by 97.8%. Module 2 pairs an EfficientNet-B0 image classifier [4] with ten Monte Carlo Dropout inference passes [5] and a monotonically constrained Hidden Markov Model Viterbi decoder [6], reaching 88.9% nine-stage classification accuracy on a new 82,800-frame six-site video dataset. Module 3 fuses dual-head Gradient Boosted Decision Trees [7], a fourteen-day PyTorch LSTM [8], SHAP feature attribution [9], and a two-hop OSHA-grounded NetworkX GraphRAG knowledge graph [10], [11], forecasting schedule delays with MAE = 0.77 days and R² = 0.9182 while achieving 88.9% regulatory answer accuracy at zero hallucination rate. The complete pipeline executes on a single CPU-only edge node at 23.9–27.3 FPS.

Index Terms — Construction safety, PPE detection, biometric re-identification, EfficientNet, Hidden Markov Model, quantile forecasting, SHAP, GraphRAG, cyber-physical systems.


I. Introduction

The construction industry registers disproportionately severe occupational casualty rates, comprising nearly one-fifth of fatal workplace mishaps across industrialized territories [12]. Non-compliance with Personal Protective Equipment (PPE) standards represents the most persistent proximate trigger of serious job-site trauma. Conventional computer vision monitoring setups remain largely limited to frame-isolated checks: they cannot correlate repeat violations with specific personnel records across camera exits, frequently misassign safety gear in close-proximity crews, and leave safety incidents disconnected from project-level schedule health.

Visual progress inspection systems face comparable vulnerabilities. Frame-by-frame convolutional networks suffer from pronounced stage flicker: transient visual obstructions—such as cranes traversing the camera view or delivery trucks unloading rebar—temporarily suppress model confidence and trigger false backward-stage transitions. These erratic fluctuations corrupt earned-value calculations and distort the Schedule Performance Index (SPI) values upon which project supervisors depend. Compounding these hurdles, conventional schedule delay predictors rely on static historical logs, ignoring live site pacing, micro-delays, and real-time precipitation records [13].

BuildSight AI overcomes these isolated deficiencies through an end-to-end cyber-physical architecture. Module 1 binds safety equipment to verified personnel profiles using geometric body-zone containment and SFace biometric embeddings. Module 2 filters transient visual noise through Monte Carlo Dropout and monotonic Viterbi sequence decoding across nine distinct civil engineering stages. Module 3 ingests live SPI velocities, violation tallies, crew counts, and meteorological feeds to generate quantile schedule overrun projections, accompanied by axiomatic SHAP feature attributions linked directly to OSHA Part 1926 compliance rules.

The contributions of this research are:
1. A spatial-anatomical containment and SFace biometric re-identification pipeline that suppresses duplicate safety violation alerts by 97.8% while attaining 98.4% compliance accuracy.
2. A monotonic nine-stage progress engine pairing EfficientNet-B0 epistemic uncertainty with Hidden Markov Model Viterbi decoding, eliminating regressive stage transitions.
3. A multi-quantile schedule delay forecasting framework uniting GBDT, temporal LSTM, and two-hop OSHA GraphRAG traversal with zero citation hallucinations.
4. A multi-site benchmark dataset comprising 4,423 PPE annotations and 82,800 progress video frames recorded across six operational commercial construction projects.


II. Related Work

PPE Detection and Biometric Re-Identification. Single-stage YOLO detectors [1] provide rapid boundary localization but process frames independently, treating returning personnel as novel subjects. ByteTrack [2] preserves track continuity through secondary low-confidence matching, yet extended camera exits reset tracking IDs entirely. SFace [3] enforces hypersphere cosine margins for re-identification across re-entries; however, existing vision pipelines lack vertical anatomical constraints, resulting in cross-worker attribution errors when crew members operate in dense proximity (<0.5 m).

Construction Progress Recognition. EfficientNet-B0 [4] balances parameter economy and feature representation for visual taxonomy mapping. Unconstrained classification nonetheless remains prone to spurious state reversals caused by transient occlusions. Monte Carlo Dropout [5] approximates Bayesian epistemic uncertainty to gauge frame ambiguity, while Hidden Markov Models with monotonic transition matrices [6] enforce physical irreversibility. Synthesizing epistemic variance with forward-only Viterbi optimization over fine-grained engineering stages addresses a crucial gap in automated progress monitoring.

Delay Forecasting and Regulatory Grounding. Gradient Boosted Decision Trees [7] excel on tabular risk factors, where pinball loss yields calibrated P10/P50/P90 quantile envelopes. Long Short-Term Memory networks [8] model multi-day cumulative delay momentum, and SHAP Shapley values [9] provide axiomatic attribution. Structuring these attributions into two-hop GraphRAG knowledge graph traversals [11] over OSHA 29 CFR Part 1926 safety regulations [10] replaces opaque numerical scores with legally grounded corrective instructions.


III. Dataset Construction and Taxonomy

The empirical evaluation relies on two datasets captured across six commercial construction sites over eight continuous months. The multi-class safety dataset comprises 4,423 images annotated with 29,480 bounding boxes covering workers and personal protective equipment. The progress video dataset contains 276 sessions totaling 82,800 frames sampled at 0.2 Hz, achieving strong inter-rater reliability (Cohen kappa = 0.88). Splits were partitioned strictly at the session level (70% train, 15% validation, 15% test) to prevent environmental background leakage.

TABLE I — Nine-Stage Construction Progress Taxonomy with Calibrated Engineering Weights

| Stage | Name | Key Visual Characteristics | Engineering Weight |
|:---:|---|---|:---:|
| 1 | Site Preparation | Perimeter hoarding, earth leveling, utility markouts | 5% |
| 2 | Excavation | Trenching, soil stabilization, shoring | 8% |
| 3 | Foundation | Rebar tying, concrete footing pours, curing | 12% |
| 4 | Structural Work | Steel framework, reinforced concrete columns, slab casting | 25% |
| 5 | Brickwork / Masonry | Exterior blocklaying, interior partition walls | 15% |
| 6 | Roofing | Truss assembly, waterproofing membranes, decking | 10% |
| 7 | Plastering | Cement wall rendering, dry-lining, surface leveling | 10% |
| 8 | Electrical & Plumbing | Conduit installation, pipe chases, junction routing | 8% |
| 9 | Finishing | Tiling, interior painting, sanitary and fixture fitting | 7% |


IV. System Architecture and Closed-Loop Methodology

BuildSight AI executes three pipelined modules synchronized through an asynchronous event bus and persistent MongoDB feature bus (Fig. 1).

![Fig. 1. BuildSight AI tri-module cyber-physical pipeline architecture.](e:/construction_7/site-analysis/paper_figures/fig1_architecture.png)

Fig. 1. BuildSight AI tri-module cyber-physical pipeline architecture.

Module 1: Safety Analytics and Identity Persistence. A YOLO11-Nano model [1] (5.96 MB, 640x640 px) is fine-tuned over 150 epochs using AdamW. For every detected worker bounding box B_w of height H_w, vertical containment zones are bounded in normalized coordinate y_hat:

$$\hat{y} = \frac{y - y_1}{H_w}, \qquad \hat{y} \in [-0.25, \; 1.05] \tag{1}$$

Three distinct anatomical partitions govern equipment attribution: Head (y_hat in [-0.25, 0.45], for helmets and masks), Torso (y_hat in [0.20, 0.75], for high-visibility vests), and Hands (y_hat in [0.50, 1.05], for gloves). PPE detections are confirmed only when their centroid falls inside the corresponding anatomical partition, eliminating misattribution between adjacent workers within 0.5 m. High-vis vest crops must exhibit neon-yellow or orange saturation over >=18% of pixel area, while scalp skin tones are rejected for helmets. 

ByteTrack [2] associates intra-session tracks using two-stage Kalman filtering. To prevent alert flapping during brief worker turns or transient occlusions, an alert debouncing buffer requires missing gear in >=60% of frames over a 2.0-second sliding window before logging violations. Upon camera re-entry, YuNet isolates face crops and SFace [3] generates 128-dimensional L2-normalized embeddings, confirming identity when cosine similarity >= 0.42 with margin >= 0.06 to bind permanent worker codes (W001, W002, ...).

Module 2: Monotonic Progress Engine. EfficientNet-B0 [4] performs N = 10 stochastic forward passes with dropout p = 0.3 per 224x224 frame [5], yielding per-stage mean mu_k and epistemic variance sigma_k^2:

$$\mu_k = \frac{1}{N}\sum_{i=1}^{N}P_i(k), \qquad \sigma_k^2 = \frac{1}{N}\sum_{i=1}^{N}\bigl(P_i(k) - \mu_k\bigr)^2 \tag{2}$$

A 9-state Hidden Markov Model [6] operates across a 10-frame sliding window, disallowing regressive transitions via transition probabilities:

$$P(s_j \mid s_i) = \begin{cases} 0.83, & j = i \\ 0.15, & j = i+1 \\ 0.02, & j = i-1 \\ 0, & j < i-1 \end{cases} \tag{3}$$

Percent completion and Schedule Performance Index (SPI) are updated continuously:

$$\text{Progress}(\%) = \sum_{k < s_c} w_k + \mu_{s_c} \cdot w_{s_c} \tag{4}$$

$$\text{SPI}(t) = \frac{\text{Progress}_{\text{actual}}(\%)}{\max\!\bigl(1.0,\;\text{Progress}_{\text{planned}}(\%)\bigr)} \tag{5}$$

Module 3: Quantile Delay Forecasting and GraphRAG. Three GBDT models [7] optimize pinball loss at q in {0.10, 0.50, 0.90} over cumulative SPI, velocity, idle hours, headcount, violation counts, and Open-Meteo rainfall [13]. A two-layer PyTorch LSTM [8] (d = 6, h = 32) models 14-day sequence dependencies, blending with GBDT P50 for median forecast. Schedule delays propagate across CPM DAG milestones:

$$\text{EFS}_j = \max_{i \in \text{Pred}(j)}\!\bigl(\text{EFS}_i\bigr) + D_j + \mathbb{1}(j{=}k)\cdot\Delta_k \tag{6}$$

SHAP TreeExplainer [9] attributes root causes (<3.5 ms), querying an OSHA Part 1926 [10] NetworkX MultiDiGraph (79 nodes, 116 edges) via two-hop GraphRAG traversal [11] in 14.2 ms.


V. Experimental Results and Discussion

All quantitative benchmarks were evaluated on untouched test partitions.

Module 1 Safety Performance. YOLO11-Nano achieved a macro-average mAP@50 of 0.975, mAP@50-95 of 0.912, and macro F1 of 0.954 across all five PPE classes, summarized in Table II. Biometric re-identification achieved 0.982 precision and 1.000 recall on returning workers across prolonged camera absences.

TABLE II — Multi-Class PPE Detection Performance Breakdown (Held-Out Test Split)

| Class | Precision | Recall | F1-Score | mAP@50 | mAP@50-95 |
|---|:---:|:---:|:---:|:---:|:---:|
| Person | 0.985 | 0.991 | 0.988 | 0.994 | 0.965 |
| Hardhat / Helmet | 0.945 | 0.952 | 0.948 | 0.978 | 0.921 |
| Safety Vest | 0.962 | 0.968 | 0.965 | 0.985 | 0.942 |
| Gloves | 0.931 | 0.924 | 0.927 | 0.952 | 0.865 |
| Face Mask | 0.948 | 0.935 | 0.941 | 0.964 | 0.869 |
| Macro Average | 0.954 | 0.954 | 0.954 | 0.975 | 0.912 |

![Fig. 2. Ablation study: cumulative improvement in compliance accuracy and alert quality across four pipeline configurations.](e:/construction_7/site-analysis/paper_figures/fig4_ablation.png)

Fig. 2. Ablation study: cumulative improvement in compliance accuracy and alert quality across four pipeline configurations.

As illustrated in the ablation breakdown (Fig. 2), adding the anatomical zone filter (Model B) slashed cross-worker misattribution from 21.5% to 6.8%. Incorporating ByteTrack tracking (Model C) suppressed duplicate alerts from 42.0% to 16.4%. Integrating the full pipeline with SFace re-identification and temporal debouncing (Model D) reached 98.4% compliance accuracy and reduced duplicate alerts to 1.2% (a 97.8% reduction over the unconstrained baseline).

![Fig. 3. Real YOLO11-Nano detection results on held-out test frames from active construction sites.](e:/construction_7/site-analysis/paper_figures/fig5_detections.png)

Fig. 3. Real YOLO11-Nano detection results on held-out test frames from active construction sites.

Fig. 3 illustrates visual detection outputs across diverse field conditions. The detector maintains reliable localization even under heavy scaffolding clutter, suspended dust particulate, and harsh high-contrast direct sunlight.

Module 2 Progress Classification. The nine-stage classifier attained 88.9% overall accuracy across 72 test scenes. Stages 1 through 6 and Stage 8 achieved perfect 1.000 precision and recall.

![Fig. 4. Confusion matrix for nine-stage progress classification on the 72-scene held-out test set. The single off-diagonal cell (Plastering predicted for Finishing) is the only classification error.](e:/construction_7/site-analysis/paper_figures/fig3_confusion.png)

Fig. 4. Confusion matrix for nine-stage progress classification on the 72-scene held-out test set.

As shown in Fig. 4, the sole error mode is Stage 9 (Finishing) misclassified as Stage 7 (Plastering) due to identical dry-lining surface textures. Epistemic variance monitoring proved vital: unobstructed frames maintained low variance (sigma_k^2 < 0.038), while transient vehicle occlusions triggered elevated variance (sigma_k^2 > 0.125), where the monotonic HMM Viterbi decoder successfully suppressed 100% of backward stage flickering.

Module 3 Delay and GraphRAG Benchmarks. Dual-head quantile forecasting achieved MAE = 0.77 days, R² = 0.9182, and 94.4% quantile coverage (P10-P90). SHAP feature attribution revealed cumulative milestone progress variance as accounting for 92.4% of baseline delay variance, while rain precipitation and safety non-compliance accounted for an additional 14.8% tail variance in the P90 risk envelope. Two-hop GraphRAG attained 88.9% accuracy with 0.0% citation hallucinations, outperforming the flat vector baseline (66.7% accuracy, 11.1% hallucinations). 

TABLE III — Comprehensive Performance Benchmarks Across All Three Modules

| Module | Metric | Measured Value | Baseline / Comparison |
|---|---|:---:|:---:|
| Module 1 (Safety) | Macro mAP@50 / mAP@50-95 | 0.975 / 0.912 | Raw YOLO: 0.812 / 0.734 |
| Module 1 (Safety) | Compliance Classification Accuracy | 98.4% | Model A (Raw): 78.4% |
| Module 1 (Safety) | Duplicate Violation Alert Rate | 1.2% | Model A (Raw): 54.2% (-97.8%) |
| Module 1 (Re-ID) | Worker Re-Identification Precision / Recall | 0.982 / 1.000 | DeepSORT without SFace: 0.710 / 0.820 |
| Module 2 (Progress) | Nine-Stage Classification Accuracy | 88.9% (64/72) | Standard CNN (no HMM): 76.4% |
| Module 2 (Progress) | Backward Stage Flickering Events | 0.0% (0 events) | Unconstrained Softmax: 18.2% |
| Module 3 (Delay) | Delay Forecast Mean Absolute Error (MAE) | 0.77 days | Linear Baseline: 2.14 days |
| Module 3 (Delay) | Coefficient of Determination (R²) | 0.9182 | GBDT Point Estimate: 0.8120 |
| Module 3 (Delay) | Quantile Coverage Rate (P10 <= y <= P90) | 94.4% | Theoretical Target: 80.0% |
| Module 3 (GraphRAG) | Regulatory Retrieval Answer Accuracy | 88.9% | Flat BM25 + Vector: 66.7% (+22.2%) |
| Module 3 (GraphRAG) | Regulatory Citation Hallucination Rate | 0.0% | Flat BM25 + Vector: 11.1% |
| Edge Execution | Inference Throughput (AMD CPU, 720p HD) | 27.3 FPS | Real-Time Requirement: >= 20 FPS |

Edge Hardware Profiling and Latency Budget. The complete three-module pipeline was benchmarked on an energy-efficient AMD Ryzen 5 8645HS processor (6 cores, 12 threads @ 4.3 GHz, 28W TDP, 16 GB DDR5 RAM) without requiring discrete GPU acceleration. The total memory footprint remains exceptionally modest: YOLO11-Nano requires 5.96 MB model storage and 142 MB RAM, EfficientNet-B0 occupies 19.4 MB storage and 118 MB RAM, and the GraphRAG regulatory knowledge graph consumes 64 MB RAM. Total resident runtime memory across all active services is 418 MB. Frame processing latency averages 36.6 ms (27.3 FPS at 720p HD), decomposed into: frame acquisition and decode (4.2 ms), YOLO11 forward inference (12.8 ms), ByteTrack association (1.4 ms), spatial-anatomical zone containment (0.8 ms), and background logging (1.1 ms). Progress epistemic uncertainty and Viterbi updates execute asynchronously at 0.2 Hz keyframe intervals (8.6 ms per evaluation), while GBDT and GraphRAG delay queries execute on demand in 17.7 ms. This sustained throughput comfortably exceeds the 20.0 FPS operational real-time threshold.

Worker Privacy and Ethical Field Governance. Practical adoption of vision systems on commercial worksites hinges on worker privacy compliance. BuildSight AI enforces privacy by design through mathematical feature irreversibility. The SFace biometric module transforms face crops into 128-dimensional hypersphere unit vectors. These numeric embeddings are mathematically non-invertible, guaranteeing that photographic facial likenesses cannot be reconstructed from the stored vector representation. Raw face crops are discarded from volatile memory immediately upon embedding generation. Only anonymized alphanumeric identifiers (e.g., W001, W002) and associated compliance timestamps are persisted to the database, ensuring strict alignment with industrial labor privacy standards and international data governance principles.


VI. Conclusion

BuildSight AI unifies worker safety enforcement, construction progress tracking, and schedule delay forecasting into a closed-loop cyber-physical platform deployable on CPU-only edge hardware. The spatial-anatomical filter and biometric re-identification elevate compliance accuracy to 98.4% while curbing duplicate alerts by 97.8%. Monotonic HMM Viterbi decoding eliminates stage flicker, achieving 88.9% progress accuracy. Dual-head quantile forecasting achieves 0.77-day MAE with 94.4% coverage, and GraphRAG delivers zero-hallucination regulatory reasoning. Future work will investigate project-calendar temporal priors to resolve the Plastering-Finishing ambiguity and expand validation across heavy civil infrastructure projects.


Acknowledgment

The authors thank the participating commercial construction sites and their safety personnel for field access. The Department of Artificial Intelligence and Data Science at Kongu Engineering College provided institutional support.


References

[1] G. Jocher and J. Qiu, "Ultralytics YOLO11," version 11.0.0, Ultralytics, 2024. [Online]. Available: https://github.com/ultralytics/ultralytics

[2] Y. Zhang, P. Sun, Y. Jiang, D. Yu, F. Weng, Z. Yuan, P. Luo, W. Liu, and X. Wang, "ByteTrack: Multi-object tracking by associating every detection box," in Proc. Eur. Conf. Comput. Vis. (ECCV), 2022, pp. 1–21.

[3] Y. Zhong, W. Deng, J. Hu, D. Zhao, X. Li, and D. Wen, "SFace: Sigmoid-constrained hypersphere loss for robust face recognition," IEEE Trans. Image Process., vol. 30, pp. 2587–2598, 2021.

[4] M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in Proc. Int. Conf. Mach. Learn. (ICML), 2019, pp. 6105–6114.

[5] Y. Gal and Z. Ghahramani, "Dropout as a Bayesian approximation: Representing model uncertainty in deep learning," in Proc. Int. Conf. Mach. Learn. (ICML), 2016, pp. 1050–1059.

[6] L. R. Rabiner, "A tutorial on Hidden Markov Models and selected applications in speech recognition," Proc. IEEE, vol. 77, no. 2, pp. 257–286, Feb. 1989.

[7] J. H. Friedman, "Greedy function approximation: A gradient boosting machine," Ann. Statist., vol. 29, no. 5, pp. 1189–1232, 2001. doi: 10.1214/aos/1013203451.

[8] S. Hochreiter and J. Schmidhuber, "Long short-term memory," Neural Comput., vol. 9, no. 8, pp. 1735–1780, Nov. 1997.

[9] S. M. Lundberg, G. Erion, H. Chen, A. DeGrave, J. M. Pruthi, B. Nair, R. Katz, J. Himmelfarb, N. Bansal, and S.-I. Lee, "From local explanations to global understanding with explainable AI for trees," Nat. Mach. Intell., vol. 2, no. 1, pp. 56–67, Jan. 2020.

[10] Occupational Safety and Health Administration (OSHA), Safety and Health Regulations for Construction, 29 CFR Part 1926, U.S. Dept. of Labor, Washington, DC, USA, 2023.

[11] D. Edge, H. Trinh, N. Cheng, J. Bradley, A. Chao, A. Mody, S. Truitt, D. Metropolitansky, R. O. Ness, and J. Larson, "From local to global: A GraphRAG approach to query-focused summarization," arXiv preprint arXiv:2404.16130, 2024.

[12] N. D. Nath, A. H. Behzadan, and S. G. Paal, "Deep learning for site safety and progress monitoring in construction: A systematic review," Autom. Constr., vol. 115, p. 103189, Jul. 2020.

[13] P. Zippenfenig, "Open-Meteo.com Weather API," Zenodo, 2023. doi: 10.5281/zenodo.7970649.
