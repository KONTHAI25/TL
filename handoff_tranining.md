# Manga `RFDETRSegLarge` v3 Training & Export Handoff

> **Updated:** `2026-11-30 12:25 (+07:00)` · **Branch:** `chore/loc-reduction`  
> **Colab State:** **IDLE** (`0` active VMs, `0.00 CU/hr`, **`129.80 CU`** remaining)  
> **Private HF Repo:** `rex27-HF/A7` (raw shards, datasets, Stage 1/2 checkpoints, finalized ONNX & eval reports)  
> **Local Finalized Artifacts (`backend/models_cache/rfdetr_seg/v3_1032/`):**
> - **Production 4-Class ONNX (`1032×1032`):** [`rfdetr_seg_large_manga_v3_1032.onnx`](backend/models_cache/rfdetr_seg/v3_1032/rfdetr_seg_large_manga_v3_1032.onnx) (`146.52 MB`)
> - **Stage 2 Best PyTorch Checkpoint:** [`rfdetr_seg_large_manga_v3_best.pth`](backend/models_cache/rfdetr_seg/v3_1032/rfdetr_seg_large_manga_v3_best.pth) (`151.28 MB`)
> - **Reports & Curves:** [`export_complete.json`](backend/models_cache/rfdetr_seg/v3_1032/export_complete.json) · [`test_eval_report.json`](backend/models_cache/rfdetr_seg/v3_1032/test_eval_report.json) · [`dataset_qa_report.json`](backend/models_cache/rfdetr_seg/v3_1032/dataset_qa_report.json) · [`stage1_metrics.csv`](backend/models_cache/rfdetr_seg/v3_1032/stage1_metrics.csv) · [`stage2_metrics.csv`](backend/models_cache/rfdetr_seg/v3_1032/stage2_metrics.csv)

---

## 1. Completed v3 End-to-End Pipeline (`scripts/train_rfdetr_seg/`)

All legacy P0/P1 data-quality and training defects from the v2 run (`Segm50:95` plateau at `0.7607` on circular page-level splits) were resolved in the modular v3 package ([`cli.py`](scripts/train_rfdetr_seg/cli.py) + [`rfdetr_pipeline/`](scripts/train_rfdetr_seg/rfdetr_pipeline/)):

1. **Fresh Scraped & Deduplicated Corpus (`10,733` Unique Pages / `479` Titles):**
   - Fixed two upstream scraper bugs in `steam-data` (`src/main.rs` chapter-slug overwrite + `STEAM_MAX_CHAPTERS_PER_MANGA`; `src/extract.rs` hardcoded `rawotaku.com` `data-reading-id` returning identical pages across chapters).
   - Uploaded `raw_shards/shard_0000..0010.tar` (`3.12 GB`, `9,128` B&W + `1,605` color) to `rex27-HF/A7`.
2. **2026 Multi-Teacher Labeling & Zero-Leakage Dataset Assembly:**
   - Labeled all `10,733` pages on L4 with `mayocream/koharu-layout-highres` (2XL @ 1920, `600/601` weights) + `mayocream/koharu-text-sam-ts-l` (Hi-SAM ViT-L, `strict=True`) + `ogkalu/comic-text-and-bubble-detector`.
   - **Zero-leakage title-level splits:** `392` train titles / `42` valid titles (`955` pages) / `45` test titles (`965` pages).
   - **Quarantine rate:** `1.14%` (`122 / 10,733`, down from `28.5%` in v2).
   - **Mask provenance:** `81,888` `hisam_nonconvex` + `81,294` `koharu_neural` + `1,040` `bright_contour_fallback` (`1.3%`) — **0** `convexHull`, **0** silent ellipse fallbacks, **0** LaMa erasures.
   - **Datasets persisted on `rex27-HF/A7`:**
     - `datasets/v3_stage1_blend.tar` (`3.48 GB`): `9,887` train images, `177,803` masks (`text: 71,937`, `sfx: 20,717`, `bubble: 50,598`, `panel: 34,551`), `29,548` Spatial Ignore-Boxes (`real=8,629`, `copypaste=866`, `synth=347`, `hardneg_real=34`, `spread_half=11`).
     - `datasets/v3_stage2_real.tar` (`3.22 GB`): `8,674` pure real train images, `164,222` masks, `29,548` Spatial Ignore-Boxes.
3. **2-Stage L4 `1032×1032` Training with Lightning-Safe Spatial Ignore-Box Hook:**
   - Profile: `RFDETRSegLarge` (`37.7M` params, 4 classes), `bf16-mixed`, `bs=4 × grad_accum=4`, `grad_ckpt=True` (auto-stepped down cleanly from `gc=False` after multi-scale `1128` VRAM spike, holding steady at `16.8–17.2 / 22.5 GB` VRAM and `~90%` L4 utilization).
   - **Spatial Ignore-Box hook telemetry (zero fallbacks across all 17 epochs):**
     - Stage 1 (`12` ep): `batches_with_ignores=173,851 / 177,984`, `queries_ignored=107,326,772`, **`fallbacks=0`**.
     - Stage 2 (`5` ep, pure real): `batches_with_ignores=64,526 / 65,160`, `queries_ignored=50,445,467`, **`fallbacks=0`**.

---

## 2. Training Convergence, Unseen-Title Test Eval & ONNX Parity

### Validation Progression (`42` Unseen Titles, `955` Pages — EMA)

| Stage / Epoch | Loss | Box `mAP@50:95` | Box `mAP@50` | **Mask `segm_mAP@50:95`** | **Mask `segm_mAP@50`** | `text` | `sfx` | `bubble` | `panel` | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| S1 Ep 2/12 | 6.13 | 0.8198 | 0.9133 | 0.7283 | 0.9124 | 0.8314 | 0.5653 | 0.9363 | 0.9461 | 0.8724 |
| S1 Ep 4/12 | 5.19 | 0.8528 | 0.9406 | 0.7553 | 0.9370 | 0.8497 | 0.6521 | 0.9534 | 0.9559 | 0.9019 |
| S1 Ep 6/12 | 4.84 | 0.8627 | 0.9485 | 0.7644 | 0.9441 | 0.8533 | 0.6797 | 0.9590 | 0.9587 | 0.9087 |
| S1 Ep 8/12 | 4.67 | 0.8663 | 0.9508 | 0.7693 | 0.9467 | 0.8561 | 0.6875 | 0.9611 | 0.9604 | 0.9111 |
| S1 Ep 12/12 | — | — | — | **0.7731** | — | — | — | — | — | — |
| **S2 Ep 5/5 (Final)** | **4.34** | **0.8700** | **0.9551** | **0.7783** | **0.9519** | **0.8553** | **0.7011** | **0.9616** | **0.9621** | **0.9162** |

### Finalized ONNX Evaluation on Zero-Leakage TEST Split (`45` Unseen Titles, `965` Pages)
*(Metric kind: `pseudo_label_mAP`, `spread_tile=True`, operating-point NMS + `conf_thr=0.05` on L4 `CUDAExecutionProvider`)*
- **Operating-point Page F1 (95% CI):** **`0.9139`** (`[0.9086, 0.9192]`, `n=965`)
- **Box AP (`maxDets=100` / `300`):** **`mAP@50:95 = 0.8238`**, `mAP@50 = 0.9114`, `mAP@75 = 0.8759`, `AR = 0.8557`
  - Per-class Box AP (`50:95`): `panel: 0.9496`, `bubble: 0.9030`, `text: 0.7450`, `sfx: 0.6975`
- **Mask AP (`maxDets=100` / `300`):** **`segm_mAP@50:95 = 0.7387`**, `segm_mAP@50 = 0.9035`, `segm_mAP@75 = 0.8057`, `AR = 0.7709`
  - Per-class Mask AP (`50:95`): `panel: 0.9669`, `bubble: 0.9128`, `text: 0.5430`, `sfx: 0.5323`
- *(Note: ONNX test `mAP` runs `conf_thr=0.05` + post-NMS `dedup_predictions`, whereas Lightning val evaluates raw top-200 detections without NMS; see [`evaluation.py`](scripts/train_rfdetr_seg/rfdetr_pipeline/evaluation.py).)*

### PyTorch-vs-ONNX Parity & Local Smoke Check
- **Permutation-invariant Hungarian FP32 CPU Parity (`5` unseen manga pages, `67` instances `>= 0.20`):**
  - `max_box_abs_diff = 0.000293` · `max_prob_abs_diff = 0.002017` · **`mean_mask_iou = 0.999824`** (`min_mask_iou = 0.995088`) — **PASSED**.
- **TF32 Engineering Finding:** On Ada/Ampere GPUs (L4 & RTX 4050), ORT `CUDAExecutionProvider` enables TF32 by default (`use_tf32=1`), which can shift borderline logits by `~0.03–0.05` and swap two-stage `topk` slots; use `("CUDAExecutionProvider", {"use_tf32": 0})` when exact FP32 parity is desired.
- **Local `backend/.venv` Verification:** Loaded `rfdetr_seg_large_manga_v3_1032.onnx` in `0.484s` on `onnxruntime 1.27.0` (`CPUExecutionProvider`, `5.32s/page`, `46` confident detections on `eval/pages/real-bookwalker-spread-01.png`). Local `backend/.venv` currently has the `cpu` extra installed; run `uv sync --project backend --extra gpu` to benchmark RTX 4050 `CUDAExecutionProvider`.

---

## 3. ONNX Integration Contract & Next Steps

### Integration Contract
- **Model & Classes (`num_classes=4`):** `0: text`, `1: sfx`, `2: bubble`, `3: panel` (slice `labels[..., :4]`, ignore background slot `4`).
- **Preprocess:** Direct square bilinear resize to `1032×1032` (`antialias=False`, no letterbox) + ImageNet normalization `(x/255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]`.
- **Outputs (match strictly by name):** `"dets"` `(1, 200, 4)` normalized `cxcywh`, `"labels"` `(1, 200, 5)` logits → `sigmoid(labels[..., :4])`, `"masks"` `(1, 200, 258, 258)` logits → bilinear upsample to `(H, W)` → `> 0.0` → clip to `xyxy`.
- **Inpainting Rule:** Erode `bubble` masks `3–5 px` + interior ink sweep; clip pixel `TextSegmenter` inside dilated `text`/`sfx` polygons before LaMa/FLUX.

### Prioritized Next Steps
1. **Wire into Backend (`backend/src/manga_backend/`):** Add `RFDETRSegLarge` 4-class ONNX detector/segmenter (using [`onnx_runtime.py`](scripts/train_rfdetr_seg/rfdetr_pipeline/onnx_runtime.py) decoding + `spread_tile` + cross-class dedup) and compare CJK residue & open-bubble failures against `eval/runs/gpu-final-rtdetr-lama/summary.md`.
2. **Benchmark RTX 4050 GPU Latency:** Install `onnxruntime-gpu` (`uv sync --project backend --extra gpu`) and compare `use_tf32=0` vs `use_tf32=1` latency & VRAM on the 6 GB RTX 4050.
3. **Non-Circular Human Gold / OpenMantra Eval:** Run `cli.py eval --openmantra-dir ...` (5-fold Book-CV) and optionally label ~100–120 disagreement-prioritized pages with `cli.py review-gold` for unbiased PPI++ human accuracy CIs.
4. **Legacy Cleanup (confirm with user first):** Archive or remove superseded v1/v2 scripts (`colab_sota_dataset.py`, `train_colab.py`, `colab_orchestrator.py`, `auto_label.py`, `synth_generator.py`, `build_dataset.py`) in `scripts/train_rfdetr_seg/`.

---

## v3.1 Update (2026-11-30): eval + postprocess + SFX targets

Detailed numbers and the v4 runbook: [`docs/rfdetr-v3-eval-and-v4-runbook.md`](docs/rfdetr-v3-eval-and-v4-runbook.md).

- **Ignore-aware eval added** (`evaluation.py`): `_ignore_regions.json` → per-class `iscrowd=1` regions, raw vs
  ignore-aware scores in one pass, per-class AP50/95 + AP50/75 + size buckets + AR300 (maxDets 100/300).
  Effect: SFX AP +0.027 (valid) / +0.016 (test); overall +0.006–0.011.
- **Postprocess leak found and fixed** (`onnx_runtime.dedup_predictions`): production NMS cost −0.053 overall and
  −0.105 text AP50:95 vs raw top-k. Root cause measured: 24% of GT text boxes overlap another text box at IoU≥0.45,
  so same-class NMS at 0.45 deletes real text. NMS/containment are now per-class
  (`text: 0.85 / containment off`, others 0.45/0.80). `spread_tile` and cross-class dedup are ~no-ops here.
- **SFX target policy** (`teachers.select_sfx_target_box`): fall back to the teacher box when the Hi-SAM ink envelope
  explains <40% of it (and the teacher box is ≤3× ink area) — targets the 97.8% `hisam_nonconvex` truncation.
- **Threshold calibration** (`rfdetr_pipeline/calibration.py`): per-class F1-optimal sweep from saved predictions.
- **SFX-balanced oversampling** (`dataset_builder.oversample_class_in_coco`): duplicate SFX-rich train pages.
- 37 unit tests pass. Commits `11345f7` (eval) and `8b6213c` (postprocess/SFX/calibration).

---

## v4_sfx Update (2026-12-02): 2-Teacher Neural SFX Relabel + Warm-Start Fine-Tune

> **Colab State:** **IDLE** (`0` active VMs, `0.00 CU/hr`, **`85.14 CU`** remaining)  
> **Local Finalized Artifacts (`backend/models_cache/rfdetr_seg/v4_sfx_1032/`):**  
> - **Production ONNX (`1032×1032`):** [`rfdetr_seg_large_manga_v4_sfx_1032.onnx`](backend/models_cache/rfdetr_seg/v4_sfx_1032/rfdetr_seg_large_manga_v4_sfx_1032.onnx) (`149.72 MB`)  
> - **Best EMA PyTorch Checkpoint:** [`rfdetr_seg_large_manga_v4_sfx_best.pth`](backend/models_cache/rfdetr_seg/v4_sfx_1032/rfdetr_seg_large_manga_v4_sfx_best.pth) (`151.29 MB`)  
> - **HF Mirror:** `rex27-HF/A7/exports/v4_sfx/` + `datasets/v4_sfx_stage2_real.tar`  
> - **Written Convention:** [`docs/sfx-convention.md`](docs/sfx-convention.md)

### Root-Cause Fixes Shipped
1. **SFX Postprocess (`onnx_runtime.py`):** Per-class SFX defaults set to `nms=0.65, contain=None` (+4.72 AP50 on 955 valid pages, zero retraining) + fixed latent `spread_tile=True` seam-dedup `nms_iou_thr="default"` crash.
2. **2nd Independent SFX Teacher (`teachers.py`):** Added `KoharuYolo26sTeacher` (`mayocream/koharu-yolo26s` @ 1280) + batched inference + SM < 8 `fp16` SDPA guard. Multi-teacher SFX consensus across all `10,594` pages jumped **~19% → 77.6% train / 79.7% valid / 83.1% test** (`19,111` SFX, **100% neural masks**, 0 Hi-SAM truncation). Visual QA audit fixes applied before relabeling (sub-fragment containment merge `IoA >= 0.70`, in-bubble guard `koharu < 0.65`, weak-Koharu multi floor `>= 0.43`, cross-teacher `ambiguous_sfx_vs_text` ignore).
3. **COCO Invariant (`masks.py`):** `build_sfx_mask()` preserves `bbox == tight_bbox(neural_polygon)` (`IoU = 1.000`), fixing an RF-DETR-Seg `AP75` mismatch caught on Epoch 0 (`val/AP/sfx 0.2827 → 0.6692 → 0.6835` raw).
4. **Warm-Start Fine-Tune (No Retrain From Zero):** Warm-started `rfdetr_seg_large_manga_v3_best.pth` on A100-40GB (`bs=4, ga=4, gc=False, bf16`, `lr=3.0e-5`, `30,606` Spatial Ignore-Boxes active). Epoch 4 EMA best converged at cosine floor (`3.0e-6`), exported with 5-page real FP32 CPU parity (`box_diff=0.00447`, `mask_iou=0.99784`), and calibrated strictly on `valid` (`text=0.42, sfx=0.37, bubble=0.36, panel=0.38`; `sfx=0.33` for higher recall).

### Unseen Test Results (`45` Held-Out Titles, `965` Pages, `2,005` SFX — Ignore-Aware)

| Metric | `v3` (`nms=0.65`) on `v4_test` | **`v4_sfx` (`nms=0.65`) on `v4_test`** | Delta |
|---|---:|---:|---:|
| **SFX Box `AP50`** | `0.9288` | **`0.9375`** *(raw: `0.9048`)* | **`+0.87 pts`** |
| **SFX Box `AP75`** | `0.7300` | **`0.8448`** *(raw: `0.8152`)* | **`+11.48 pts`** |
| **SFX Box `AP50:95`** | `0.6225` | **`0.7297`** *(raw: `0.7047`)* | **`+10.72 pts`** |
| **SFX `AP_small / med / large`** | `0.5427 / 0.6830 / 0.6436` | **`0.7192 / 0.7574 / 0.6982`** | **`+17.65 / +7.44 / +5.46`** |
| **SFX `AR@300`** | `0.7122` | **`0.8161`** | **`+10.39 pts`** |
| **SFX Mask `AP50 / AP50:95`** | `0.5037 / 0.1318` | **`0.8382 / 0.2956`** | **`+33.45 / +16.38 (2.24×)`** |
| **SFX F1 (valid-cal thr)** | `0.8865` (`@0.36`) | **`0.8950`** (`@0.37`, `P=0.918, R=0.873`) / `0.8899` (`@0.33`, `R=0.895`) | **`+0.85 F1`** |
| **Other 3 Classes (`AP50:95`)** | — | `text=0.8529`, `bubble=0.9272`, `panel=0.9518` (4-cls `mAP50=0.9660`) | zero regression |

- **Independent 40-Crop Unseen-Test Visual QA Audit (human eye vs `docs/sfx-convention.md`):**
  - GT quality: **`38/40` (95.0%)** true SFX; both `GT_FP`s (tiny ear lineart) were **rightly rejected (`0/2` FP)** by `v4_sfx`, with **0** dialogue FPs on visible bubbles.
  - Human-eye SFX recall on `TRUE_SFX`: **`v4_sfx` `37/38` (`97.4%`)** vs `v3` `34/38` (`89.5%`, **`+7.9 pts`**); head-to-head localization wins: **`13 – 1`** (`23` ties, `1` both-miss). **PASS.**
