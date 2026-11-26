# Lab #7 — From Code to Operation: Investigation Record

**Team:** individual  
**Student(s) / GitHub handle(s):** Nidhal Karchoud — [@yar01110](https://github.com/yar01110)  
**Fork / working branch:** https://github.com/yar01110/ultralytics/tree/semester-investigation (Lab #7 work on branch `lab7-yar01110`, merged by pull request)  
**Upstream project and pinned version:** https://github.com/ultralytics/ultralytics, tag `v8.4.211`, SHA `d2b7876e79ad2e02fd77221622774b511a8f0cb3` (see [`LAB5_SELECTION.md`](LAB5_SELECTION.md)); Lab #7 starts from `semester-investigation` @ [`ac19d999`](https://github.com/yar01110/ultralytics/commit/ac19d99981a0106571f6997b4c2b43fd498177ce) (end of Lab #6)

## 1. Stakeholder, goal and selected functionality

**Stakeholder concern:** Sam, the release engineer, needs to trust that (a) the fork's own detection code — not a PyPI copy — can be installed and executed on a clean Ubuntu machine and produces the expected detections, and (b) when a developer changes which boxes YOLO returns, the delivery pipeline shows exactly what changed and that nothing else broke.

**GQM goal:** Analyze **the YOLO detection post-processing step (`non_max_suppression`) and its GitHub Actions delivery pipeline** for the purpose of **evaluating whether a behavior change can be delivered and verified**, with respect to **deployability from source and detectability of behavior changes**, from the viewpoint of **Sam, the release engineer**, in the context of **the `yar01110/ultralytics` fork built and executed on a GitHub-hosted `ubuntu-24.04` runner with CPU-only PyTorch**.

| Question | Question in your own words | Evidence / measurement and why it helps |
|---|---|---|
| Q1 | Can the fork's code be installed in a clean environment and executed on a real detection case, and can we prove the code that ran is the commit we pushed? | Run outcome per step; install time (s); CPU time, CPU % and peak memory per step (`/usr/bin/time -v`) and whole-runner CPU busy % (`vmstat`, 1 s samples); `ultralytics.__file__` inside the checkout (asserted); `GITHUB_SHA` = executed `git_commit`; SHA-256 of `nms.py`; NMS output for the fixed case vs expectation. Shows deployment works *and* is traceable to a commit, not just "green" |
| Q2 | When the box-selection rule changes, do the checks detect exactly the intended difference and nothing else? | Number/identity of detections before vs after on the same input; version-specific test results; invariant test results (unchanged); upstream regression tests; comparison with the recorded baseline (SAME/DIFFERENT, removed/added). Shows the pipeline separates the intended change from regressions |

**Selected function/component:** `non_max_suppression` in [`ultralytics/utils/nms.py`](https://github.com/yar01110/ultralytics/blob/ac19d99981a0106571f6997b4c2b43fd498177ce/ultralytics/utils/nms.py#L13-L157), called by the detection predictor ([`DetectionPredictor.postprocess`](https://github.com/yar01110/ultralytics/blob/ac19d99981a0106571f6997b4c2b43fd498177ce/ultralytics/models/yolo/detect/predict.py#L55)) and validator ([`val.py`](https://github.com/yar01110/ultralytics/blob/ac19d99981a0106571f6997b4c2b43fd498177ce/ultralytics/models/yolo/detect/val.py#L173)); its output is wrapped in the library's `Results` object.  
**Why this represents the software's purpose:** YOLO's job is to return the objects in an image. The network outputs thousands of raw candidate boxes; `non_max_suppression` decides which of them become the final detections (confidence threshold, duplicate suppression, class filtering, `max_det`). Every `model.predict()` result for YOLOv8/YOLO11-style heads passes through it.  
**Representative input and baseline expectation:** A fixed raw-prediction tensor in the detection-head layout `(1, 4 + 3 classes, 7 candidates)` for a 640×480 image ([`lab7/nms_case.py`](lab7/nms_case.py)), with `conf_thres=0.25`, `iou_thres=0.7`:

| Candidate | Box (cx, cy, w, h) px | Best class / score | Baseline expectation |
|---|---|---|---|
| A car | 320, 240, 200, 100 | car 0.90 | kept |
| B car, near-duplicate of A | 326, 244, 196, 100 | car 0.80 | suppressed (IoU with A > 0.7) |
| C person | 100, 200, 50, 120 | person 0.60 | kept |
| D dog | 520, 380, 80, 60 | dog 0.10 | removed (below 0.25) |
| E person, degenerate | 450, 90, **1.5, 1.5** | person 0.70 | **kept** (no size rule in baseline) |
| F dog | 540, 150, 60, 40 | dog 0.30 | kept |
| G background | 200, 400, 30, 30 | 0.01 | removed (below 0.25) |

Expected baseline output: **4 detections** in this order — car 0.90, person 0.70 (the 1.5×1.5 px box), person 0.60, dog 0.30 — recorded in [`lab7/expected_baseline.json`](lab7/expected_baseline.json).

**Planned small behavior change:** Enable the minimum-box-size rule that is already **documented but commented out** in this function ([`# min_wh = 2  # (pixels) minimum box width and height`](https://github.com/yar01110/ultralytics/blob/ac19d99981a0106571f6997b4c2b43fd498177ce/ultralytics/utils/nms.py#L89) and [line 100](https://github.com/yar01110/ultralytics/blob/ac19d99981a0106571f6997b4c2b43fd498177ce/ultralytics/utils/nms.py#L100)): add a `min_wh` parameter (default 2 px) so candidates narrower or shorter than 2 px are discarded before NMS; `min_wh=0` restores the old behavior. Why a stakeholder wants it: a 1–2 px "detection" cannot be a real object at inference resolution; such degenerate boxes are noise that downstream consumers (counting, tracking, alerting) would otherwise treat as objects. Expected effect on the case: E disappears; output becomes 3 detections.  
**What must still work unchanged?** Duplicate suppression (B removed, A kept), the confidence threshold (D, G removed), exact class/confidence/coordinates of the normal-sized detections A, C, F, descending-confidence order, and the existing upstream NMS/tracker tests in `tests/test_python.py`.

## 2. Baseline: deploy and execute on GitHub

| Evidence | Baseline |
|---|---|
| Baseline commit SHA and link | [`6f11ec16f27bd932ac180afcb6e31e8992c68efa`](https://github.com/yar01110/ultralytics/commit/6f11ec16f27bd932ac180afcb6e31e8992c68efa) (adds workflow, case and checks; `ultralytics/` source identical to `ac19d999`) |
| Actions workflow file link | [`.github/workflows/lab7-deploy.yml`](https://github.com/yar01110/ultralytics/blob/6f11ec16f27bd932ac180afcb6e31e8992c68efa/.github/workflows/lab7-deploy.yml) — push-triggered on `semester-investigation` and `lab7-*` |
| Ubuntu/runtime and relevant dependency versions | GitHub-hosted `ubuntu-24.04` (Ubuntu 24.04.5 LTS, image 20261111.635), 4 vCPU Intel Xeon 6975P-C; Python 3.12.16; ultralytics 8.4.211 (editable, from the checkout); torch 2.15.0+cpu; NumPy 2.5.5; pytest 9.2.0 |
| How the fork's code is installed/built and verified as the executed code | `pip install -e .` from the checked-out commit with CPU-only PyTorch; the job prints `GITHUB_SHA`, `git log -1`, `sha256sum ultralytics/utils/nms.py`, `pip show ultralytics` (editable project location) and **asserts** `ultralytics.__file__` is inside `$GITHUB_WORKSPACE`; `nms_case.py` additionally asserts that the executed repository commit equals `GITHUB_SHA` and that the imported `nms.py` has the same SHA-256 as the checkout file, failing the job otherwise |
| Functional case executed (command/script/test or local endpoint) | `python lab7/nms_case.py --out lab7-output --source-root $GITHUB_WORKSPACE --compare lab7/expected_baseline.json`, then `pytest tests/test_lab7_nms.py` and `pytest tests/test_python.py -k "nms or track_second or track_split"` |
| Expected vs observed behavior | Expected 4 detections (car 0.90, person 0.70 = 1.5×1.5 px box E, person 0.60, dog 0.30). **Observed exactly that**; kept candidates A, E, C, F; comparison with `expected_baseline.json`: **SAME** |
| Check result and meaningful measurement(s), if any | **Success.** Provenance asserted: executed commit = `GITHUB_SHA` (`true`), module imported from `/home/runner/work/ultralytics/ultralytics/ultralytics/__init__.py` (`true`), `nms.py` SHA-256 `eacb46aa…` = checkout file (`true`). Lab 7 checks **6/6 passed**; upstream NMS/tracker tests **5/5 passed**. Run time 67 s; install 44 s (`pip`: 38.6 s wall, 24.7 s CPU user, 69 % CPU, 281 MB peak); case 1.1 s, 389 MB peak; NMS call 1.36 ms; whole runner CPU busy 21 % average, 34 % peak (4 cores); 0 billable minutes (public repository) |
| Exact GitHub Actions run URL | https://github.com/yar01110/ultralytics/actions/runs/45830260553 ([job log](https://github.com/yar01110/ultralytics/actions/runs/45830260553/job/139944862298)) |

**What does this establish, and what does it not establish?** It establishes that the fork's own code, at an identified commit, can be installed from source on a clean Ubuntu runner without GPU, weights or secrets, that the run really executed that commit (three asserted provenance checks, any of which would fail the job), and that `non_max_suppression` produces the expected 4 detections for this input. It does not establish behavior on real images or real model outputs, on end-to-end (NMS-free) models, on GPU, or for inputs other than this fixture; and timing figures come from one shared runner, so they are indicative only.

## 3. Controlled change and verification

**Source/function changed:** `non_max_suppression` in [`ultralytics/utils/nms.py`](https://github.com/yar01110/ultralytics/blob/53b556907b9e88b50fc2a28fb9e05ee59f4c4943/ultralytics/utils/nms.py#L99-L106) — new parameter `min_wh: float = 2.0`; the commented-out `min_wh` setting and width-height constraint were replaced by `filt = filt & (x[:, 2:4] >= min_wh).all(1)` applied together with the confidence filter (boxes are still `xywh` at that point, also for rotated boxes); docstring updated. 8 lines added, 5 removed; end-to-end outputs untouched.  
**Reason for change:** A box of 1–2 px cannot be a real object at inference resolution; returning it as a detection inflates counts and feeds noise into tracking/alerting. The rule was already documented in the code but disabled; enabling it with a parameter keeps an opt-out (`min_wh=0`).  
**Code-change commit(s):** behavior change [`53b55690`](https://github.com/yar01110/ultralytics/commit/53b556907b9e88b50fc2a28fb9e05ee59f4c4943) (`nms.py` only, +8/−5); checks update [`bbefb11f`](https://github.com/yar01110/ultralytics/commit/bbefb11f6e444f184deb544e5a6e98dfc669e73d) (`tests/test_lab7_nms.py` only); all Lab 7 changes: [compare `ac19d999...bbefb11f`](https://github.com/yar01110/ultralytics/compare/ac19d999...bbefb11f)

| Item | Before change | After change |
|---|---|---|
| Same input/case | 7 fixed candidates, `conf_thres=0.25`, `iou_thres=0.7` ([`lab7/nms_case.py`](lab7/nms_case.py)) | identical (file unchanged) |
| Expected behavior under each version's stated contract | No size rule: 4 detections — car 0.90, **person 0.70 (1.5×1.5 px, E)**, person 0.60, dog 0.30 | Boxes < 2 px dropped: 3 detections — car 0.90, person 0.60, dog 0.30; E removed, nothing else changes |
| Observed behavior on GitHub runner | 4 detections (A, E, C, F); comparison **SAME** | 3 detections (A, C, F) with identical classes, scores and coordinates; comparison **DIFFERENT — removed: E, added: none** |
| Automated case check/result | `test_baseline_keeps_degenerate_box`, `test_matches_recorded_baseline_output`: **pass** | `test_changed_drops_degenerate_box`, `test_changed_differs_from_baseline_only_by_degenerate_box`, `test_changed_min_wh_zero_restores_baseline`: **pass** (7/7 with invariants) |
| Unchanged regression/invariant check | 4 invariants (duplicate suppressed, confidence threshold, valid boxes byte-identical, sorted by confidence): pass; 5 upstream tests: pass | **same 4 invariant tests, unmodified**: pass; same 5 upstream tests: pass |
| Exact Actions run URL | https://github.com/yar01110/ultralytics/actions/runs/45830260553 | https://github.com/yar01110/ultralytics/actions/runs/45830817434 ([job log](https://github.com/yar01110/ultralytics/actions/runs/45830817434/job/139946795266)) |
| Commit SHA | `6f11ec16f27bd932ac180afcb6e31e8992c68efa` | `bbefb11f6e444f184deb544e5a6e98dfc669e73d` (code from `53b55690`) |
| `nms.py` SHA-256 recorded by the run | `eacb46aaa66989a6…` | `09289e9206d5825c…` (differs: the run executed the changed file) |
| Resources (install / case / Lab 7 checks / upstream) | 38.6 s · 1.1 s · 2.9 s · 4.0 s wall; peak 281 / 389 / 465 / 479 MB; runner CPU busy 21 % avg | 44.0 s · 1.7 s · 3.9 s · 5.3 s wall; peak 281 / 388 / 464 / 478 MB; runner CPU busy 25 % avg |

**Intermediate run that challenged the pipeline:** commit [`53b55690`](https://github.com/yar01110/ultralytics/commit/53b556907b9e88b50fc2a28fb9e05ee59f4c4943) (code changed, checks not yet updated) → run https://github.com/yar01110/ultralytics/actions/runs/45830566320 ([job log](https://github.com/yar01110/ultralytics/actions/runs/45830566320/job/139945920663)) **failed as intended**: provenance `true` ×3, 3 detections, DIFFERENT (removed E); `test_baseline_keeps_degenerate_box` and `test_matches_recorded_baseline_output` **FAILED**, all 4 invariants **PASSED**.

**How do your checks distinguish the two versions?** The checks are split into *version-specific* assertions (what the contract says about box E and the exact output) and *invariants* that must hold in both versions. To challenge the pipeline, the code change (`53b55690`) was pushed **before** the checks were updated: on GitHub the two baseline-specific tests **failed** (`'E person…' in ['A car', 'C person', 'F dog']` is false; output no longer equals `expected_baseline.json`) while all 4 invariants **passed** (and the 5 upstream tests passed locally; see below). That failure is the evidence that the old expectation no longer describes the changed case and that the change is localized. The next commit (`bbefb11f`) replaces only the version-specific tests; the invariants are byte-for-byte unchanged, and `min_wh=0` must reproduce the recorded baseline exactly, so the new behavior cannot pass merely because all expectations were rewritten. The case script additionally prints `SAME`/`DIFFERENT` against the recorded baseline, with the removed/added candidates, in every run.

**Did anything fail unexpectedly? What did you learn or fix?**

1. **Fixture silently took a different code path.** With exactly 6 candidates the tensor's last dimension is 6, and `non_max_suppression` treats any such tensor as an end-to-end model output (`prediction.shape[-1] == 6`), skipping NMS and producing nonsense classes (`KeyError: 540` in `Results.summary`). Fixed by adding a 7th (background) candidate and an `assert len(CANDIDATES) != 6` with a comment. This is also a latent ambiguity in the library's input detection.
2. **Wrong code executed while re-verifying old commits locally.** Running the baseline commit from a separate checkout printed 3 detections while its tests passed with 4: the script imported `ultralytics` from the editable install of a *different* folder, whereas pytest imported the checkout. The `--source-root` guard in `nms_case.py` detects exactly this (`ERROR: ultralytics imported from …, not from the checkout …`) and stops. This is why the workflow installs from the checkout *and* asserts the module path: a green job alone would not prove which code ran. As a result, the case script was also given an explicit check that the executed commit equals `GITHUB_SHA` and that the imported `nms.py` hash equals the checkout's.
3. **A failing step hides later evidence.** In the intended red run (`53b55690`), GitHub **skipped** the "Unchanged upstream regression checks" step because the previous step failed (default step behavior). So for that commit the upstream tests ran only locally (5/5 passed), not on GitHub. They ran on GitHub for the baseline and final commits (5/5 both times). A pipeline improvement would be `if: always()` on independent check steps so one failure does not hide other evidence.

## 4. Engineering judgment and submission

**Answer Q1:** Yes. On a fresh `ubuntu-24.04` runner the fork was installed from source in 33–44 s (CPU-only PyTorch, no weights, data or secrets) in all three runs, and the functional case produced the expected detections. Each run asserted three provenance facts — executed commit = pushed `GITHUB_SHA`, `ultralytics` imported from the checkout, imported `nms.py` = checkout file by SHA-256 — all `true`; the recorded `nms.py` hash changed from `eacb46aa…` to `09289e92…` exactly when the source changed. A release engineer can therefore trust that the tested code is the commit under review, not a PyPI copy or a stale install (a failure mode we actually hit locally and that the guard caught).  
**Answer Q2:** Yes, for this case. The same input gave 4 detections before and 3 after; the pipeline's comparison named the single difference (box E removed, nothing added). When only the code changed, exactly the two checks describing the old contract failed while the four invariants passed; after the expectations were updated, 7/7 Lab 7 checks and 5/5 upstream tests passed, with the invariants unmodified and `min_wh=0` reproducing the recorded baseline exactly. Resource use was unchanged within runner noise (same peak memory to within 2 MB; wall-time differences of a few seconds in both directions between runs of identical NMS code), so the change has no measurable deployment cost.

**Release decision:** **Accept the changed version** (`bbefb11f`). The change does what its stated contract says, the effect is localized (only the degenerate box disappears; surviving detections are byte-identical), regressions in the tested NMS and tracker behavior were not observed, and the behavior is reversible per call with `min_wh=0`. It is a default-behavior change, so it should be noted in release notes.

**One important limitation or missing check:** The evidence comes from one synthetic 7-candidate fixture on CPU. It does not show the effect on real images or on validation metrics (mAP), where removing sub-2-px boxes could, in rare cases, drop true very small objects; and the new rule is not applied to end-to-end (NMS-free) model outputs, which take a separate code path. A validation run on a labelled dataset would be needed before accepting the default for all users.

| GitHub evidence | Link |
|---|---|
| Lab #7 pull request (within your fork) | _to add after the PR is opened_ |
| **Merged commit** on `semester-investigation` | _to add after merge_ |
| Final `LAB7_ANALYSIS.md` on merged branch | https://github.com/yar01110/ultralytics/blob/semester-investigation/LAB7_ANALYSIS.md (after merge) |
| Student 1 meaningful commit(s) | @yar01110: [`6f11ec16`](https://github.com/yar01110/ultralytics/commit/6f11ec16f27bd932ac180afcb6e31e8992c68efa) pipeline, case and baseline checks; [`53b55690`](https://github.com/yar01110/ultralytics/commit/53b556907b9e88b50fc2a28fb9e05ee59f4c4943) behavior change; [`bbefb11f`](https://github.com/yar01110/ultralytics/commit/bbefb11f6e444f184deb544e5a6e98dfc669e73d) updated checks |
| Student 2 meaningful commit(s), if a pair | not applicable (individual) |

| Run | Commit | Outcome | Link |
|---|---|---|---|
| Baseline | `6f11ec16` | success — 4 detections, SAME; 6/6 + 5/5 | https://github.com/yar01110/ultralytics/actions/runs/45830260553 |
| Code changed, old checks | `53b55690` | **failure (intended)** — 3 detections, DIFFERENT; 2 failed, 4 passed | https://github.com/yar01110/ultralytics/actions/runs/45830566320 |
| Changed version | `bbefb11f` | success — 3 detections; 7/7 + 5/5 | https://github.com/yar01110/ultralytics/actions/runs/45830817434 |

Actions logs and artifacts (`lab7-output`: `detections.json`, annotated image, timing and CPU logs) are kept for 30 days; the essential figures are copied into this record.

**LLM assistance (if used):** Claude (Anthropic) helped write the case script, tests, workflow YAML and this record. I checked the fixture by hand (expected kept/suppressed candidates), ran the case and tests locally before pushing, and compared the GitHub run outputs with the local results.

**Submission reminder:** Each student submits `Lab7_YOUR_GITHUB_HANDLE.txt` to the Lab #7 MS Teams submit folder, containing their name, fork URL, merged-commit URL and final analysis URL. (For this work: `Lab7_yar01110.txt`.)
