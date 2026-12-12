# QwenMotorCircuit · Experiment 7

Can frozen Qwen3-1.7B carry a relative turn across changes in the word used to report it? This first study covers P41, P42 and P44–P46. It uses no generated reasoning, images or external movement controller.

## Round 5 · what makes a turn reverse?

Use the Round 4 CUDA environment from this repository. No new generations are needed.

~~~powershell
git pull --ff-only
python3.13 round5.py
~~~

For less GPU memory use python3.13 round5.py --batch 2 --out results_v5_small. Use a fresh directory on retry. Outputs are saved in stages, including the head scan after each block. This run performs many forward passes. It uses eager attention to expose attention weights. Compare baseline.json with Round 4 before interpreting interventions because attention implementation and padding can affect borderline cases. The experiment is frozen and uses the model revision from Round 3.

Start with results_v5/summary.txt and attribution.txt. The JSON files preserve per-trial values. The large dla files can take a while to upload. To stage the run explicitly, review the staged list before committing.

~~~powershell
git add -f -- results_v5/*.json results_v5/*.txt
git diff --cached --stat
~~~

### What each comparison measures

* **P55.** Cross grammatical subject, face/look at, bare turn/to the/toward the, and Markdown on/off where applicable. These are forced assistant prefixes. The underlying question stays fixed, so the verb contrast concerns the prefix only. Select the largest one-factor margin difference with equal token lengths on every discovery scene, preferring opposite signs. The first element of choice indicates whether a sign change was available. Replicate on eight fresh nouns. Separate controls vary camera/robot orientation and subject, goal vs Since/If clauses, and three gate colors. Only the spatial relation manipulates physical orientation. A pronoun effect alone cannot establish perspective taking. Read p55.json for the full sweep.
* **P56.** Measure individual token writes at all 28 blocks for the six saved conditions. For each example divide every residual write by the same final RMS denominator and apply the final norm weights and unembedding rows. fixed is the resulting cumulative logit at each depth. Scale, attention, MLP, input, BF16 addition residuals and native logits are stored separately. Inspect max_final_error, max_head_sum_error and max_addition_error. The head calculation projects each slice through its own output weights. source_heads isolates the first scene-direction token's attention-weighted value contribution after grouped-query expansion. source_attention stores its actual attention probability. Token IDs are ordered as in results_v4/tokens.json for the original tokenizer. Means use the space-prefixed lowercase pair. Copy refers to the object's side, even on avoidance. The behavioral margin instead sums variant probabilities in log space. Individual writes cannot be added to reproduce that nonlinear margin. A negative source write on the copied token supports a suppression hypothesis. Compare changes on the alternative, interventions, and the color control.
* **P57–58.** Zero the final-position attention output, MLP output or both at each block 15–23. heads.json ranks individual query heads by how much removing one improves side margin (sort by gain descending). matched.json patches the better discovery condition into the weaker one on fresh objects at the last token, testing each head, attention output, MLP and whole residual separately. Check replication before interpreting rescue. Scores on the original scenes are exploratory.
* **P59.** Select four heads in blocks 15–19 using the discovery ablations. Sum the mean projected head differences between the mirrored and short prefixes, balanced over both physical sides. Inject that fixed vector or its negative after blocks 15, 17 or 19, one at a time. Compare within-instruction contrasts, same-layer alternative heads and random directions of matched norm. Test the original copy nouns, disjoint from the discovery nouns, and the three colors. Look for both left-to-right and right-to-left changes in individual trials. A constant bias can fool accuracy. projection.json separately removes the exact space-prefixed opposite unembedding component at blocks 15–19, with per-state magnitude-matched random perturbations. That direction is only a proxy for the feature.
* **P60.** selectivity.json retests the highest-ranked four head and two MLP removals on copy, mirror, movement and fresh controls. Cells are left approach, left avoid, right approach, right avoid. Check the five earlier flip rows 8, 12, 16, 20 and 24 in the movement margins. Compare successful avoidance with any approach improvement. General damage to avoidance would warrant more negation controls before attributing a general operator.
* **Goal feedback.** backpatch.json uses the 64 action prompts with the identical assistant prefix “I should step”. Substitute the norm-matched block 22 residual after block 4, 6 or 8. Compare same prompt, reversed goal and random state. A second intervention adds a goal contrast estimated on the other half of the objects, at 10% of the destination norm, with reversed and random controls. The goal contrast uses the assigned task label. Whole-state feedback can carry other information. A null result applies only to these interventions.

These are adaptations of [Copy Suppression](https://aclanthology.org/2024.blackboxnlp-1.22/), [Function Vectors](https://arxiv.org/abs/2310.15213) and [Hopping Too Late](https://aclanthology.org/2024.emnlp-main.781/). They are exploratory tests on a different model and task. Run python3.13 -m unittest -v for CPU tests using tiny random weights and synthetic tokens.

## Round 4 · does a late block overturn a correct turn?

From the repository in your existing Round 3 environment run

~~~powershell
git pull --ff-only
python3.13 round4.py
~~~

The script uses the model revision recorded in results_v3/config.json and replays saved text without generating new answers. To reduce memory or repeat a completed run use a fresh directory, for example python3.13 round4.py --batch 2 --out results_v4_small. Send results_v4/summary.txt and curves.json first. trials.json contains the individual traces. The results directories are gitignored. To stage the new outputs explicitly use the following command and review the staged list.

~~~powershell
git add -f -- results_v4/*.json results_v4/summary.txt
git diff --cached --stat
~~~

### Reading the curves

At the position predicting the direction, each zero-based decoder block passes through Qwen's final RMSNorm exactly once and then its own vocabulary head. The last readout is checked against the native forward pass. The primary margin is logsumexp(left variants) minus logsumexp(right variants), including case and leading spaces. Positive means left. trials.json also stores individual logits in tokens.json order (left group then right), and the actual top vocabulary token at each depth.

* **side** replays the eight mirrored pairs immediately before their first left/right word. Each pair has identical assistant prefix IDs. **copy** replays the original one-word control on different objects. Score the saved first mention even if the Round 3 final-line parser abstained.
* **Crossed controls** hold the 16 side scenes fixed. Compare short vs explanation instructions with either an empty assistant turn or the exact saved explanation prefix. explainPrefix duplicates side as a consistency check. Empty-prefix logits may favor unrelated tokens. Check nativeSide and native_correct before inferring early exit would work.
* **action_move** scores the first explicit movement recommendation, manually indexed in MOVE against the committed action.json. The script verifies the source checksum. **action_first** separately scores the first directional mention, often the object's position. The original prefix IDs are exact for first mentions. Later boundaries use retokenized reply text up to the selected word, leaving its leading space for the predicted token. These recommendations can follow earlier position words. For the two boat trials at rows 16 and 17 the printed final answer disagrees with the recommendation. Inspect native replay agreement in the summary.
* **lost** counts correct intermediate preferences that are wrong at the final block. **gained** counts the reverse. Check paired successes and all four action cells. A constant left or right bias can reach 50%. Ties count as incorrect.

A candidate override would show many complete correct side pairs at the same intermediate depth, followed by systematic losses and a functioning copy control. Inspect the full vocabulary and matched controls. A sign change on a raw logit lens can reflect readout misalignment. It does not establish a causal mechanism or an effective early-exit policy. Prompt effects cannot by themselves locate an earlier computation. Block selection on these eight pairs is exploratory. A held-out replication and causal intervention would be needed. This study probes live states across depth, separate from the earlier J-lens dictionary and NOW/LATER interventions.

## Round 3 · start here

Use the CUDA PyTorch environment from Round 2. Run in PowerShell from the repository directory.

~~~powershell
git pull --ff-only
python3.13 round3.py
~~~

Upload results_v3/summary.txt and the JSON files for review. Git ignores results directories by default. To stage only these files from PowerShell use the following command and review the staged list.

~~~powershell
git add -f -- results_v3/*.json results_v3/summary.txt
git diff --cached --stat
~~~

The script runs 256 greedy generations of up to 64 new tokens, then replays prefixes on the same frozen model. It saves each finished construction and replay arm. Repeating the command with the same configuration reuses those files. For reduced memory use python3.13 round3.py --batch 4 --out results_v3_small. Use a fresh folder after code changes. A full grid for every construction is available with --all --out results_v3_all.

### P49 · when does a direction become readable?

The copy task repeats Round 2's left-first side/chat/direct prompts. Other constructions use the second eight nouns and invite a brief explanation. Check behavior.json and inspect the actual replies in each task file. Parsing accepts a final direction line or standalone answer, tolerates basic Markdown and counts ambiguous replies as incorrect. Capped and unparsed responses can hide correct reasoning. Check them before concluding that a task failed.

The grid always includes copy, clock, rotation and the action factorial. Clock and rotation are diagnostics for the previous sign reversal even if behavior is weak. Other constructions enter at 75% strict accuracy and at least half the pairs both correct. This exploratory selection uses the same responses as the analysis.

* Natural replay ends before the first explicit left/right word. Other contextual clues can remain. Only complete pairs or quartets contribute. Later offsets may have few survivors. Compare each offset with the same pairs at zero. Sign transitions are in the JSON.
* Scaffold and neutral text are forced **inside the assistant turn**. Both compare identical tokens within each pair at offsets 0, 1, 2, 4, 8, 12 and 16. The last offset need not end a sentence. A token shift here is a readout, not a parsed answer.
* A fixed axis at each block comes from the eight Round 2 explicit statement pairs at the final period. Reported cosines compare the right-minus-left state with this lexical axis. The grid uses zero-based block outputs before final normalization. Summary columns show 14, 22 and 27. JSON retains every block. Copy shares reference nouns. A sign change alone does not demonstrate a motor command.

### P51 · which side should the body step toward?

Each object appears on both sides under both goals. A small sideways step toward an object on the left goes left. Moving away goes right. The model receives both position and goal. It does not choose the goal itself.

Fit separate position, goal and action axes on eight objects using approach/avoid. Test on eight different objects with closer/farther wording, changed question order and different position phrasing. The signed action interaction is (right approach + left avoid − left approach − right avoid)/4. A pure position effect cancels. Positive approach shift and negative avoid shift together are stronger evidence than a positive interaction alone.

Read action_*.json for transfer of each contrast, held-out single-state accuracy, complete four-choice successes and alignment with the lexical axis. Accuracy uses a training-only center. Natural arms can lose complete quartets before the first offset. Forced arms retain them. Compare against generated behavior and check all four cells. This is a decoding study. No causal patching, lens rank audit or autonomous gallery control is included in this round.

### P54 · standalone exact compass

Run python3.13 compass.py for a four-turn landmark demonstration. Compass.observe stores a body-relative right/forward observation in world coordinates. Call advance with the actual executed clockwise turn in radians and signed travel after turning. Use read to recover the current bearing, distance and quadrant. The coordinate convention matches Experiment5. Perfect odometry is assumed. The reference does not supply answers to Qwen.

Run python3.13 -m unittest -v for offline checks. The integration test uses a tiny random Qwen3 and fixture answers. No pretrained conclusions follow from those tests.

## Round 2

Use the same CUDA PyTorch environment as the first run. From the repository directory in PowerShell, run

~~~powershell
git pull --ff-only
python3.13 diagnostics.py --lens cached
~~~

Both tracks share one model load. Geometry runs first, regardless of behavioral accuracy. The command uses the optional local Experiment6 lens cache when available. Omit --lens to skip it or pass the path to Qwen3-1.7B.pack.pt. No pack download is required. The model weights must still be available. For a smaller batch or a repeat use a fresh folder, for example python3.13 diagnostics.py --batch 4 --out results_retry.

Start with results_v2/summary.txt. The original results/ and run.py protocol are preserved. No new head patching runs automatically.

### Track A · Does answer formatting hide sensitivity?

The original literal BA logits moved toward the correct direction in 8/8 pairs (mean +8.203125), although the forced choice was always A. Capitalization remains a hypothesis until the top tokens are inspected.

* 5,280 binary prompts cover eight constructions, five codebooks, two rule orders and three formats. Chat uses the original wording for literal, clock and compass. Two-shot chat balances example order over objects while holding it fixed within each pair. Completion uses plain text with no assistant wrapper.
* behavior.jsonl logs each prompt, exact candidate logits, variant margin and top ten token IDs, decoded strings and logits. tokens.json lists exact single-token variants, including capitalization and leading spaces. A/B stay uppercase. samples.json contains two short greedy chat replies per construction.
* behavior.json separates original spellings and log-summed variant scores by rule order. The balanced result averages variant margins across orders. Native accuracy counts a top token in the correct variant set. Raw accuracy requires a positive correct-minus-other margin. Ties fail. Centering subtracts the mean midpoint of all other pairs in that condition. This exploratory calibration uses the evaluation distribution and cannot establish standalone accuracy. The paired shift is right-minus-left answer margin on the right scene minus that margin on the left scene. It cancels constant bias.
* North and south overlap with compass examples. Templates, objects and mappings recur. Do not pool these as independent replications.

### Track B · Does a left/right axis survive new wording?

We fit the mean right-minus-left difference on eight explicit object pairs, separately at every post-block residual and every query-head output before o_proj. All readouts use the same standalone final period with no chat template. Test objects are disjoint. The axis stays fixed across test constructions. explicit and side retain the lexical cue. Clock digits, spelled clock numbers, nautical terms, rotation and the four facings test transfer. The number-only condition checks whether 9 versus 3 alone gives a similar result.

residual.json and heads.json include signed projections in axis units, cosine means and positive counts. axes.pt holds the training differences. Layer and head indices start at zero. NS-both and EW-both count objects with positive projections under both opposite facings. Relative averages the two signed projections. Absolute takes their half-difference. A fixed east/west preference should cancel in the relative average. These checks cover four orientations and cannot by themselves establish general navigation. The optional lens.json repeats the analysis on standardized LilBuddy word scores at the pack's single depth (depth 15 corresponds to block 14). This is a readout-space comparison, not an orthogonal projector.

The summary also lists the eight P37 heads. Head scores measure decodability. Selecting peaks across hundreds of heads requires fresh validation and causal tests. Retain the original both-correct requirement for subsequent behavioral patching.

## Original protocol

## Run on Windows

Use your existing CUDA PyTorch environment from Experiment6. The first run downloads Qwen/Qwen3-1.7B if it is missing from your Hugging Face cache.

~~~powershell
python3.13 -m pip install -r requirements.txt
python3.13 -c "import torch; print(torch.cuda.is_available())"
python3.13 run.py
~~~

Check for True before the long run. CPU fallback is slow. The model stays frozen. CUDA uses BF16 when supported, otherwise FP16. Only the gradient pass retains the backward graph. Try an even smaller batch and a fresh output directory if memory runs short.

~~~powershell
python3.13 run.py --batch 2 --out results_small
~~~

The default run prints all Gate 1 results, then scans the compass task if its binary direct score reaches 85%. Results go to results/compass/. Share summary.txt and gate2.json if present. Gate 1 alone can be run with a separate output directory. To test clock-relative direction independently use the second command.

~~~powershell
python3.13 run.py --gate1-only --out results_screen
python3.13 run.py --task clock
~~~

Use --task literal as a word-copying control. Every invocation reruns screening. Occupied output folders are protected. The scan checkpoints raw scores after each layer but does not resume automatically. For a completed folder, regenerate the summary with python3.13 report.py results/compass.

## Read the evidence

* **Gate 1, P41 and P46.** Multiway questions cover all eight starting orientations and four or eight relative bearings. Clock questions use a 12 o'clock reference. Binary questions compare quarter turns with direct words, A/B, B/A, blue/yellow and yellow/blue. Each answer must tokenize as one exact token. Forced accuracy compares the offered next-token logits. Native top-1 checks the whole vocabulary, so formatting alone can lower it. trials.jsonl includes prompts and candidate logits. A repeated template with different nouns provides limited diversity.
* **Discovery.** Gate 2 requires at least six pairs with both forced answers correct. Only direct-word discovery cases select heads. Test cases change the nouns and sentence order while retaining the same angular relationships. Each test codebook is filtered separately. Always check eligible counts. All clean test accuracies are 100% by selection. The results describe successful pairs only. Weak performance on a codebook limits transfer claims even when selected pairs look strong.
* **P42.** At the final prompt position after each decoder block, d averages right minus left states and g averages the gradient of right minus left logits. directions.pt stores the discovery vectors. The paired score asks whether the right state projects higher than its matched left state. Accuracy uses the discovery mean as threshold. Inspect the layer curves in gate2.json. The fixed middle block (index 14 for 28 blocks) receives an opposite-turn d intervention and a norm-matched coordinate permutation. The signed logit margin is correct minus alternative. A negative margin favors the opposite answer.
* **P44 and P45.** Swap one query head at a time immediately before o_proj, or the whole MLP output, at the final prompt position. Rank by discovery margin loss. Test cumulative groups of 1, 2, 4 and 8 heads, best MLP, ten layer-matched random groups of eight and the [eight original P37 Qwen heads](https://github.com/anttiluode/OffsetResolvedJspaceLens/blob/main/runs/circuitlens_results.txt). Indices are zero-based. Mean interventions replace selected components by their direct discovery means, which can also disrupt formatting. Compare top8 with random groups of the same size. This tests local necessity and transfer. Earlier token positions and sufficiency remain open.
* **P46.** The same_token condition swaps opposite physical turns across reversed codebooks. For example, left reported as A donates to right reported as A. Correctness is required for all four prompts. A turn-sensitive intervention should reduce the recipient margin despite the shared answer token. Compare with its own clean subset and random controls. Changing the codebook also changes context. Even a strong effect needs replication and unrelated-task controls before claiming spatial specificity.

Gate 2 uses binary questions independently of multiway performance. Low compass performance is useful data. A clock or literal success alone cannot establish compass arithmetic. P43 (unseen-angle interpolation) and P47–48 (visual navigation) are deferred. No physical motor circuit is assumed.

## Offline validation

Run python3.13 -m unittest -v with PyTorch and the pinned Transformers installed. These tests use a tiny randomly initialized Qwen3, a synthetic tokenizer and a forced eligibility fixture for the scan. They exercise hooks, gradient capture, paired ordering, answer remapping, scoring and report generation. They say nothing about pretrained performance.
