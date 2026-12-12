# QwenMotorCircuit · Experiment 7

Can frozen Qwen3-1.7B carry a relative turn across changes in the word used to report it? This first study covers P41, P42 and P44–P46. It uses no generated reasoning, images or external movement controller.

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
