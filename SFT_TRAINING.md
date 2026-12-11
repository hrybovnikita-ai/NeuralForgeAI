# SFT training

Run these PowerShell commands from `NeuralForgeAI`. Full training is opt-in;
the upgrade verification only ran the bounded smoke command below.

```powershell
.venv/Scripts/python.exe -m pytest tests/test_sft_engine.py ai_engine/nlp ai_engine/data_engine -q
```

The default dataset is `datasets/instructions/dolly_5000_256`: 2,326 train,
290 validation and 292 held-out test examples (the 5,000-source dataset was
filtered during preparation). Files and existing checkpoints are not modified.
`--dataset-dir` accepts any directory containing `train.jsonl`,
`validation.jsonl`, and `test.jsonl` with instruction/response records.
All examples must fit the selected sequence length; no silent truncation occurs.

Smoke test (one epoch, four train examples, four validation examples, all test examples):

```powershell
.venv/Scripts/python.exe -m ai_engine.nlp.sft_training --dataset-dir datasets/instructions/dolly_5000_256 --seq-len 256 --smoke --checkpoint-name dolly_256_smoke_v1 --device cpu --cpu-threads 4 --log-every 1
```

Full training (not run automatically):

```powershell
.venv/Scripts/python.exe -m ai_engine.nlp.sft_training --dataset-dir datasets/instructions/dolly_5000_256 --base-checkpoint models/llm_v2_model.pt --checkpoint-name dolly_256_v1 --epochs 10 --seq-len 256 --batch-size 2 --gradient-accumulation-steps 8 --lr 0.00005 --scheduler cosine --warmup-steps 10 --max-grad-norm 1.0 --patience 3 --device cpu --cpu-threads 4
```

Use a new checkpoint name for each fresh run. Existing best/last paths cause a
failure instead of overwriting another run. `--output-dir` changes the destination.
Smoke mode appends `_smoke` to the requested name. Training writes separate
`<name>_best.pt` and `<name>_last.pt` files using atomic replacement.
Both contain optimizer, scheduler, Python/PyTorch/CUDA and shuffle-generator RNG
states, epoch/update counters, early-stopping state, tokenizer SHA-256, and
SHA-256 fingerprints for all three dataset splits.

Resume the full run with the same settings and total epoch budget:

```powershell
.venv/Scripts/python.exe -m ai_engine.nlp.sft_training --dataset-dir datasets/instructions/dolly_5000_256 --checkpoint-name dolly_256_v1 --resume models/dolly_256_v1_last.pt --epochs 10 --seq-len 256 --batch-size 2 --gradient-accumulation-steps 8 --lr 0.00005 --scheduler cosine --warmup-steps 10 --max-grad-norm 1.0 --patience 3 --device cpu --cpu-threads 4
```

Resume operates at completed epoch boundaries; an interrupted epoch is replayed
from the previous last checkpoint. Keep the accompanying best checkpoint.
Use `--stop-after-epochs 1` to deliberately pause after an epoch while preserving
the full schedule. Changing the data, tokenizer, device or training settings is
rejected. Exact CPU resume is covered by a bit-for-bit comparison test; CUDA
kernels may be nondeterministic.

Only response tokens (including EOS) contribute to loss. Accumulation normalizes
by the actual response-token count, including partial final windows, before
gradient clipping. Scheduling advances once per optimizer update. Early stopping
and best-model selection use validation only. Test loss/perplexity use the best
checkpoint after training finishes and never select a model.

Evaluate a custom checkpoint on the complete held-out split:

```powershell
.venv/Scripts/python.exe -m ai_engine.nlp.chat_evaluate --checkpoint models/dolly_256_v1_best.pt --dataset-dir datasets/instructions/dolly_5000_256 --output reports/dolly_256_v1_test.json --cpu-threads 4
```

Add `--generation` for greedy exact-match/F1 and generation latency metrics.
Reports refuse to overwrite an existing output. Evaluation defaults to
response-token-weighted cross entropy and perplexity.

```powershell
.venv/Scripts/python.exe -m ai_engine.nlp.chat_generate --checkpoint models/dolly_256_v1_best.pt --prompt "What is machine learning?" --tokens 80 --cpu-threads 4
.venv/Scripts/tensorboard.exe --logdir runs
```

Chat retains its legacy checkpoint defaults and `--smoke` compatibility.
Both chat and training verify tokenizer fingerprints and load checkpoints with
`weights_only=True`. `--tokenizer` supports an explicit compatible tokenizer.
CPU execution pre-tokenizes the dataset once and defaults to four or fewer
threads. Progress prints optimizer updates, loss and training ETA; TensorBoard
records learning rate, gradient norm, update throughput, ETA, train/validation/test
loss and validation/test perplexity. ETA excludes validation, checkpoint I/O and
final test evaluation.

Upgrade verification: `dolly_upgrade_check_smoke_best.pt` evaluated on all 292
test examples with loss **6.999461353774938**, perplexity **1096.0426201772718**.
The standalone evaluator reproduced those metrics in
`reports/dolly_upgrade_smoke_test.json`. These are smoke results, not full-training
quality measurements. The broader `pytest tests ai_engine/nlp ai_engine/data_engine`
run was blocked during collection by the pre-existing missing `torchvision`
dependency in backend/vision imports.
