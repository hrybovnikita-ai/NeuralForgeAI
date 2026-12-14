# NeuralForgeAI audit — 2026-12-15 (UTC+2)

All items are VERIFIED unless marked UNVERIFIED. No training was started by this audit.

## Qwen LoRA v2
- Run resumed by the user at 00:14 from checkpoint-1100 (VS Code terminal) and finished 1200/1200 at 00:23:48. train_loss (run) 0.1632; eval_loss 0.1716; eval token acc 0.9386 (step 1200 = best).
- Final adapter == checkpoint-1200 adapter (sha256 c1f0446a...). 392 LoRA tensors, 18,464,768 params, all finite. optimizer.pt (392 states, step 1200), scheduler.pt (last_epoch 1200, lr 0), rng_state.pth (python/numpy/cpu/cuda) load OK.
- checkpoint-900 was rotated out by the Trainer (save_total_limit=3), not by this audit.
- Dataset sha256: train 7b2b746a..., validation 0271102f..., test e805e212... (manifest has no stored hashes to compare against).
- LEAKAGE: only 219 distinct instruction templates (digits masked) in train; 793/801 validation and 788/801 test rows share a template with train. Val/test metrics therefore measure template recall, not generalization.
- Independent 24-prompt EN/RU/UK eval (reports/eval_20261215/qwen_base_v1_v2_eval.json): base 18/24, v1 19/24, v2 15/24. Held-out test.jsonl assistant-only loss/acc (240 rows): base 2.29/0.655, v1 2.25/0.711, v2 0.045/0.996.
- Conclusion: v2 overfits to the synthetic template style (very short answers, arithmetic errors, made-up facts). Do not make it the default.

## LLM v3
- interrupt.pt == last.pt (sha256 4c249c72...), step 1022, training_config.max_steps 2000, fingerprints match the current llm_v3_hq memmap + tokenizer (combined 812e5188...).
- Backup: backups/llm_v3_resume_20261215_002441 (SHA256SUMS.txt, all match).
- Safe resume: .venv-gpu\Scripts\python.exe -m ai_engine.llm_v3.training --resume models/llm_v3/interrupt.pt --hq --extend-steps 978 --batch-size 2 --device cuda

## Code fixes (backups/code_fixes_20261215_003608)
1. llm_v3/training.py: CUDA RNG restore failed silently on CUDA resume (TypeError); now restored.
2. llm_v3/sft_training.py: no longer appends 7 seed rows to an existing SFT dataset; resume now checks dataset/tokenizer fingerprints.
3. training_recovery/recovery.py: the LLM plan now detects --hq from the checkpoint fingerprint (the API plan used to omit --hq).
