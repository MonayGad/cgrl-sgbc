# Phase 9 on the 6 Kaggle accounts

Bundle **0907708** (`dist/cgrl-code.zip`), Amendment 14. Evaluation only, no training. Each account
evaluates the checkpoints it trained in Phase 8.

## Once

1. **Upload the code.** On the main account, upload `dist/cgrl-code.zip` as a **new version** of `cgrl-code`.
   The other accounts see it through the share. The new Topology Zoo and noise pools are inside it, so no
   new dataset is needed.
2. **Import the notebooks**, one per account, on the account that ran the matching N08 shard:

   | Account | Notebook |
   |---|---|
   | 1 | `kaggle/N09_shard0.ipynb` |
   | 2 | `kaggle/N09_shard1.ipynb` |
   | 3 | `kaggle/N09_shard2.ipynb` |
   | 4 | `kaggle/N09_shard3.ipynb` |
   | 5 | `kaggle/N09_shard4.ipynb` |
   | 6 | `kaggle/N09_shard5.ipynb` |

## One session per account (all 6 at the same time)

* **Settings:** GPU T4 x2 · Internet On.
* **Inputs:**
  * `cgrl-code` (version 0907708);
  * `cgrl-pools`;
  * *Add Input → Notebook Output Files* → **N08_shardK**, the version that printed `SHARD K DONE`.
* **Run:** *Save Version → Save & Run All*.
* **Check the log:**
  * `code commit: 0907708...`;
  * `C1 pools match: True | Phase 9 pools match: True`;
  * `Phase 8 output: ... | 209 runs` (the number differs per shard: 209–220).
* **When it finishes:**
  * It prints `PHASE 9 SHARD K DONE`, and the line `runs whose checkpoints do not reproduce training: 0`.
  * Download `phase9_shardK_results.json.gz` and send it.
* **If it prints `RUN AGAIN`:** run again with **this session's output** added as an input as well (keep the N08 output attached).

## If something goes wrong

* **`the attached Phase 8 output is not shard K, or it is incomplete`:** the wrong N08 version is attached. Attach the one that printed `SHARD K DONE`.
* **A test fails:** send the log and `tests_gpu.txt`.
