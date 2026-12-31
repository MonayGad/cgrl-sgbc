# Phase 8 on 6 Kaggle accounts

Bundle **deca270** (`dist/cgrl-code.zip`). Split frozen in `configs/frozen/phase8_shards.json` from N08-pilot v2:
* no MPS, 2 workers per GPU;
* about 8.45 h of jobs per account.

Amendments 6–11 apply.

## Once, before anything

1. **Upload the code.** On the main account, upload `dist/cgrl-code.zip` as a **new version** of the `cgrl-code` dataset.
2. **Give every account the two datasets** (`cgrl-code` and `cgrl-pools`). Use the dataset's **Share** setting with the other 5 accounts, or each account uploads its own copy. The notebooks verify every pool file by hash, so a copy is checked too.
3. **Give each account its notebook.**

   | Account | Notebook |
   |---|---|
   | 1 | `kaggle/N08_shard0.ipynb` |
   | 2 | `kaggle/N08_shard1.ipynb` |
   | 3 | `kaggle/N08_shard2.ipynb` |
   | 4 | `kaggle/N08_shard3.ipynb` |
   | 5 | `kaggle/N08_shard4.ipynb` |
   | 6 | `kaggle/N08_shard5.ipynb` |

   Each notebook knows its shard. Do not edit it, and never run the same shard on two accounts.

## Session 1 (block 1, about 2.5–3 h), all 6 accounts at the same time

* **Settings:** Accelerator **GPU T4 x2** · Internet **On**.
* **Inputs:** `cgrl-code` (the deca270 version) and `cgrl-pools`. Nothing else.
* **Run:** *Save Version → Save & Run All*.
* **Check the log:**
  * the first line is `code commit: deca270...`;
  * then `same code, torch, CUDA, GPUs and Python as the pilot: True` (if `False`, the whole suite runs instead: about 20 min more, still fine);
  * then `this session: block 1 only | 45 jobs`.
* **At the end:** `BLOCK 1 DONE (shard K)`.
* **Send:** download `phase8_shardK_results.json.gz` (small) and send it.

## Session 2 (the rest, about 6.5–7 h)

* **Run:** open the same notebook and do *Add Input → Notebook Output Files*. Pick **this notebook's session-1 version**. Keep `cgrl-code` and `cgrl-pools` attached. Then *Save & Run All*.
* **Check the log:**
  * `previous session: ... | 45 jobs done there`;
  * then `this session: everything left`.
* **At the end:** `SHARD K DONE`.
* **Send:** download `phase8_shardK_results.json.gz` and `phase8_shardK_complete.json` and send them.
* **If it prints `RUN AGAIN`:** run once more, attaching only the **latest** session's output.

## Checkpoints (Phase 9)

The last session's output holds `phase8/ckpts/` (about 150 MB). Do not download it in the browser, and do not delete the notebook versions. Phase 9 attaches these outputs as inputs.

## If something goes wrong

* **A cell stops with an assertion:** send the log and `tests_gpu.txt`. Nothing is lost: finished jobs are in the output.
* **Kaggle kills or crashes a session:** run again, attaching the latest output that finished.
* **Failed jobs:** jobs that failed twice are listed at the end. The session goes on with the rest. Send the log.
