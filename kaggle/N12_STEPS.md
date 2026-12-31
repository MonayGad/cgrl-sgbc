# N12 on Kaggle: review runs in five notebooks (Amendments 19 to 21)

798 runs, about 10 h of GPU time per notebook (an estimate; the runs on larger graphs have never been timed).
The five notebooks are independent. Best: five accounts at the same time. On one account the weekly GPU quota
(30 h) is enough for two, at most three, notebooks per week.

## Once

1. Upload `dist/cgrl-code.zip` as a **new version** of the `cgrl-code` dataset. Share `cgrl-code` and `cgrl-pools` with the other accounts, or upload copies there.
2. Import one notebook per account: `N12A_review_runs.ipynb`, `N12B_...`, `N12C_...`, `N12D_...`, `N12E_...`. Never run the same letter on two accounts.

## Session 1 of each notebook (up to about 11 h)

1. Inputs: `cgrl-code` (the new version) and `cgrl-pools`. Nothing else.
2. Settings: Accelerator **GPU T4 x2**, Internet **On**.
3. *Save Version → Save & Run All (Commit)*. The page can be closed.
4. At the end download `review_runs_<letter>_results.json.gz` and send it.

## Session 2 (short), if the log says `RUN AGAIN`

1. Open the same notebook, *Add Input → Notebook Output Files* → the session 1 version of **this** notebook. Keep the two datasets.
2. *Save Version → Save & Run All (Commit)*.
3. When the log says `PART <letter> DONE`, download the results file and `review_runs_<letter>_summary.json` and send them.

## If something stops

* **A cell stops with an assertion:** send the log and `tests_gpu.txt`. Finished runs are kept in the output.
* **"another torch version than the previous session":** in the notebook's settings choose the environment of session 1 (*Environment → Pin to original environment*).
* **Do not** change the `cgrl-code` version between the sessions of a notebook, and use the same version on all accounts.
