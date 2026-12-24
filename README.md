# DS310 Stock Classification Project

A classification project completed for DS 310 at Penn State in Fall 2026.

[Portfolio project card](https://michael-shepherd.vercel.app/?project=ds310project2)

The goal was to predict whether a stock should be bought at the start of the year based on financial data. I compared tree models, financial features, and a pretrained tabular classifier, then combined their scores.

## Final Result

| Result | Value |
| --- | ---: |
| Final private rank | **3** |
| Private Kaggle ROC AUC | **0.68665** |
| Public Kaggle ROC AUC | **0.73972** |
| Public rank in the saved screenshot | **1** |
| Entries in final private screenshot | 8 |
| Training rows | 3,459 |
| Test rows | 1,488 |
| Supplied predictor columns | 222 |

Team9 finished **3rd on the private leaderboard with ROC AUC 0.68665**. The November 2, 2026 screenshot shows the completed competition and final standings. The earlier November 1 screenshot records public rank 1 with ROC AUC 0.73972 after seven submissions. The final private screenshot shows eight entries. The public leaderboard used about 71% of the test data and the private leaderboard used the other 29%. The private result is the final team result; this screenshot does not identify which submission produced it.

[Read the report](report/classification_report.pdf) or [open the final notebook](analysis/classification_analysis.ipynb).

![Final private leaderboard](report/private_leaderboard_881.png)

![Public leaderboard snapshot](report/leaderboard_873.png)

## Approach

I checked missing values and duplicate inputs, added financial ratios and sector features, and compared LightGBM, Extra Trees, CatBoost, and random forests. The final recipe adds a TabICL classifier using its public pretrained weights and reduced inputs.

The model combines predictions using nested rank averages. The final step is 40% v4 rank and 60% pruned TabICL rank. Each component averages five fitting folds. Continuous scores are submitted because the competition measures ROC AUC.

## Submission Results

| Version | Public ROC AUC |
| --- | ---: |
| v1 | 0.70745 |
| v2 | 0.72626 |
| v3 | 0.73208 |
| v4 | 0.73632 |
| v5 | 0.73558 |
| v6 | 0.73414 |
| Final v7 | **0.73972** |

These are measured public scores from the saved submission screenshot. The original training logs were written before the v7 Kaggle evaluation and are preserved unchanged. The measured result is recorded separately in results/leaderboard_result.json.

## Repository Structure

```text
analysis/       Final notebook for the selected recipe
assignment/     Course handout and sample notebook
data/           Supplied competition CSV files
development/    Archive manifest and history notes
report/         Final PDF, editable source, and screenshots
results/        Validation records, score history, and licenses
src/            Final model features, settings, and reproduction code
submissions/    Original scored v7 predictions
requirements.txt
requirements-lock.txt
```

The local folder also keeps all original work in development/Versions.zip and the final saved models in models/. These large files are excluded from Git. The original Canvas ZIP is kept in Final_Submission/ locally.

## Run the Notebook

Use Python 3.12 and install the recorded packages:

```bash
python -m pip install -r requirements.txt
```

Open analysis/classification_analysis.ipynb and run the cells in order. It works from the repository root or analysis folder. The optional full refit is available from the repository root:

```bash
python -m src.reproduce
```

The default notebook run reconstructs the exact scored blend from recorded v4 and TabICL component predictions. It compares the result with the unchanged scored file within 0.000000000001. This is artifact reconstruction, not fresh inference.

Set `REFIT_MODELS = True` in the notebook for a full refit, or use `python -m src.reproduce`. The refit fits the selected models from the supplied training data without requiring earlier experiment folders. It downloads the pinned public TabICL checkpoint if it is missing locally and verifies its SHA256. No stock rows are sent to an external prediction service. Both modes write reproduced/submission.csv. The full refit records differences from the scored file in reproduced/verification.json. The scored file stays unchanged.

Run `python scripts/verify_repository.py` for the quick data, submission, and code checks without retraining.

The full selected recipe is substantial and CPU inference takes time. Exact package versions and a CPU PyTorch index are recorded. Different package versions or hardware can affect reproduction. The complete original search notebook remains in the local archive.

## Reproduction Check

The selected recipe was refitted during repository preparation in two stages. All 25 tree fits and five TabICL fits were rebuilt. The tree reference matched exactly. The final scores differed above 0.000001 for 105 rows, with a largest difference of 0.02136. All those rows have identical predictors, Financial Services as the sector, and every numeric value missing. The original TabICL means separated those identical rows by about 0.000000022. Ranking magnified small numerical differences. See results/refit_verification.json.

The default reconstruction uses the recorded component predictions and matches the scored artifact exactly. It is not evidence that a new refit reproduces every original score. The original saved model inference was verified separately during competition development. The large saved models remain local.

## Validation and Lessons

The selected v7 recipe improved mean fold AUC from 0.713961 to 0.718538 on the confirmation schedule and from 0.720205 to 0.721791 on a second schedule. Four of five folds improved in each comparison. The largest loss on the second schedule was 0.01759 AUC.

These checks reused development records. Different fold assignments did not create a fresh independent test set. V5 and v6 showed that a better local score can still give a worse Kaggle result. I would keep a separate validation set and use fewer public checks next time.

Combining different model types helped more than only making one model larger. Saving settings, seeds, and model artifacts made the final result easier to verify.

## Tools and Sources

Python, Jupyter Notebook, NumPy, pandas, SciPy, scikit learn, LightGBM, CatBoost, and TabICL with CPU PyTorch.

[Kaggle competition](https://www.kaggle.com/competitions/ds-310-project-2-fall-2026) Â· [TabICL implementation](https://github.com/soda-inria/tabicl) Â· [Model card](https://huggingface.co/jingang/TabICL)

The TabICL license and checkpoint source details are retained in results/rules_and_licenses. The course data and assignment materials retain their original rights. AI assistance was used for coding, comparisons, verification, and report drafting.

## Author

**Michael Shepherd**

Data Science, Penn State University
