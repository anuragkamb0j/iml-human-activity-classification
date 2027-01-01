# Human Activity Classification from Wearable Sensors

Individual project for the CSL2010 Introduction to Machine Learning course (IIT Jodhpur). The task is to classify 5-second windows of wearable-sensor data into one of 12 physical activities. The competition was hosted on Kaggle and scored by accuracy.

## Data

The original data is the **MHEALTH dataset** (Banos, Garcia and Saez, 2014, UCI Machine Learning Repository, licensed CC BY 4.0): https://archive.ics.uci.edu/dataset/319/mhealth+dataset

The course data is derived from it. The course version uses 5 subjects for training and 3 different subjects for testing, 12 activities, and the same 23 sensor channels (chest, left ankle, right lower arm). The training file also has missing values and formatting problems, which is why Step 1 of the notebooks exists. Check the exact steps used to build the course version with the instructor, because the README does not record them.

The course data is **not included** in this repository. It belongs to a private course competition. To re-run the notebooks, you need the competition files (`train.csv`, `test.csv` and `sample_submission.csv`) placed in the folder the notebooks expect.

## Approach

1. **Loading.** The training file was damaged: about 16% of cells were missing or badly formatted (empty cells, `null`, `N/A`, placeholder `9999`, decimal commas). The test file was clean. The same loading code is used for both.
2. **Spike detection.** A Hampel filter (7-sample rolling median, 6 robust spreads) marks isolated spikes. Its scale floor and thresholds come from the training data only.
3. **Cleaning.** Marked spikes and missing cells are filled by linear interpolation along time within each window and sensor.
4. **Validation without subject IDs.** The data has no subject labels, so windows were grouped into 5 pseudo-subject chunks by clustering each activity separately. Cross-validation holds out one chunk at a time. Random splits were rejected because they scored 1.0, which is too optimistic when windows from the same person are nearly identical.
5. **Features.** 207 robust statistics per window: 9 statistics for each of the 23 channels (median, IQR, standard deviation, MAD, mean absolute first difference, zero-crossing rate, 0.5-3 Hz band energy, 5th and 95th percentiles).
6. **Models.** ExtraTrees (500 trees) was compared with logistic regression, an RBF SVM, gradient boosting and a 1D CNN, all on the same folds.

## Results

| Model | Validation (chunk CV) | Kaggle public | Kaggle private |
|---|---|---|---|
| ExtraTrees, 1000 trees (first submission) | not run on this split | 0.980 | 1.000 |
| ExtraTrees, 500 trees (final notebook) | 0.9535 | 0.985 | 0.995 |
| 1D CNN with 207 features | 0.878 | - | - |
| Logistic regression | 0.872 | - | - |
| RBF SVM | 0.871 | - | - |
| Gradient boosting | 0.884 | - | - |

Two final submissions were selected: the first submission and the final ExtraTrees model. Both are ExtraTrees on the same features, so they are not independent models.

## Limitations

- The validation folds are an approximation of subject-wise validation. Chunk-to-person matching is plausible for static activities and weaker for dynamic ones.
- Validation scores are used to compare variants of this pipeline. They are not a reliable way to rank different model families, because one family (RandomForest) scored higher on validation but lower on the public leaderboard.
- Public and private scores come from the Kaggle leaderboard and have about 1 point of noise.

## Notebooks

- `iml-project-notebook-1.ipynb`: first pipeline and the first submission.
- `iml-project-notebook-2.ipynb`: CNN and benchmark experiments on the same folds.
- `iml-notebook-final.ipynb`: the final ExtraTrees pipeline (validation and submission).

Each notebook is written to run on Kaggle, with the data at `/kaggle/input/competitions/iml-class-project/`.

## Note

AI tools helped draft some code. The design, validation choices and analysis are mine and are explained in the notebooks.
