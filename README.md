# Bank Marketing with Spark MLlib

Predicting whether a bank client will subscribe to a term deposit after a
telemarketing call, using Apache Spark (PySpark and Scala).

This is Lab 01 of the *Big Data Analytics* course in the MSc Data Science
program at VNU University of Science, Hanoi. The same workflow is
implemented twice: as a Jupyter notebook in Python and as a standalone Scala
application.

## Data

[UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)
(`bank-additional-full.csv`): 41,188 calls made by a Portuguese bank between
May 2008 and November 2010. Each row has 20 input features (10 numeric, 10
categorical) including five macroeconomic indicators (employment variation
rate, consumer price and confidence indices, Euribor 3M, number of employees).
The target `y` is `yes`/`no` and only about 11% of rows are positive.

The file is not included in the repo. See [`data/README.md`](data/README.md).

## What the lab covers

1. **DataFrame API** - schema, grouping (`education`, `age`), descriptive
   statistics, selecting columns by data type from `df.schema`.
2. **Feature transformation** - `StringIndexer`, `OneHotEncoder`,
   `VectorAssembler`, first step by step (`df0` → `df5`), then as a `Pipeline`.
3. **Classification** - logistic regression with L2 regularization at the end
   of the pipeline; saving/loading the fitted `PipelineModel`; checking
   convergence from the objective history.
4. **Evaluation** - ROC/AUC on a held-out 20% test set, F-measure by threshold
   and choosing the threshold that maximizes it, 5-fold `CrossValidator` over
   `regParam` × `elasticNetParam`.
5. **Feature set comparison** - the 10 features suggested in the lab vs. all
   20 features vs. all features without `duration`.

A note on `duration`: the call length is only known after the call ends, and
a call of 0 seconds always means `no`. It is very predictive but leaks the
outcome, so the "without duration" experiment is the number that matters if
the model is meant to choose who to call.

## Results

Logistic regression, 80/20 split (seed 1234, 32,950 train / 8,238 test). F1 is
for the `yes` class, with the threshold set to the value that maximizes
F-measure on the training set.

| Features | Vector size | Test AUC | Test F1 (yes) | Threshold |
|---|---:|---:|---:|---:|
| 10 numeric + marital + education | 22 | 0.921 | 0.579 | 0.218 |
| 10 features from the lab | 30 | 0.914 | 0.566 | 0.219 |
| All 20 features | 63 | **0.931** | **0.600** | 0.231 |
| All 20 except `duration` | 62 | 0.785 | 0.482 | 0.210 |

- Moving the threshold from 0.5 to 0.218 raises test F1 from 0.449 to 0.579
  on the baseline model. AUC is unchanged since it does not depend on the
  threshold.
- 5-fold cross-validation over `regParam` ∈ {0, 0.001, 0.01, 0.1} and
  `elasticNetParam` ∈ {0, 0.5} gives a best mean AUC of 0.924; regularization
  barely matters here (train AUC 0.923 vs. test 0.921, so there is little
  overfitting to fix).

<p>
  <img src="figures/roc_curve.png" width="38%">
  <img src="figures/f_measure_by_threshold.png" width="52%">
</p>

## Project layout

```
.
├── data/                      # put full.csv here (not tracked)
├── figures/                   # plots written by the notebook
├── notebooks/
│   └── bank_marketing.ipynb   # PySpark version, follows the lab questions in order
├── scala/
│   ├── build.sbt
│   └── src/main/scala/lab01/BankMarketing.scala
└── requirements.txt
```

## Running

Python (Spark 3.5, Java 11/17):

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook bank_marketing.ipynb
```

Scala (sbt 1.10, Scala 2.12):

```bash
cd scala
sbt "run ../data/full.csv output"
```

The Scala job prints the same results as the notebook and writes the fitted
pipeline to `output/lr-pipeline` and the F-measure/threshold table to
`output/f-measure`.

## Tools

Apache Spark 3.5 (Spark SQL, MLlib), Python, Scala, pandas, matplotlib.
