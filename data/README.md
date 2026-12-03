# Data

The CSV is not committed. Download `bank-additional.zip` from the
[UCI repository](https://archive.ics.uci.edu/dataset/222/bank+marketing),
unzip it and copy `bank-additional-full.csv` here as `full.csv`:

```
data/full.csv   # 41,188 rows, ';' separated
```

Both the original header (`emp.var.rate`, `day_of_week`, ...) and the camelCase
version used in class (`empVarRate`, `dayOfWeek`, ...) work; the code renames
the dotted columns when it reads the file.

Source: S. Moro, P. Cortez and P. Rita. *A Data-Driven Approach to Predict the
Success of Bank Telemarketing.* Decision Support Systems, 62:22-31, 2014.
