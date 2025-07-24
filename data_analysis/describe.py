import pandas as pd
import sys
import calcs

OPERATIONS = {'count': calcs.count,
    'mean': calcs.mean,
    'std': calcs.std,
    'min': calcs.min,
    '25%': calcs.botq,
    '50%': calcs.median,
    '75%': calcs.topq,
    'max': calcs.max,
    'iqr': calcs.iqr,
    'skew': calcs.skew,
    'kurt': calcs.kurt,
    'missv': calcs.missv,
    'missp': calcs.missp,
}

def describe(df: pd.DataFrame) -> None:
    table: dict = {op: [] for op in OPERATIONS.keys()}
    valid_columns = []
    for i, column in enumerate(df.columns):
        if df[column].dtypes not in ['float64', 'int64']:
            continue
        valid_columns.append(column)
        for op, func in OPERATIONS.items():
            try:
                table[op].append(func(list(df[column])))
            except Exception as e:
                print(e, op, column)

    # Columns
    print("\t", end="")
    for name in valid_columns:
        print(name, end="\t")
    print("\n")

    # Operations Rows
    for op in OPERATIONS.keys():
        print(op.capitalize(), end="\t")
        for i, val in enumerate(table[op]):
            nval = round(val, 2)
            print(nval, end=" "*(len(valid_columns[i]) - len(str(nval))))
            print(end="\t")
        print("\n")

if __name__ == '__main__':
    try:
        args: list[str] = sys.argv[1:]
        if len(args) != 1:
            raise Exception(f"Wrong number of args \nExample: {__file__} my_dataset_path.csv")
        with open(args[0], 'r') as dataset:
            df: pd.DataFrame = pd.read_csv(dataset)
        df.fillna(0, inplace=True)
        describe(df)

        # official pandas.describe()
        print(df.describe())
    except Exception as e:
        print(e)
