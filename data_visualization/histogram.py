import sys
import matplotlib.pyplot as plt
import pandas as pd


def histogram(df: pd.DataFrame, course: str) -> None:
    data_0 = df[df['Hogwarts House'] == 'Gryffindor'][course].dropna()
    data_1 = df[df['Hogwarts House'] == 'Hufflepuff'][course].dropna()
    data_2 = df[df['Hogwarts House'] == 'Ravenclaw'][course].dropna()
    data_3 = df[df['Hogwarts House'] == 'Slytherin'][course].dropna()

    fig, ax = plt.subplots(figsize=(12, 7))

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    labels = ['Gryffindor', 'Hufflepuff', 'Ravenclaw', 'Slytherin']

    data_to_plot = [data_0, data_1, data_2, data_3]

    ax.hist(data_to_plot, bins=30, stacked=True, color=colors, label=labels)

    ax.set_title(f"Distribution of scores for {course}")
    ax.set_xlabel(f"{course} scores")
    ax.set_ylabel('Number of students')
    ax.legend(title='Houses')

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    try:
        args: list[str] = sys.argv[1:]
        if len(args) != 1:
            raise Exception(f"Wrong number of args \nExample: {__file__} my_dataset_path.csv")

        with open(args[0], 'r') as dataset:
            df: pd.DataFrame = pd.read_csv(dataset)

        if 'Hogwarts House' not in df.columns:
            raise Exception(f"Hogwarts House column not found in dataset\n")

        courses = df.select_dtypes(include=['float64', 'int64']).columns
        courses_to_plot = [course for course in courses if course != 'Index']
        
        for course in courses_to_plot:
            histogram(df, course)

    except Exception as e:
        print(e)