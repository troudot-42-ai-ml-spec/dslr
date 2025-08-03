import sys
import os
import webbrowser
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def histogram(df: pd.DataFrame, course: str, ax: plt.Axes) -> None:
    colors = ['#222F5B', '#ECB939', '#2A623D', '#AE0001']
    labels = ['Gryffindor', 'Slytherin', 'Hufflepuff', 'Ravenclaw']
    sns.histplot(
        data=df,
        hue='Hogwarts House',
        hue_order=labels,
        x=course,
        ax=ax,
        palette=colors,
        element='step',
        multiple='dodge'
    )

    ax.set_title(f'Distribution of {course} Grades by House')
    ax.set_xlabel('Grades')
    ax.set_ylabel('Number of Students')
    ax.legend(title='Houses', labels=labels)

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

        ncourses = len(courses_to_plot)
        ncols = 2
        nrows = 7
        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(15, nrows * 5))
        axes = axes.flatten()

        for i, course in enumerate(courses_to_plot):
            histogram(df, course, ax=axes[i])

        for i in range(ncourses, len(axes)):
            axes[i].axis('off')

        plt.tight_layout()
        output_file = 'histograms.pdf'
        plt.savefig(output_file)
        print(f"✅ Histograms saved to '{output_file}'")

        try:
            file_url = 'file://' + os.path.realpath(output_file)
            webbrowser.open_new_tab(file_url)
        except Exception as e:
            print(f"Could not automatically open the file: {e}")

    except Exception as e:
        print(e)