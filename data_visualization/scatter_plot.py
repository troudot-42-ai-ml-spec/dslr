import sys
import matplotlib.pyplot as plt
import pandas as pd
import webbrowser
import os


def scatter_plot(df: pd.DataFrame, course1: str, course2: str) -> None:
    data_0 = df[df['Hogwarts House'] == 'Gryffindor']
    data_1 = df[df['Hogwarts House'] == 'Hufflepuff']
    data_2 = df[df['Hogwarts House'] == 'Ravenclaw']
    data_3 = df[df['Hogwarts House'] == 'Slytherin']

    fig, ax = plt.subplots(figsize=(12, 7))

    colors = ['#222F5B', '#ECB939', '#2A623D', '#AE0001']
    labels = ['Gryffindor', 'Slytherin', 'Hufflepuff', 'Ravenclaw']

    ax.scatter(data_0[course1], data_0[course2], color=colors[0], label=labels[0])
    ax.scatter(data_1[course1], data_1[course2], color=colors[1], label=labels[1])
    ax.scatter(data_2[course1], data_2[course2], color=colors[2], label=labels[2])
    ax.scatter(data_3[course1], data_3[course2], color=colors[3], label=labels[3])


    ax.set_title(f"Correlation between {course1} and {course2}")
    ax.set_xlabel(f"{course1}")
    ax.set_ylabel(f"{course2}")
    ax.legend(title='Houses')

    plt.tight_layout()
    output_file = 'scatter_plot.pdf'
    plt.savefig(output_file)
    print(f"✅ Pair plot saved to '{output_file}'")
    try:
        file_url = 'file://' + os.path.realpath(output_file)
        webbrowser.open_new_tab(file_url)
    except Exception as e:
        print(f"Could not automatically open the file: {e}")

if __name__ == '__main__':
    try:
        args: list[str] = sys.argv[1:]
        if len(args) != 1:
            raise Exception(f"Wrong number of args \nExample: {__file__} my_dataset_path.csv")

        with open(args[0], 'r') as dataset:
            df: pd.DataFrame = pd.read_csv(dataset)

        if 'Hogwarts House' not in df.columns:
            raise Exception(f"Hogwarts House column not found in dataset\n")

        course1 = 'Astronomy'
        course2 = 'Defense Against the Dark Arts'

        scatter_plot(df, course1, course2)

    except Exception as e:
        print(e)