import sys
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import webbrowser
import os

from seaborn.distributions import Hist

def hide_current_axis(*args, **kwds):
    plt.gca().set_visible(False)

def pair_plot(df: pd.DataFrame) -> None:
    courses = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    courses_to_plot = [course for course in courses if course != 'Index']
    colors = ['#222F5B', '#ECB939', '#2A623D', '#AE0001']
    labels = ['Gryffindor', 'Slytherin', 'Hufflepuff', 'Ravenclaw']
    pair_plot = sns.pairplot(
        df,
        vars=courses_to_plot,
        hue='Hogwarts House',
        hue_order=labels,
        palette=colors,
        plot_kws={'alpha': 0.6, 's': 15, 'edgecolor': 'none'},
        diag_kind='hist',
    )

    pair_plot.map_upper(hide_current_axis)

    pair_plot.figure.suptitle("Hogwarts Course Grades by House", fontsize=40, fontweight='bold')
    
    #Legend
    sns.move_legend(
        pair_plot,
        "center right",
        title_fontsize=35,
        fontsize=28
    )
    pair_plot.legend.get_title().set_fontweight('bold')
    for handle in pair_plot.legend.legend_handles:
        handle.set_markersize(12)

    #Output
    output_file = 'pair_plot.pdf'
    pair_plot.savefig(output_file)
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

        pair_plot(df)

    except Exception as e:
        print(e)