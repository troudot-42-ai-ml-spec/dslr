import matplotlib.pyplot as plt
import numpy as np
import random

def histogram():
    values = np.random.randn(1000) * 15 + 100
    houses = [random.choice(['Gryffindor', 'Hufflepuff', 'Ravenclaw', 'Slytherin']) for _ in range(1000)]

    data_0 = [values[i] for i, cat in enumerate(houses) if cat == 'Gryffindor']
    data_1 = [values[i] for i, cat in enumerate(houses) if cat == 'Hufflepuff']
    data_2 = [values[i] for i, cat in enumerate(houses) if cat == 'Ravenclaw']
    data_3 = [values[i] for i, cat in enumerate(houses) if cat == 'Slytherin']

    fig, ax = plt.subplots(figsize=(12, 7))

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    labels = ['Gryffindor', 'Hufflepuff', 'Ravenclaw', 'Slytherin']

    data_to_plot = [data_0, data_1, data_2, data_3]

    ax.hist(data_to_plot, bins=30, stacked=True, color=colors, label=labels)

    ax.set_title('Test')
    ax.set_xlabel('Value')
    ax.set_ylabel('Frequency')
    ax.legend(title='Houses')

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    histogram()