from typing import Dict, Set, List

EPOCHS: int = 10000
LEARNING_RATE: float = 0.01

ATTRS: Set[str] = {'coef_', 'intercept_', 'n_features_in_', 'trained'}

HOUSES_FEATURES: Dict[str, List[str]]= {
    'Ravenclaw': ['Charms', 'Muggle Studies'],
    'Slytherin': ['Divination'],
    'Gryffindor': ['History of Magic','Transfiguration', 'Flying'],
    'Hufflepuff': ['Herbology', 'Defense Against the Dark Arts', 'Muggle Studies']
}
