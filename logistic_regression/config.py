from typing import Dict, Set, List

EPOCHS: int = 3
LEARNING_RATE: float = 1
BATCH_SIZE: int = 64
GRADIENT_TYPE: int = 3 #1 for Batch, 2 for Mini-Batch, 3 for Stochastic

ATTRS: Set[str] = {'coef_', 'intercept_', 'n_features_in_', 'trained'}

HOUSES_FEATURES: Dict[str, List[str]]= {
    'Ravenclaw': ['Charms', 'Muggle Studies'],
    'Slytherin': ['Divination'],
    'Gryffindor': ['History of Magic','Transfiguration', 'Flying'],
    'Hufflepuff': ['Herbology', 'Defense Against the Dark Arts', 'Muggle Studies']
}
