import os
from os.path import dirname

GLASBERG_DATA_FILENAME = "data_glasberg2002.npy"
GLASBERG_DATA_PATH = os.path.join(dirname(dirname(__file__)), "npy", GLASBERG_DATA_FILENAME)