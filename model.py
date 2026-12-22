"""
RAG Pipeline

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - load_text_file
def load_text_file(path):
    #read a UTF-8 text file at `path` and return its contents as one string.
    with open(path,'r', encoding = 'utf8') as f:
        content = f.read()
        return content
    # utf-8 is needed to preseve things like emojis and modern symbols like $ etc
    # the llm tokenizer is moslty aligned with utf-8

# Step 2 - load_text_directory
import os
def load_text_directory(directory):
    # TODO: read every .txt file in `directory` and return their contents as a list of strings
    # we need to scan the directory in an ordered manner, using os.listdir would make it platform dependent
    # the most straight-forward way is to sort it lexico-graphically :)
    files = sorted([file for file in os.listdir(directory) if file.endswith(".txt")])
    return [load_text_file(os.path.join(directory,file)) for file in files]

