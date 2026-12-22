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

