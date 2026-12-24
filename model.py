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
    # read every .txt file in `directory` and return their contents as a list of strings
    # we need to scan the directory in an ordered manner, using os.listdir would make it platform dependent
    # the most straight-forward way is to sort it lexico-graphically :)
    files = sorted([file for file in os.listdir(directory) if file.endswith(".txt")])
    return [load_text_file(os.path.join(directory,file)) for file in files]

# Step 3 - extract_text_from_html
from html.parser import HTMLParser


class Parser(HTMLParser):

  def __init__(self):
    super().__init__()
    self.text_parts = []
    self._skip = False

  def handle_starttag(self, tag, attrs):
    if tag in ("style", "script"):
      self._skip = True

  def handle_endtag(self, tag):
    if tag in ("style", "script"):
      self._skip = False

  def handle_data(self, data):
    if not self._skip:
      self.text_parts.append(data)

  def get_text(self):
    return "".join(self.text_parts)


def extract_text_from_html(html):
  # strip HTML tags and return only the visible text content
  parser = Parser()
  parser.feed(html)
  return parser.get_text()

# Step 4 - normalize_text
import unicodedata
def normalize_text(text):
    # NFKC-normalize the text and collapse runs of whitespace into single spaces.
    normalized = unicodedata.normalize("NFKC",text)
    # normalisation is needed to make sure, similar chars but styled like bold, italics etc are mapped to same characters
    return ' '.join(normalized.split())
    # .split() treats \n \t\t etc as whitespace chars and split them based on that.

# Step 5 - make_document
def make_document(text, source, title):
    # wrap text with source and title metadata into a document dict.
    
    # source and title are useful for citations and filtering by source or title upfront at retrieval stage
    # document is an object with text data plus source plus title 
    document = {
        'text':text,
        'source':source,
        'title':title
    }
    return document

# Step 6 - chunk_fixed_size
def chunk_fixed_size(text, chunk_size):
    #split text into consecutive non-overlapping chunks of length chunk_size
    # this is required so that we can represent smaller chunks in a dense manner which would then be matched against the user query
    chunks = []
    for i in range(0,len(text),chunk_size):
        chunks.append(text[i:i+chunk_size]) # thanks to python for this slicing convinience, no need to worry for index bound for the last chunk
    return chunks

# Step 7 - chunk_by_tokens
def chunk_by_tokens(text, tokenizer, max_tokens):
    # split text into chunks of at most max_tokens token ids using the tokenizer
    # chunking based on string size is a little naive, though with modern llms having enough context length, we can chunk based on string length, as long as 
    # we are sure that we won't exceed the max_seq_length or else everything past that would be truncated by the embedddign model or the api
    # nevertheless, chunking based on tokens is more intutive and clean and robust
    tokens = tokenizer.encode(text)
    enocded_chunks = []
    for i in range(0,len(tokens),max_tokens):
        enocded_chunks.append(tokens[i:i+max_tokens])
    return [tokenizer.decode(chunk) for chunk in enocded_chunks] # we could use batch_decode api as well for efficiency!!

# Step 8 - chunk_by_sentences
import re
def chunk_by_sentences(text, max_chars):
    # split text on .!? boundaries and greedily pack whole sentences under max_chars.
    # we can treat sentence as one single piece of thought
    # so, avoid breaking sentence 
    text = text.strip()
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text) # keep the punctuations
    chunks = [sentences[0]] # each chunk is one or more sentences.
                # each chunk can be max_chars length
                # if a single sentence is greater than max_chars, we can keep that as one chunk
    for sentence in sentences[1:]:
        if len(chunks[-1]) + len(sentence) < max_chars:
            chunks[-1] += ' '
            chunks[-1] += sentence
        else:
            chunks.append(sentence)
    return chunks

# Step 9 - chunk_with_overlap
def chunk_with_overlap(text, chunk_size, overlap):
    # return sliding-window chunks of length chunk_size sharing `overlap` chars
    # chunk with overlap is done to preserve continuity of concepts across chunks. things like pronouns etc may become blackbox otherwise
    p1 = 0
    p2 = chunk_size
    chunks = []
    while p1<p2 and p1 < len(text):
        chunks.append(text[p1:p2])
        p1 = p2 - overlap
        p2 = p1 + chunk_size
    return chunks

# Step 10 - attach_chunk_metadata
def attach_chunk_metadata(chunks, source):
    # wrap each chunk string with source, position, and chunk_id metadata.
    # for citation and filtering based on source and other applications
    chunks_with_metadata = []
    for idx,chunk in enumerate(chunks):
        chunk_with_metadata = {
            'text':chunk,
            'source':source,
            'position':idx,
            'chunk_id':f"{source}::{idx}"
        }
        chunks_with_metadata.append(chunk_with_metadata)
    return chunks_with_metadata

# Step 11 - load_embedding_model
from sentence_transformers import SentenceTransformer
def load_embedding_model(model_name):
    # return a sentence-transformers model instance for the given model_name.
    model = SentenceTransformer(model_name)
    return model

    # LLM vs Sentence Transformers like BERT 

    # though both use attention mechanism, they are different in the following manner
    # LLM projects the embedidng dim to the vocab dim , no need to do so in sentence transformers
    # LLM; the objective function is the cross entropy loss for the next token prediction; for sentenence transformers it is simply the similarity loss
    # LLM; attention mask is needed to prevent earlier tokens from attending to the future tokens. for BERT, all tokens can attend to all tokens

# Step 12 - embed_text
def embed_text(model, text):
    # Return a 1D float32 numpy embedding vector for the given text string.
    vector = model.encode(text)
    return vector

# Step 13 - embed_chunks
def embed_chunks(model, chunks, batch_size=32):
    """Batch-embed a list of chunk strings or chunk dicts into a 2D float32 matrix."""
    # normalize chunk inputs to strings, encode in batches, return (n, d) float32 array
    if not chunks:
        d = model.get_sentence_embedding_dimension()
        return np.empty((0,d), dtype = np.float32)
    if isinstance(chunks[-1],dict):
        chunks = [chunk['text'] for chunk in chunks]
    return model.encode(chunks, batch_size = batch_size,precision = 'float32') # sentence transformers api already provided batch mode

# Step 14 - l2_normalize
import numpy as np

def l2_normalize(matrix):
    # TODO: rescale each row of `matrix` to unit L2 norm, leaving all-zero rows unchanged.
    norm = np.linalg.norm(matrix,axis = 1,keepdims=True)
    safe_norm = np.where(np.isclose(norm,0),1,norm) # anyway, dividing by 1, will preserve the near zero rows
    return matrix / safe_norm

# Step 15 - save_corpus
import json
def save_corpus(embeddings, chunks, directory):
    # persist embeddings (.npy) and chunks (.json) into directory, then reload and return both.
    os.makedirs(directory, exist_ok=True)
    embeddings_path = os.path.join(directory, "embeddings.npy")
    np.save(embeddings_path,embeddings)

    json_path = os.path.join(directory, "chunks.json")
    with open(json_path,'w',encoding = 'utf-8') as file:
        json.dump(chunks, file, indent = 4 )
    
    # write completed, reload now
    reloaded_embeddings = np.load(embeddings_path)
    with open(json_path,'r',encoding='utf-8') as file:
        reloaded_chunks = json.load(file)
    
    return {
        "embeddings": reloaded_embeddings, 
        "chunks": reloaded_chunks
        }

# Step 16 - cosine_similarity_search
import numpy as np

def cosine_similarity_search(query_vector, chunk_matrix):
    """Cosine similarity between query_vector (d,) and each row of chunk_matrix (n,d)."""
    #compute cosine similarity between the query vector and every chunk row
    query_vector = l2_normalize(query_vector.reshape(1,-1))
    chunk_matrix = l2_normalize(chunk_matrix)
    return (chunk_matrix @ query_vector.T).ravel()

# Step 17 - top_k_indices
import numpy as np

def top_k_indices(scores, k):
    """Return indices of the k highest scores in descending order."""
    # rank the score array and return the top-k positions as a numpy array
    if k <=0:
        return np.empty(0, dtype=int)
    return np.argsort(-scores,kind="stable")[:k]

# Step 18 - top_k_chunks
import numpy as np

def top_k_chunks(scores, chunks, k):
    # return list of (chunk, score) tuples for the top-k scores, sorted descending
    top_k_idx = top_k_indices(scores,k)
    return [(chunks[i],scores[i].item()) for i in top_k_idx]

# Step 19 - retrieve
def retrieve(query, model, chunk_matrix, chunks, k):
    # embed the query, score it against chunk_matrix, return top-k (chunk, score) pairs.
    query_vector = embed_text(model,query)
    scores = cosine_similarity_search(query_vector,chunk_matrix)
    return top_k_chunks(scores,chunks,k)

# Step 20 - build_faiss_index
import faiss
def build_faiss_index(chunk_matrix):
    # build a FAISS inner-product index and add all rows of chunk_matrix to it
    chunk_matrix = np.asarray(chunk_matrix, dtype = np.float32) # becuase faiss accepts float32
    d = chunk_matrix.shape[-1]
    index = faiss.IndexFlatIP(d) # no compression happens in IndexFlatIP in faiss, so exact match at the cost of compute O(rows*d) ; each row needs to scanned
    # and each row needs to be dot product-ed with query vector at inference
    index.add(chunk_matrix) # chunk_matrix is already expected to be normalised
    return index

# Step 21 - faiss_search
import numpy as np

def faiss_search(index, query_vector, k):
    """Return top-k (scores, indices) as 1D arrays for a single query vector."""
    # query the FAISS index with the single query vector and return flat top-k arrays
    # faiss index accept query in batches so reshape query_vector
    query_vector = np.asarray(query_vector, dtype = np.float32)
    query_vector = query_vector.reshape(1,-1)
    faiss.normalize_L2(query_vector) # faiss in-place normaliser api, we could have used our own 
    scores, top_k_idx = index.search(query_vector,k)
    return scores.ravel(), top_k_idx.ravel()

# Step 22 - compare_faiss_to_numpy
def compare_faiss_to_numpy(query_vector, chunk_matrix, index, k):
    # return True iff FAISS and numpy cosine search agree on the top-k indices
    scores = cosine_similarity_search(query_vector, chunk_matrix)
    top_k_idx = top_k_indices(scores,k)

    _,top_k_idx_by_faiss = faiss_search(index, query_vector, k)
    return np.allclose(top_k_idx,top_k_idx_by_faiss)

# Step 23 - save_faiss_index
def save_faiss_index(index, path):
    """Write `index` to `path` and return the index loaded back from disk."""
    # persist the index to `path` and reload it; return the reloaded index
    faiss.write_index(index,path)

    loaded_index = faiss.read_index(path)
    return loaded_index

# Step 24 - build_prompt_template
def build_prompt_template():
    # RAG prompt template string with {context} and {question} placeholders.
    prompt = "Read the context below. {context} \n Please answer the below user query. \n {question}"
    return prompt

# Step 25 - format_context
def format_context(retrieved):
    # render each (chunk, score) as '[i] {text} (source={source})' and join with newlines
    lines = []
    for i in range(len(retrieved)):
        chunk_dict, score = retrieved[i][0],retrieved[i][1]
        lines.append(f"[{i+1}] {chunk_dict['text']} (source={chunk_dict['source']})")
    return "\n".join(lines)

# Step 26 - truncate_context
def truncate_context(context, max_chars):
    # trim context so len(result) <= max_chars, preferring a whitespace boundary
    if len(context) <=max_chars:
        return context
    idx = context.rfind(" ", 0, max_chars+1)
    if idx == -1:
        return context[:max_chars] # hard cutoff if no whitespace is found
    return context[:idx]

# Step 27 - add_system_instruction
def add_system_instruction(prompt):
    """Prepend a fixed system instruction to the prompt."""
    # return a string that starts with a system instruction telling the model to use only the context
    system_prompt = "You are a helpful assistant. Answer the question using ONLY the provided context. If the answer is not in the context, say 'I do not know'."
    if not prompt:
        return system_prompt
    return system_prompt + "\n\n" + prompt

# Step 28 - load_generator
from transformers import AutoModelForCausalLM, AutoTokenizer
def load_generator(model_name='sshleifer/tiny-gpt2'):
    # load a small local causal LM and its tokenizer, ensuring tokenizer.pad_token is set.
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.config.pad_token = tokenizer.pad_token
    return model, tokenizer

