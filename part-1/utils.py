import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet
from nltk import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer

random.seed(0)


def example_transform(example):
    example["text"] = example["text"].lower()
    return example


### Rough guidelines --- typos
# For typos, you can try to simulate nearest keys on the QWERTY keyboard for some of the letter (e.g. vowels)
# You can randomly select each word with some fixed probability, and replace random letters in that word with one of the
# nearest keys on the keyboard. You can vary the random probablity or which letters to use to achieve the desired accuracy.


### Rough guidelines --- synonym replacement
# For synonyms, use can rely on wordnet (already imported here). Wordnet (https://www.nltk.org/howto/wordnet.html) includes
# something called synsets (which stands for synonymous words) and for each of them, lemmas() should give you a possible synonym word.
# You can randomly select each word with some fixed probability to replace by a synonym.


def custom_transform(example):
    text = example["text"].lower()
    tokens = word_tokenize(text)

    protected = {"not", "no", "never", "nor", "none", "n't"}

    replacement_map = {
        "movie": "film",
        "movies": "films",
        "character": "role",
        "characters": "cast",
        "story": "plot",
        "good": "decent",
        "great": "excellent",
        "bad": "poor",
        "boring": "dull",
        "funny": "amusing",
        "scary": "creepy",
        "actor": "performer",
        "actors": "performers",
    }

    contraction_map = {
        "don't": "dont",
        "didn't": "didnt",
        "can't": "cant",
        "won't": "wont",
        "isn't": "isnt",
        "wasn't": "wasnt",
        "it's": "its",
        "i'm": "im",
        "i've": "ive",
        "they're": "theyre",
        "that's": "thats",
    }

    stopword_like = {
        "really", "very", "just", "quite", "maybe", "perhaps",
        "actually", "basically", "literally", "simply"
    }

    fillers = ["like", "honestly", "basically"]

    neighbor_map = {
        "a": "qwsz", "b": "vghn", "c": "xdfv", "d": "serfcx", "e": "wsdr",
        "f": "drtgvc", "g": "ftyhbv", "h": "gyujnb", "i": "ujko", "j": "huikmn",
        "k": "jiolm", "l": "kop", "m": "njk", "n": "bhjm", "o": "iklp",
        "p": "ol", "q": "wa", "r": "edft", "s": "awedxz", "t": "rfgy",
        "u": "yhji", "v": "cfgb", "w": "qase", "x": "zsdc", "y": "tghu", "z": "asx"
    }

    def keyboard_typo(word):
        if len(word) <= 3 or not word.isalpha():
            return word
        pos = random.randint(1, len(word) - 2) if len(word) > 4 else random.randint(0, len(word) - 1)
        chars = list(word)
        ch = chars[pos]
        if ch in neighbor_map:
            chars[pos] = random.choice(neighbor_map[ch])
        return "".join(chars)

    def swap_typo(word):
        if len(word) <= 4 or not word.isalpha():
            return word
        pos = random.randint(1, len(word) - 2)
        chars = list(word)
        chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
        return "".join(chars)

    def delete_typo(word):
        if len(word) <= 4 or not word.isalpha():
            return word
        pos = random.randint(1, len(word) - 2)
        return word[:pos] + word[pos + 1:]

    # normalize contractions
    tokens = [contraction_map.get(tok, tok) for tok in tokens]

    # delete some discourse/hedge words
    tokens = [
        tok for tok in tokens
        if not (tok in stopword_like and random.random() < 0.5)
    ]

    # lexical replacements
    for i, tok in enumerate(tokens):
        if tok in replacement_map and random.random() < 0.35:
            tokens[i] = replacement_map[tok]

    # typo edits on several eligible words
    eligible_idxs = [
        i for i, tok in enumerate(tokens)
        if tok.isalpha() and tok not in protected and len(tok) > 3
    ]

    num_edits = min(len(eligible_idxs), max(5, int(0.25 * len(eligible_idxs))))
    chosen = random.sample(eligible_idxs, num_edits) if eligible_idxs else []

    for i in chosen:
        tok = tokens[i]
        r = random.random()
        if r < 0.45:
            tokens[i] = keyboard_typo(tok)
        elif r < 0.75:
            tokens[i] = swap_typo(tok)
        else:
            tokens[i] = delete_typo(tok)

    # insert a few fillers after punctuation or near clause boundaries
    new_tokens = []
    for tok in tokens:
        new_tokens.append(tok)
        if tok in {",", "."} and random.random() < 0.18:
            new_tokens.append(random.choice(fillers))
    tokens = new_tokens

    # drop punctuation more aggressively
    tokens = [tok for tok in tokens if not (tok in {",", ".", "!", "?"} and random.random() < 0.55)]

    example["text"] = TreebankWordDetokenizer().detokenize(tokens)
    return example