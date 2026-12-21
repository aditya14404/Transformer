import torch
import torch.nn as nn
from torch.utils.data import DataLoader,Dataset,random_split

from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace

from pathlib import Path

def get_all_sentences(ds,lang):
    for item in ds:
        yield item['translation'][lang]

def get_or_build_tokenizer(config,ds,lang):
    # config['tokenizer_file'] = "../tokenizer/transformer.json"
    tokenizer_path = Path(config['tokenizer_file'].format(lang)) # Converts relative path to absolute path
    if not Path.exists(tokenizer_path):
        tokenizer = Tokenizer(WordLevel(unk_token = '[UNK]'))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = WordLevelTrainer(special_tokens = ["[UNK]","[PAD]","[SOS]","[EOS]"],min_frequency = 2)
        tokenizer.train_from_iterator(get_all_sentences(ds,lang),trainer = trainer)
        tokenizer.save(str(tokenizer_path))
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    
    return tokenizer

def get_ds(config):
    raw_ds = load_dataset('opus_books',f'{config["lang_src"]}-{config["lang_trg"]}',split = 'train')

    tokenizer_src = get_or_build_tokenizer(config,raw_ds,config["lang_src"])
    tokenizer_trg = get_or_build_tokenizer(config,raw_ds,config["lang_trg"])

    train_size = int(0.9*len(raw_ds))
    test_size = len(raw_ds) - train_size

    train_ds_raw,test_ds_raw = random_split(raw_ds,[train_size,test_size])
