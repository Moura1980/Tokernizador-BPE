from collections import defaultdict
import re


vocab = {
    'l o w </w>': 5,
    'l o w e r </w>': 2,
    'n e w e s t </w>': 6,
    'w i d e s t </w>': 3
}

def get_stats(vocab):
    pairs = defaultdict(int)
    for word, freq in vocab.items():
        symbols = word.split()
        for i in range(len(symbols) - 1):
            pairs[(symbols[i], symbols[i + 1])] += freq
    return pairs

stats = get_stats(vocab)
print(f"Par ('e', 's'): {stats[('e', 's')]}")
print(f"Par frequente: {max(stats, key=stats.get)} {max(stats.values())}\n")


def merge_vocab(pair, v_in):
    v_out = {}
    bigram = re.escape(' '.join(pair))
    pattern = re.compile(r'(?<!\S)' + bigram + r'(?!\S)')
    for word in v_in:
        new_word = pattern.sub(''.join(pair), word)
        v_out[new_word] = v_in[word]
    return v_out

for i in range(5):
    stats = get_stats(vocab)
    best = max(stats, key=stats.get)
    vocab = merge_vocab(best, vocab)
    print(f"Iteração {i+1} | Par fundido: {best}")
    print(f"  vocab = {vocab}\n")


from transformers import AutoTokenizer

frase = "Os hiper-parâmetros do transformer são inconstitucionalmente difíceis de ajustar."

tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")
tokens = tokenizer.tokenize(frase)

print(f"Frase : {frase}")
print(f"Tokens: {tokens}")