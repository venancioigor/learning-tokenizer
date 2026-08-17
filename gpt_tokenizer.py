def get_stats(ids):
    pairs = {}
    for i in range(len(ids) - 1):
        pair = (ids[i], ids[i+1])
        pairs[pair] = pairs.get(pair, 0) + 1
    return pairs

def merge(ids, pair, token):
    new_ids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
            new_ids.append(token)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids

def train_bpe(texto, merge_number):
    ids = list(texto.encode("utf-8"))
    vocab = {}
    last_utf_number = 255
    for i in range(last_utf_number + 1):
        vocab[i] = bytes([i])
    counter = 0
    merge_rules = {}
    while counter < merge_number:
        pairs = get_stats(ids)
        if not pairs:
            break
        max_pair = max(pairs, key=pairs.get)
        token = last_utf_number + counter + 1
        ids = merge(ids, max_pair, token)
        vocab[token] = vocab[max_pair[0]] + vocab[max_pair[1]]
        merge_rules[max_pair] = token
        counter += 1
    return vocab, merge_rules

def encode(texto, merge_rules):
    ids = list(texto.encode("utf-8"))
    for pair, token in merge_rules.items():
        ids = merge(ids, pair, token)
    return ids

def decode(ids, vocab):
    new_ids = []
    for idx in ids:
        if idx in vocab:
            new_ids.append(vocab[idx])
    return b"".join(new_ids).decode("utf-8",errors="replace")