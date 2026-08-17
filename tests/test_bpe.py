import sys
import pytest

# allow importing the module from workspace root
sys.path.insert(0, ".")

from gpt_tokenizer import train_bpe, encode, decode


texto = """o gato subiu no telhado. o gato desceu do telhado.
o cachorro latiu para o gato. o gato correu do cachorro.
o telhado estava quente. o gato voltou para o telhado."""


def test_roundtrip_other_text():
    vocab, rules = train_bpe(texto, merge_number=100)
    outro_texto = "o cachorro subiu na árvore."
    assert decode(encode(outro_texto, rules), vocab) == outro_texto


def test_demo_roundtrip_and_stats():
    vocab2, merge_rules = train_bpe(texto, merge_number=10)

    codificado = encode(texto, merge_rules)
    decodificado = decode(codificado, vocab2)

    # roundtrip
    assert decodificado == texto

    # basic size expectations
    orig_bytes = len(texto.encode("utf-8"))
    assert orig_bytes > 0
    assert len(codificado) > 0
