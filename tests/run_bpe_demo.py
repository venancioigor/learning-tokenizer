from gpt_tokenizer import train_bpe, encode, decode


def main():
    texto = """o gato subiu no telhado. o gato desceu do telhado.
o cachorro latiu para o gato. o gato correu do cachorro.
o telhado estava quente. o gato voltou para o telhado."""

    # Treina com número maior de merges e testa roundtrip em outro texto
    vocab, rules = train_bpe(texto, merge_number=100)
    outro_texto = "o cachorro subiu na árvore."
    assert decode(encode(outro_texto, rules), vocab) == outro_texto

    # Exemplo fornecido: treina com 10 merges e verifica compressão
    vocab2, merge_rules = train_bpe(texto, merge_number=10)

    codificado = encode(texto, merge_rules)
    decodificado = decode(codificado, vocab2)

    print("Bate?", texto == decodificado)
    print("Bytes originais:", len(texto.encode("utf-8")))
    print("Tokens codificados:", len(codificado))
    print("Compressão:", len(texto.encode("utf-8")) / len(codificado))
    print()
    print("Primeiros 20 tokens:", codificado[:20])


if __name__ == "__main__":
    main()
