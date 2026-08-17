import os
import sys

try:
    from pypdf import PdfReader
except Exception:
    PdfReader = None

from gpt_tokenizer import train_bpe, encode, decode


def extract_text_from_pdf(path: str) -> str:
    if PdfReader is None:
        raise RuntimeError("pypdf is not installed. See requirements.txt and install with pip.")
    reader = PdfReader(path)
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def main():
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "navegar-eh-preciso.pdf"
    if not os.path.exists(pdf_path):
        print(f"PDF not found: {pdf_path}")
        sys.exit(1)

    print(f"Reading PDF: {pdf_path}")
    text = extract_text_from_pdf(pdf_path)
    txt_path = os.path.splitext(pdf_path)[0] + ".txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Extracted text saved to: {txt_path} ({len(text)} chars)")

    # Train a BPE model on the full extracted text
    merge_number = 100
    print(f"Training BPE (merge_number={merge_number})...")
    vocab, merge_rules = train_bpe(text, merge_number=merge_number)
    print(f"Vocab size: {len(vocab)}  merge rules: {len(merge_rules)}")

    # Quick roundtrip check on a small sample
    sample = "o cachorro subiu na árvore."
    encoded = encode(sample, merge_rules)
    decoded = decode(encoded, vocab)
    print("Roundtrip sample OK:", decoded == sample)

    # Print some stats on the full text
    encoded_full = encode(text, merge_rules)
    orig_bytes = len(text.encode("utf-8"))
    print("Bytes originais:", orig_bytes)
    print("Tokens codificados:", len(encoded_full))
    if len(encoded_full) > 0:
        print("Compressão:", orig_bytes / len(encoded_full))
    print("Primeiros 50 tokens:", encoded_full[:50])


if __name__ == "__main__":
    main()
