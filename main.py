import sys
import openai
import preprocessing
import chunker
import tree
import retriever

def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <text_file> [<query>]")
        sys.exit(1)
    input_file = sys.argv[1]
    query = sys.argv[2] if len(sys.argv) > 2 else None

    # Read the input text file
    with open(input_file, 'r', encoding='utf-8') as f:
        text = f.read()

    # Set your OpenAI API key if not set in environment
    # openai.api_key = "YOUR_API_KEY_HERE"

    # Preprocess: convert text to markdown and split into Sentence objects
    markdown_text = preprocessing.to_markdown(text)
    sentences = preprocessing.split_into_sentences(markdown_text)

    # Chunking: use AutoChunker method via LLM to merge sentences
    merged_ranges = chunker.merge_sentences(sentences)
    chunk_texts = chunker.apply_merges(sentences, merged_ranges)

    # Build the hierarchical chunk tree (not extensively used in this simple demo)
    root = tree.build_tree(sentences, merged_ranges, chunk_texts)

    # Output the chunked text
    print("Chunked Text:")
    for idx, chunk in enumerate(chunk_texts, start=1):
        print(f"Chunk {idx}: {chunk}")
        print()  # blank line between chunks for readability

    # If a query is provided, perform retrieval and print results
    if query:
        retriever_obj = retriever.Retriever(chunk_texts)
        results = retriever_obj.retrieve(query, top_k=3)
        print("Retrieval Results:")
        for rank, (chunk, score) in enumerate(results, start=1):
            # Show a snippet of the chunk (first ~80 characters) for brevity
            snippet = chunk if len(chunk) < 80 else (chunk[:77] + "...")
            print(f"{rank}. [Score: {score:.4f}] {snippet}")

if __name__ == "__main__":
    main()