import openai
import re
from preprocessing import Sentence

def merge_sentences(sentences):
    """
    Uses an LLM (GPT-4 via OpenAI API) to merge semantically related sentence blocks and filter out noise.
    Returns a list of (start_id, end_id) tuples for each merged chunk.
    """
    # Format the input paragraphs for the prompt
    paragraphs = "\n".join(f"<p{sent.id}>{sent.text}</p{sent.id}>" for sent in sentences)
    prompt = f"""Your task is to merge paragraphs from a Markdown web page into coherent, self-contained chunks.
Each chunk should be logically complete and noise-free. Exclude any content that is navigational, boilerplate, or irrelevant (e.g., menus, empty paragraphs, redundant headers).
The input paragraphs are provided below with unique IDs in <p...> tags.

Output format:
<merged>ID1-IDN,ID2-IDM,...</merged>

Guidelines:
- Merge paragraphs that together form one complete thought or topic.
- Keep related content (like a question with its answer) in one chunk.
- Maintain the document's hierarchical structure (keep headings with their content).
- Start a new chunk when a new topic is introduced or the context shifts significantly.

Here are the input paragraphs:
{paragraphs}
"""
    # Call the OpenAI ChatCompletion API (GPT-4) with the prompt.
    # (Ensure openai.api_key is set before calling this function.)
    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    result = response["choices"][0]["message"]["content"]
    # Extract the merged ranges from the model's output
    merged_ranges = []
    match = re.search(r'<merged>(.*?)</merged>', result, flags=re.DOTALL)
    if match:
        merged_content = match.group(1).strip()
        if merged_content:
            parts = [p.strip() for p in merged_content.split(',')]
            for part in parts:
                if not part:
                    continue
                if '-' in part:
                    a, b = part.split('-', 1)
                    try:
                        start_id = int(a.strip()); end_id = int(b.strip())
                    except:
                        continue
                else:
                    # Single ID (no hyphen)
                    try:
                        start_id = end_id = int(part.strip())
                    except:
                        continue
                if start_id and end_id:
                    merged_ranges.append((start_id, end_id))
    merged_ranges.sort(key=lambda x: x[0])
    return merged_ranges

def apply_merges(sentences, merged_ranges):
    """
    Reconstructs chunk texts from the original sentences based on the merged ID ranges.
    """
    id_to_sentence = {sent.id: sent for sent in sentences}
    chunks = []
    for (start_id, end_id) in merged_ranges:
        if start_id not in id_to_sentence:
            continue  # skip if start_id is not valid
        if end_id not in id_to_sentence:
            end_id = max(id_to_sentence.keys())  # clamp end_id to the last sentence ID if needed
        # Build the chunk text
        if id_to_sentence[start_id].is_heading:
            # If the chunk starts with a heading, include the heading and content on separate lines
            heading_line = id_to_sentence[start_id].text
            content_lines = []
            for sid in range(start_id + 1, end_id + 1):
                if sid in id_to_sentence and sid <= end_id:
                    content_lines.append(id_to_sentence[sid].text)
            chunk_text = heading_line + ("\n" + " ".join(content_lines) if content_lines else "")
        else:
            # If no heading at start, just concatenate all sentences in the range
            texts = [id_to_sentence[sid].text for sid in range(start_id, end_id + 1) if sid in id_to_sentence]
            chunk_text = " ".join(texts)
        chunks.append(chunk_text.strip())
    return chunks