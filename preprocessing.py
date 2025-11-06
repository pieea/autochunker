import re
from dataclasses import dataclass

@dataclass
class Sentence:
    id: int
    text: str
    is_heading: bool = False
    level: int = None

def to_markdown(text: str) -> str:
    """
    Converts plain text to a pseudo-Markdown format, inferring structure (headings, etc.) where possible.
    Uses simple heuristics to detect headings (e.g., lines in title case or ending with ':' are treated as headings).
    """
    lines = text.splitlines()
    markdown_lines = []
    for line in lines:
        if not line.strip():
            continue  # skip blank lines
        stripped = line.strip()
        # Heuristic: consider a short line with no ending punctuation or a line ending in ':' as a heading
        if len(stripped) < 40 and (stripped.endswith(':') or stripped.isupper() or stripped.istitle()):
            markdown_lines.append('# ' + stripped)    # mark as heading
        else:
            markdown_lines.append(stripped)
    return '\n'.join(markdown_lines)

def split_into_sentences(markdown_text: str):
    """
    Splits the markdown text into sentence-level units, assigning each a unique ID.
    Headings (lines starting with '#') are kept as individual units.
    Other lines are split by sentence boundaries.
    """
    sentences = []
    # Regex pattern to split on sentence-ending punctuation followed by a space and a capital letter.
    pattern = re.compile(r'(?<=[\.!?])\s+(?=[A-Z])')
    next_id = 1
    for line in markdown_text.splitlines():
        if not line.strip():
            continue
        if line.lstrip().startswith('#'):
            # It's a heading line. Determine heading level by number of leading '#' characters.
            stripped = line.strip()
            level = 0
            for ch in stripped:
                if ch == '#':
                    level += 1
                else:
                    break
            # Store the heading including the '#' marker in text for structure.
            sentences.append(Sentence(id=next_id, text=stripped, is_heading=True, level=level))
            next_id += 1
        else:
            # Split the content line into sentences.
            content_line = line.strip()
            parts = pattern.split(content_line)  # naive sentence tokenization
            for part in parts:
                part = part.strip()
                if part:
                    sentences.append(Sentence(id=next_id, text=part, is_heading=False, level=None))
                    next_id += 1
    return sentences