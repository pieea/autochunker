from preprocessing import Sentence

class Node:
    def __init__(self, text, is_heading=False, level=None):
        self.text = text            # content of this node (heading text or chunk text)
        self.is_heading = is_heading
        self.level = level          # heading level (if applicable)
        self.children = []          # list of child Node objects

def build_tree(sentences, merged_ranges, chunk_texts):
    """
    Builds a hierarchical tree of chunks based on document structure.
    Returns the root node of the tree.
    """
    # Create root node for the document
    root = Node("Document", is_heading=True, level=0)
    heading_nodes = {}  # map from heading sentence ID to Node

    # First pass: build tree of headings using a stack (to respect heading levels)
    stack = [root]
    for sent in sentences:
        if sent.is_heading:
            # Create a node for this heading
            node = Node(sent.text, is_heading=True, level=sent.level)
            heading_nodes[sent.id] = node
            # Find the appropriate parent based on heading level
            while stack and stack[-1].level is not None and stack[-1].level >= sent.level:
                stack.pop()
            parent = stack[-1] if stack else root
            parent.children.append(node)
            stack.append(node)
    # Second pass: attach chunk nodes under the appropriate heading nodes
    # Prepare a mapping from each sentence ID to the nearest parent heading ID
    heading_context = {}
    parent_map = {}
    for sent in sentences:
        if sent.is_heading:
            # Update current heading context at this level
            lvl = sent.level
            heading_context[lvl] = sent.id
            # Remove deeper levels from context when a new higher-level heading appears
            for l in [lvl_key for lvl_key in heading_context.keys() if lvl_key > lvl]:
                heading_context.pop(l, None)
            # Parent of this heading (if any) is the closest heading above it
            higher_levels = [l for l in heading_context.keys() if l < lvl]
            parent_map[sent.id] = heading_context[max(higher_levels)] if higher_levels else None
        else:
            # For content sentences, parent is the last seen heading of any level
            parent_map[sent.id] = heading_context[max(heading_context.keys())] if heading_context else None

    # Create and attach chunk nodes
    for idx, (start_id, end_id) in enumerate(merged_ranges):
        chunk_text = chunk_texts[idx]
        if start_id in heading_nodes:
            # If chunk starts with a heading, attach a content node under that heading (if content exists)
            heading_node = heading_nodes[start_id]
            if chunk_text != heading_node.text:  # if there's additional content beyond the heading
                chunk_node = Node(chunk_text, is_heading=False, level=heading_node.level)
                heading_node.children.insert(0, chunk_node)  # put content before subheadings
        else:
            # Chunk without its own heading – attach to nearest parent heading (or root if none)
            parent_heading_id = parent_map.get(start_id)
            parent_node = heading_nodes[parent_heading_id] if parent_heading_id in heading_nodes else root
            chunk_node = Node(chunk_text, is_heading=False, level=(parent_node.level if parent_node else 0))
            parent_node.children.append(chunk_node)
    return root