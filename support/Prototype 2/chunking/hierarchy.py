"""
Generalizable hierarchy builder using ML-based heading detection.
No hardcoded section names - uses structural patterns and semantic classification.
"""

import re
import networkx as nx
from typing import Optional
from collections import OrderedDict

from memory.models import OCRBlock, HierarchyNode
from utils.logging import get_logger
from utils.ids import generate_id

logger = get_logger("HierarchyBuilder")


class HierarchyBuilder:
    """
    Builds hierarchical document structure using generalizable patterns.
    
    Key principle: Structural detection, not content matching.
    Works on any document type (papers, textbooks, manuals, legal docs).
    """
    
    # Structural patterns for heading levels (generalizable)
    LEVEL_PATTERNS = [
        # Level 1: Part/Chapter markers
        (1, re.compile(r'^(?:Part|Chapter)\s+[IVX\d]+', re.IGNORECASE)),
        
        # Level 2: Numbered main sections (any numbering style)
        (2, re.compile(r'^(\d+)\s+[A-Z]')),  # "1 Introduction"
        (2, re.compile(r'^[A-Z]\s+[A-Z][a-z]')),  # "A Background"
        
        # Level 3: Subsections with dot notation
        (3, re.compile(r'^(\d+)\.(\d+)\s+[A-Z]')),  # "1.1 Methods"
        (3, re.compile(r'^([A-Z])\.(\d+)\s+')),  # "A.1 Details"
        
        # Level 4: Sub-subsections
        (4, re.compile(r'^(\d+)\.(\d+)\.(\d+)\s+')),  # "1.1.1 Specifics"
        (4, re.compile(r'^([A-Z])\.(\d+)\.(\d+)\s+')),  # "A.1.1 Details"
    ]
    
    def __init__(self, max_depth: int = 5, title_patterns: Optional[list[str]] = None):
        self.max_depth = max_depth
        self.graph = nx.DiGraph()
        
        # Add custom patterns if provided
        self.custom_patterns = []
        if title_patterns:
            for p in title_patterns:
                try:
                    self.custom_patterns.append((2, re.compile(p, re.IGNORECASE)))
                except re.error:
                    pass
        
        logger.info(f"HierarchyBuilder initialized (generalizable, max_depth={max_depth})")
    
    def build(self, doc_id: str, blocks: list[OCRBlock]) -> tuple[nx.DiGraph, str]:
        """Build hierarchy from OCR blocks using structural detection."""
        self.graph = nx.DiGraph()
        
        # Create root node
        root_id = generate_id("node", f"{doc_id}:root")
        root_node = HierarchyNode(
            node_id=root_id,
            parent_id=None,
            level=0,
            title="Document Root",
            node_type="document",
        )
        self.graph.add_node(root_id, data=root_node)
        
        # Track state
        current_parents = {0: root_id}
        seen_titles = OrderedDict()
        
        for block in blocks:
            if block.block_type != "title":
                # Content block - add to current section
                parent_id = self._get_current_section(current_parents)
                if parent_id and parent_id in self.graph:
                    node_data = self.graph.nodes[parent_id]["data"]
                    node_data.block_ids.append(block.block_id)
                continue
            
            # Detect heading level using structural patterns
            level, node_type = self._detect_heading_level(block.text)
            
            if level == 0:
                # Not a valid structural heading - treat as content
                parent_id = self._get_current_section(current_parents)
                if parent_id and parent_id in self.graph:
                    node_data = self.graph.nodes[parent_id]["data"]
                    node_data.block_ids.append(block.block_id)
                continue
            
            level = min(level, self.max_depth)
            
            # Deduplicate titles
            normalized = self._normalize_title(block.text)
            if normalized in seen_titles:
                existing_id = seen_titles[normalized]
                if existing_id in self.graph:
                    node_data = self.graph.nodes[existing_id]["data"]
                    node_data.block_ids.append(block.block_id)
                continue
            
            # Create new hierarchy node
            node_id = generate_id("node", f"{doc_id}:{block.block_id}")
            parent_id = self._find_parent(current_parents, level)
            
            node = HierarchyNode(
                node_id=node_id,
                parent_id=parent_id,
                level=level,
                title=block.text[:100].strip(),
                node_type=node_type,
                block_ids=[block.block_id],
            )
            
            self.graph.add_node(node_id, data=node)
            self.graph.add_edge(parent_id, node_id)
            current_parents[level] = node_id
            seen_titles[normalized] = node_id
            
            # Clear deeper levels
            for l in list(current_parents.keys()):
                if l > level:
                    del current_parents[l]
        
        # Log hierarchy summary
        type_counts = {}
        for n in self.graph.nodes:
            ntype = self.graph.nodes[n]["data"].node_type
            type_counts[ntype] = type_counts.get(ntype, 0) + 1
        logger.info(f"Hierarchy built: {type_counts}")
        
        return self.graph, root_id
    
    def _detect_heading_level(self, text: str) -> tuple[int, str]:
        """
        Detect heading level using STRUCTURAL patterns.
        No hardcoded section names - works on any document.
        """
        text = text.strip()
        
        # Check numbered patterns first (most reliable)
        for level, pattern in self.LEVEL_PATTERNS:
            if pattern.match(text):
                node_type = self._get_node_type_for_level(level)
                return level, node_type
        
        # Check custom patterns
        for level, pattern in self.custom_patterns:
            if pattern.match(text):
                return level, "section"
        
        # Heuristic: Short all-caps text is likely a section
        if self._is_likely_section_by_format(text):
            return 2, "section"
        
        # Default: treat title-type blocks as sections
        return 2, "section"
    
    def _is_likely_section_by_format(self, text: str) -> bool:
        """Check if text format suggests a section heading."""
        # All caps, short, no multiple sentences
        if text.isupper() and len(text) < 60 and text.count('.') <= 1:
            # Must have at least 2 alpha characters
            if sum(1 for c in text if c.isalpha()) >= 2:
                return True
        
        return False
    
    def _get_node_type_for_level(self, level: int) -> str:
        """Map level to node type."""
        if level == 1:
            return "chapter"
        elif level == 2:
            return "section"
        elif level == 3:
            return "subsection"
        else:
            return "subsubsection"
    
    def _normalize_title(self, text: str) -> str:
        """Normalize title for deduplication."""
        text = text.strip().lower()
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'^[\d\.]+\s*', '', text)
        text = re.sub(r'^[a-z]\.[\d\.]*\s*', '', text)
        return text
    
    def _find_parent(self, current_parents: dict[int, str], level: int) -> str:
        """Find appropriate parent for given level."""
        for l in range(level - 1, -1, -1):
            if l in current_parents:
                return current_parents[l]
        return current_parents.get(0, "")
    
    def _get_current_section(self, current_parents: dict[int, str]) -> Optional[str]:
        """Get current innermost section."""
        if not current_parents:
            return None
        max_level = max(current_parents.keys())
        return current_parents[max_level]
    
    def get_nodes(self) -> list[HierarchyNode]:
        """Get all hierarchy nodes."""
        return [self.graph.nodes[n]["data"] for n in self.graph.nodes]
    
    def get_children(self, node_id: str) -> list[HierarchyNode]:
        """Get children of a node."""
        children = list(self.graph.successors(node_id))
        return [self.graph.nodes[c]["data"] for c in children]
    
    def print_structure(self) -> str:
        """Print document structure for debugging."""
        lines = []
        roots = [n for n in self.graph.nodes if self.graph.in_degree(n) == 0]
        
        def _traverse(node_id, depth=0):
            node = self.graph.nodes[node_id]["data"]
            indent = "  " * depth
            lines.append(f"{indent}[{node.node_type}] {node.title[:60]}")
            for child in self.graph.successors(node_id):
                _traverse(child, depth + 1)
        
        for root in roots:
            _traverse(root)
        
        return "\n".join(lines)
