"""
Graph Store wrapper for Graph-RLM.

This module provides a clean abstraction over NetworkX for graph storage.
Single Responsibility: Store and query knowledge graph structure.
"""

import json
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Any, Iterator

import networkx as nx
from rich.console import Console

from graph_rlm.config.settings import settings
from graph_rlm.utils.helpers import ensure_directory

console = Console()


@dataclass
class GraphNode:
    """
    Represents a node in the knowledge graph.
    
    Attributes:
        id: Unique node identifier.
        node_type: Type of node ('document', 'chunk', 'concept').
        content: Text content or label.
        metadata: Additional properties.
    """
    id: str
    node_type: str
    content: str
    metadata: dict


@dataclass
class GraphEdge:
    """
    Represents an edge in the knowledge graph.
    
    Attributes:
        source_id: Source node ID.
        target_id: Target node ID.
        edge_type: Type of relationship.
        metadata: Additional properties.
    """
    source_id: str
    target_id: str
    edge_type: str
    metadata: dict


class GraphStore:
    """
    Knowledge graph storage using NetworkX.
    
    Provides methods for adding nodes/edges and traversing the graph.
    Persists to JSON for portability.
    
    Example:
        store = GraphStore()
        store.add_node("n1", "concept", "Mitochondria", {})
        store.add_edge("n1", "n2", "related_to")
        neighbors = store.get_neighbors("n1")
    """
    
    def __init__(self, persist_path: Path | None = None) -> None:
        """
        Initialize the graph store.
        
        Args:
            persist_path: Path to the JSON file for persistence.
        """
        self.persist_path = persist_path or settings.graph_persist_path
        ensure_directory(self.persist_path.parent)
        
        self._graph = nx.DiGraph()
        
        # Load existing graph if available
        if self.persist_path.exists():
            self._load()
    
    def add_node(
        self,
        node_id: str,
        node_type: str,
        content: str,
        metadata: dict | None = None,
    ) -> None:
        """
        Add a node to the graph.
        
        Args:
            node_id: Unique identifier.
            node_type: Type of node.
            content: Text content.
            metadata: Additional properties.
        """
        self._graph.add_node(
            node_id,
            node_type=node_type,
            content=content,
            metadata=metadata or {},
        )
    
    def add_edge(
        self,
        source_id: str,
        target_id: str,
        edge_type: str,
        metadata: dict | None = None,
    ) -> None:
        """
        Add an edge between two nodes.
        
        Args:
            source_id: Source node ID.
            target_id: Target node ID.
            edge_type: Type of relationship.
            metadata: Additional properties.
        """
        self._graph.add_edge(
            source_id,
            target_id,
            edge_type=edge_type,
            metadata=metadata or {},
        )
    
    def get_node(self, node_id: str) -> GraphNode | None:
        """
        Retrieve a node by ID.
        
        Args:
            node_id: The node ID.
            
        Returns:
            GraphNode or None if not found.
        """
        if node_id not in self._graph:
            return None
        
        data = self._graph.nodes[node_id]
        return GraphNode(
            id=node_id,
            node_type=data.get("node_type", ""),
            content=data.get("content", ""),
            metadata=data.get("metadata", {}),
        )
    
    def get_neighbors(
        self,
        node_id: str,
        depth: int = 1,
        edge_types: list[str] | None = None,
    ) -> list[GraphNode]:
        """
        Get neighboring nodes up to a certain depth.
        
        Args:
            node_id: Starting node ID.
            depth: How many hops to traverse.
            edge_types: Filter by edge types (None for all).
            
        Returns:
            List of neighboring GraphNodes.
        """
        if node_id not in self._graph:
            return []
        
        visited = set()
        neighbors = []
        current_level = {node_id}
        
        for _ in range(depth):
            next_level = set()
            for nid in current_level:
                # Check outgoing edges
                for _, target, data in self._graph.out_edges(nid, data=True):
                    if edge_types and data.get("edge_type") not in edge_types:
                        continue
                    if target not in visited and target != node_id:
                        visited.add(target)
                        next_level.add(target)
                        node = self.get_node(target)
                        if node:
                            neighbors.append(node)
                
                # Check incoming edges
                for source, _, data in self._graph.in_edges(nid, data=True):
                    if edge_types and data.get("edge_type") not in edge_types:
                        continue
                    if source not in visited and source != node_id:
                        visited.add(source)
                        next_level.add(source)
                        node = self.get_node(source)
                        if node:
                            neighbors.append(node)
            
            current_level = next_level
        
        return neighbors
    
    def get_nodes_by_type(self, node_type: str) -> Iterator[GraphNode]:
        """
        Get all nodes of a specific type.
        
        Args:
            node_type: Type to filter by.
            
        Yields:
            GraphNode instances.
        """
        for node_id, data in self._graph.nodes(data=True):
            if data.get("node_type") == node_type:
                yield GraphNode(
                    id=node_id,
                    node_type=data.get("node_type", ""),
                    content=data.get("content", ""),
                    metadata=data.get("metadata", {}),
                )
    
    @property
    def node_count(self) -> int:
        """Number of nodes in the graph."""
        return self._graph.number_of_nodes()
    
    @property
    def edge_count(self) -> int:
        """Number of edges in the graph."""
        return self._graph.number_of_edges()
    
    def save(self) -> None:
        """Persist the graph to JSON."""
        data = nx.node_link_data(self._graph)
        with open(self.persist_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        console.print(f"[dim]Graph saved to {self.persist_path}[/dim]")
    
    def _load(self) -> None:
        """Load the graph from JSON."""
        with open(self.persist_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self._graph = nx.node_link_graph(data)
        console.print(f"[dim]Graph loaded from {self.persist_path}[/dim]")
    
    def clear(self) -> None:
        """Remove all nodes and edges."""
        self._graph.clear()
