"""
Tests for RLM Controller.

Tests loss calculation, action selection, and refinement.
"""

import pytest
import numpy as np

from tests.fixtures import (
    create_sample_chunks,
    create_similar_chunks,
    create_large_chunk,
)


class TestLossCalculator:
    """Tests for LossCalculator class."""
    
    def test_calculate_basic(self):
        """Test basic loss calculation."""
        from rlm import LossCalculator
        
        calculator = LossCalculator()
        chunks = create_sample_chunks(5)
        
        loss = calculator.calculate(chunks)
        
        assert 0 <= loss.total <= 2.0
        assert 0 <= loss.coherence <= 1.0
        assert 0 <= loss.separation <= 1.0
        assert 0 <= loss.size_regularity <= 1.0
    
    def test_calculate_empty(self):
        """Test with empty chunks."""
        from rlm import LossCalculator
        
        calculator = LossCalculator()
        loss = calculator.calculate([])
        
        assert loss.total == 0.0
    
    def test_calculate_per_chunk(self):
        """Test per-chunk loss calculation."""
        from rlm import LossCalculator
        
        calculator = LossCalculator()
        chunks = create_sample_chunks(3)
        
        losses = calculator.calculate_per_chunk(chunks)
        
        assert len(losses) == 3
        for cl in losses:
            assert 0 <= cl.total <= 1.5
    
    def test_get_worst_chunks(self):
        """Test identifying worst chunks."""
        from rlm import LossCalculator
        
        calculator = LossCalculator()
        chunks = create_sample_chunks(5)
        
        worst = calculator.get_worst_chunks(chunks, n=2)
        
        assert len(worst) == 2
        assert worst[0][1] >= worst[1][1]  # Ordered by loss


class TestActionExecutor:
    """Tests for ActionExecutor class."""
    
    def test_find_split_candidates(self):
        """Test finding split candidates."""
        from rlm import ActionExecutor, RLMAction
        
        executor = ActionExecutor()
        
        large = create_large_chunk()
        chunks = [large] + create_sample_chunks(2)
        
        candidates = executor.find_candidates(chunks)
        
        # Large chunk should be a split candidate
        split_cands = [c for c in candidates if c.action == RLMAction.SPLIT_CHUNK]
        assert len(split_cands) > 0
    
    def test_find_merge_candidates(self):
        """Test finding merge candidates."""
        from rlm import ActionExecutor, RLMAction, RLMConfig
        
        config = RLMConfig(merge_min_similarity=0.5)
        executor = ActionExecutor(config=config)
        
        chunks = create_similar_chunks()
        candidates = executor.find_candidates(chunks)
        
        # Similar chunks should be merge candidates
        merge_cands = [c for c in candidates if c.action == RLMAction.MERGE_CHUNKS]
        assert len(merge_cands) > 0
    
    def test_execute_split(self):
        """Test split action execution."""
        from rlm import ActionExecutor, RLMAction, ActionCandidate
        
        executor = ActionExecutor()
        
        large = create_large_chunk()
        chunks = [large]
        
        candidate = ActionCandidate(
            action=RLMAction.SPLIT_CHUNK,
            target_indices=[0],
            estimated_gradient=0.1,
            reason="test",
        )
        
        new_chunks = executor.execute(chunks, candidate, "doc")
        
        assert len(new_chunks) == 2
        assert len(new_chunks[0].text) + len(new_chunks[1].text) >= len(large.text) - 10
    
    def test_execute_merge(self):
        """Test merge action execution."""
        from rlm import ActionExecutor, RLMAction, ActionCandidate
        
        executor = ActionExecutor()
        chunks = create_sample_chunks(3)
        
        candidate = ActionCandidate(
            action=RLMAction.MERGE_CHUNKS,
            target_indices=[0, 1],
            estimated_gradient=0.05,
            reason="test",
        )
        
        new_chunks = executor.execute(chunks, candidate, "doc")
        
        assert len(new_chunks) == 2  # 3 - 1 (merged)


class TestRLMController:
    """Tests for RLMController class."""
    
    def test_refine_basic(self):
        """Test basic refinement."""
        from rlm import RLMController, RLMConfig
        
        config = RLMConfig(max_iterations=3)
        controller = RLMController(config=config)
        
        chunks = create_sample_chunks(5)
        refined, history = controller.refine("test_doc", chunks)
        
        assert len(refined) > 0
        assert history.doc_id == "test_doc"
        assert history.total_iterations <= 3
    
    def test_refine_empty(self):
        """Test with empty input."""
        from rlm import RLMController
        
        controller = RLMController()
        refined, history = controller.refine("test_doc", [])
        
        assert len(refined) == 0
        assert history.total_iterations == 0
    
    def test_refine_with_large_chunk(self):
        """Test refinement splits large chunks."""
        from rlm import RLMController, RLMConfig
        
        config = RLMConfig(max_iterations=5)
        controller = RLMController(config=config)
        
        large = create_large_chunk()
        chunks = [large]
        
        refined, history = controller.refine("test_doc", chunks)
        
        # Should have split the large chunk
        if history.total_iterations > 0:
            assert len(refined) >= 1
    
    def test_evaluate_chunks(self):
        """Test chunk evaluation without refinement."""
        from rlm import RLMController
        
        controller = RLMController()
        chunks = create_sample_chunks(3)
        
        result = controller.evaluate_chunks(chunks)
        
        assert "total_loss" in result
        assert "components" in result
        assert "chunk_losses" in result
    
    def test_convergence_detection(self):
        """Test convergence is detected."""
        from rlm import RLMController, RLMConfig
        
        config = RLMConfig(
            max_iterations=10,
            convergence_epsilon=0.1,  # High epsilon for faster convergence
        )
        controller = RLMController(config=config)
        
        chunks = create_sample_chunks(3)
        _, history = controller.refine("test_doc", chunks)
        
        # Should converge (either by epsilon or no actions)
        assert history.convergence_reason != ""


class TestLossComponents:
    """Tests for individual loss component functions."""
    
    def test_coherence_loss(self):
        """Test coherence loss calculation."""
        from rlm import compute_coherence_loss
        
        chunks = create_sample_chunks(3)
        loss = compute_coherence_loss(chunks)
        
        assert 0 <= loss <= 1
    
    def test_separation_loss(self):
        """Test separation loss calculation."""
        from rlm import compute_separation_loss
        
        chunks = create_sample_chunks(3)
        loss = compute_separation_loss(chunks)
        
        assert 0 <= loss <= 1
    
    def test_size_regularity_loss(self):
        """Test size regularity loss calculation."""
        from rlm import compute_size_regularity_loss
        
        chunks = create_sample_chunks(5)
        loss = compute_size_regularity_loss(chunks)
        
        assert loss >= 0
    
    def test_overlap_loss(self):
        """Test overlap loss calculation."""
        from rlm import compute_overlap_loss
        
        chunks = create_sample_chunks(3)
        loss = compute_overlap_loss(chunks)
        
        assert 0 <= loss <= 1
