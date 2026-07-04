"""
Ablation Study Runner.

Executes systematic ablation experiments.
"""

import json
import time
from pathlib import Path
from typing import Optional, Callable
from dataclasses import dataclass, field

from .ablation_config import (
    AblationComponent,
    AblationConfig,
    AblationResult,
    AblationComparison,
)
from utils.logging import get_logger

logger = get_logger("AblationStudy")


class AblationStudy:
    """
    Framework for systematic ablation studies.
    
    Enables reproducible experiments by:
    1. Managing configurations
    2. Running experiments
    3. Comparing results
    4. Exporting for publication
    """
    
    def __init__(
        self,
        output_dir: str = "ablation_results",
        study_name: str = "ablation_study",
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.study_name = study_name
        self.configs: dict[str, AblationConfig] = {}
        self.results: list[AblationResult] = []
        
        logger.info(f"AblationStudy initialized: {study_name}")
    
    def add_config(self, config: AblationConfig) -> None:
        """Add a configuration to the study."""
        self.configs[config.name] = config
        logger.info(f"Added config: {config.name}")
    
    def setup_standard_ablations(self) -> None:
        """Set up standard ablation configurations."""
        # Baseline
        self.add_config(AblationConfig.baseline())
        
        # Minimal
        self.add_config(AblationConfig.minimal())
        
        # Individual ablations
        for component in AblationComponent:
            self.add_config(AblationConfig.ablate(component))
    
    def run_experiment(
        self,
        config: AblationConfig,
        doc_id: str,
        process_fn: Callable[[AblationConfig, str], tuple[float, float, float, float, int]],
    ) -> AblationResult:
        """
        Run a single experiment with given configuration.
        
        Args:
            config: Ablation configuration
            doc_id: Document identifier
            process_fn: Function that processes document and returns
                       (coherence, separation, size_cv, coverage, chunk_count)
        
        Returns:
            AblationResult with metrics
        """
        start_time = time.time()
        
        try:
            coherence, separation, size_cv, coverage, chunk_count = process_fn(config, doc_id)
            
            result = AblationResult(
                config_name=config.name,
                doc_id=doc_id,
                coherence=coherence,
                separation=separation,
                size_cv=size_cv,
                coverage=coverage,
                overall_score=0.35 * coherence + 0.25 * separation + 0.15 * (1 - size_cv) + 0.25 * coverage,
                processing_time_ms=(time.time() - start_time) * 1000,
                chunk_count=chunk_count,
            )
            
            self.results.append(result)
            return result
            
        except Exception as e:
            logger.error(f"Experiment failed: {e}")
            return AblationResult(
                config_name=config.name,
                doc_id=doc_id,
            )
    
    def run_all(
        self,
        doc_ids: list[str],
        process_fn: Callable,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> list[AblationResult]:
        """
        Run all configurations on all documents.
        """
        total = len(self.configs) * len(doc_ids)
        completed = 0
        
        for config in self.configs.values():
            for doc_id in doc_ids:
                self.run_experiment(config, doc_id, process_fn)
                completed += 1
                
                if progress_callback:
                    progress_callback(completed, total)
        
        return self.results
    
    def compare(
        self,
        baseline_name: str = "baseline",
        ablated_name: str = "",
    ) -> list[AblationComparison]:
        """
        Compare baseline with ablated configurations.
        """
        comparisons = []
        
        baseline_results = [r for r in self.results if r.config_name == baseline_name]
        
        for config_name in self.configs.keys():
            if config_name == baseline_name:
                continue
            
            if ablated_name and config_name != ablated_name:
                continue
            
            ablated_results = [r for r in self.results if r.config_name == config_name]
            
            if not baseline_results or not ablated_results:
                continue
            
            # Compute mean deltas
            baseline_coh = sum(r.coherence for r in baseline_results) / len(baseline_results)
            ablated_coh = sum(r.coherence for r in ablated_results) / len(ablated_results)
            
            baseline_sep = sum(r.separation for r in baseline_results) / len(baseline_results)
            ablated_sep = sum(r.separation for r in ablated_results) / len(ablated_results)
            
            baseline_overall = sum(r.overall_score for r in baseline_results) / len(baseline_results)
            ablated_overall = sum(r.overall_score for r in ablated_results) / len(ablated_results)
            
            baseline_time = sum(r.processing_time_ms for r in baseline_results) / len(baseline_results)
            ablated_time = sum(r.processing_time_ms for r in ablated_results) / len(ablated_results)
            
            # Determine which component was ablated
            component = config_name.replace("ablate_", "") if config_name.startswith("ablate_") else config_name
            
            comparison = AblationComparison(
                baseline_name=baseline_name,
                ablated_name=config_name,
                component_ablated=component,
                coherence_delta=baseline_coh - ablated_coh,
                separation_delta=baseline_sep - ablated_sep,
                overall_delta=baseline_overall - ablated_overall,
                time_delta=baseline_time - ablated_time,
                significant=abs(baseline_overall - ablated_overall) > 0.02,
            )
            
            comparisons.append(comparison)
        
        return comparisons
    
    def export_json(self, filename: Optional[str] = None) -> str:
        """Export results to JSON."""
        if not filename:
            filename = f"{self.study_name}_results.json"
        
        filepath = self.output_dir / filename
        
        data = {
            "study_name": self.study_name,
            "configs": {name: cfg.to_dict() for name, cfg in self.configs.items()},
            "results": [r.to_dict() for r in self.results],
            "comparisons": [c.to_dict() for c in self.compare()],
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Exported to {filepath}")
        return str(filepath)
    
    def export_csv(self, filename: Optional[str] = None) -> str:
        """Export results to CSV."""
        if not filename:
            filename = f"{self.study_name}_results.csv"
        
        filepath = self.output_dir / filename
        
        headers = [
            "config_name", "doc_id", "coherence", "separation",
            "size_cv", "coverage", "overall_score",
            "processing_time_ms", "chunk_count"
        ]
        
        lines = [",".join(headers)]
        
        for r in self.results:
            row = [
                r.config_name, r.doc_id,
                f"{r.coherence:.4f}", f"{r.separation:.4f}",
                f"{r.size_cv:.4f}", f"{r.coverage:.4f}",
                f"{r.overall_score:.4f}",
                f"{r.processing_time_ms:.2f}", str(r.chunk_count)
            ]
            lines.append(",".join(row))
        
        with open(filepath, 'w') as f:
            f.write("\n".join(lines))
        
        logger.info(f"Exported to {filepath}")
        return str(filepath)
    
    def summarize(self) -> dict:
        """Generate summary statistics."""
        if not self.results:
            return {}
        
        summary = {}
        
        for config_name in self.configs.keys():
            config_results = [r for r in self.results if r.config_name == config_name]
            
            if not config_results:
                continue
            
            summary[config_name] = {
                "n_docs": len(config_results),
                "mean_coherence": sum(r.coherence for r in config_results) / len(config_results),
                "mean_separation": sum(r.separation for r in config_results) / len(config_results),
                "mean_overall": sum(r.overall_score for r in config_results) / len(config_results),
                "mean_time_ms": sum(r.processing_time_ms for r in config_results) / len(config_results),
            }
        
        return summary
