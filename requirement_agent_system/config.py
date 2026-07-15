"""Configuration switches for V1/V2 pipeline behavior."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class PipelineConfig:
    benchmark_mode: bool = True
    use_error_analyzer_v2: bool = False
    use_error_routing: bool = False
    use_failure_memory: bool = False
    allow_test_regeneration: bool = False
    memory_scope: str = "none"  # none / per_sample / global
    write_memory_policy: str = "switch_only"
    max_memory_penalty: float = 0.4
    repair_threshold: float = 0.5
    switch_threshold: float = 0.4

    def system_version(self) -> str:
        if (
            self.use_error_analyzer_v2
            or self.use_error_routing
            or self.use_failure_memory
            or self.allow_test_regeneration
            or self.memory_scope != "none"
        ):
            return "v2"
        return "v1"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
