"""Task and model registry for AudioBench-Multi."""

from typing import Dict, Type


class _Registry:
    """Simple class registry with decorator-based registration."""

    def __init__(self, name: str):
        self._name = name
        self._registry: Dict[str, type] = {}

    def register(self, name: str):
        """Decorator to register a class under the given name."""
        def decorator(cls):
            if name in self._registry:
                raise ValueError(f"{self._name}: '{name}' is already registered")
            self._registry[name] = cls
            cls._registry_name = name
            return cls
        return decorator

    def get(self, name: str) -> type:
        if name not in self._registry:
            available = list(self._registry.keys())
            raise KeyError(
                f"{self._name}: '{name}' not found. Available: {available}"
            )
        return self._registry[name]

    def list_tasks(self) -> list:
        return list(self._registry.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._registry

    def __repr__(self) -> str:
        return f"{self._name}({list(self._registry.keys())})"


TaskRegistry = _Registry("TaskRegistry")
ModelRegistry = _Registry("ModelRegistry")
