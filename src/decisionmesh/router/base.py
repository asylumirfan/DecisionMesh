from typing import Protocol

from decisionmesh.features import TaskFeatures
from decisionmesh.models import Decision, Task


class Router(Protocol):
    """Choose a route for a task using its extracted features."""

    def route(self, task: Task, features: TaskFeatures) -> Decision: ...
