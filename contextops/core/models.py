"""Typed models for context engineering primitives."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class ContextType(str, Enum):
    """Supported context source categories."""

    RULE = "rule"
    DOC = "doc"
    MEMORY = "memory"
    TASK_STATE = "task_state"
    TOOL_RESULT = "tool_result"
    CONVERSATION = "conversation"


class ContextScope(str, Enum):
    """Scope controls where a source should be considered relevant."""

    GLOBAL = "global"
    PROJECT = "project"
    SESSION = "session"
    TASK = "task"


class AttentionRole(str, Enum):
    """Preferred prompt placement based on attention-aware layout."""

    FRONT_ANCHOR = "front_anchor"
    MIDDLE_SUPPORT = "middle_support"
    BACK_ANCHOR = "back_anchor"


class ContextAction(str, Enum):
    """Budget decision for a selected context item."""

    KEEP = "keep"
    SUMMARIZE = "summarize"
    DROP = "drop"


ATTENTION_ROLE_ORDER: tuple[AttentionRole, ...] = (
    AttentionRole.FRONT_ANCHOR,
    AttentionRole.MIDDLE_SUPPORT,
    AttentionRole.BACK_ANCHOR,
)


@dataclass(frozen=True)
class ContextSource:
    """A typed unit of information that may enter an agent context window."""

    id: str
    type: ContextType
    content: str
    scope: ContextScope = ContextScope.PROJECT
    category: str = "general"
    importance: float = 0.5
    recency: float = 0.5
    source_uri: str | None = None
    attention_role: AttentionRole | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("ContextSource.id cannot be empty")
        if not self.content.strip():
            raise ValueError("ContextSource.content cannot be empty")
        if not 0.0 <= self.importance <= 1.0:
            raise ValueError("importance must be between 0.0 and 1.0")
        if not 0.0 <= self.recency <= 1.0:
            raise ValueError("recency must be between 0.0 and 1.0")


@dataclass(frozen=True)
class ContextQuery:
    """Query constraints used by the registry and later retrieval layers."""

    task: str
    scope: ContextScope | None = None
    types: tuple[ContextType, ...] = ()
    categories: tuple[str, ...] = ()
    min_importance: float = 0.0

    def __post_init__(self) -> None:
        if not self.task.strip():
            raise ValueError("ContextQuery.task cannot be empty")
        if not 0.0 <= self.min_importance <= 1.0:
            raise ValueError("min_importance must be between 0.0 and 1.0")


@dataclass(frozen=True)
class ContextBundleItem:
    """A selected source placed into a specific context-window region."""

    source: ContextSource
    attention_role: AttentionRole
    reason: str
    action: ContextAction = ContextAction.KEEP
    original_chars: int = 0
    final_chars: int = 0
    budget_reason: str = "Within budget."
    rendered_content: str | None = None
    compression_reason: str | None = None

    @property
    def content_for_render(self) -> str:
        return self.rendered_content if self.rendered_content is not None else self.source.content


@dataclass(frozen=True)
class ContextBundle:
    """A renderable context bundle for a single task."""

    task: str
    items: tuple[ContextBundleItem, ...]

    def items_for_role(self, role: AttentionRole) -> tuple[ContextBundleItem, ...]:
        return tuple(item for item in self.items if item.attention_role == role)
