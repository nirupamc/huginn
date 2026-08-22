"""Tests for Task domain models and TaskService."""

import pytest

from app.tasks.models import Task, TaskStatus
from app.tasks.service import TaskNotFoundError, TaskService


@pytest.fixture
def service() -> TaskService:
    """Fresh TaskService for each test — no shared state."""
    return TaskService()


# ---------------------------------------------------------------------------
# Task creation
# ---------------------------------------------------------------------------


def test_create_task_returns_task(service: TaskService) -> None:
    task = service.create(goal="Do something useful")
    assert isinstance(task, Task)
    assert task.goal == "Do something useful"


def test_newly_created_task_has_pending_status(service: TaskService) -> None:
    task = service.create(goal="Check the files")
    assert task.status == TaskStatus.PENDING


def test_created_task_has_non_empty_id(service: TaskService) -> None:
    task = service.create(goal="Any goal")
    assert task.id
    assert len(task.id) > 0


def test_created_task_ids_are_unique(service: TaskService) -> None:
    ids = {service.create(goal=f"Goal {i}").id for i in range(10)}
    assert len(ids) == 10


def test_created_task_has_timestamps(service: TaskService) -> None:
    task = service.create(goal="Timestamped task")
    assert task.created_at is not None
    assert task.updated_at is not None


# ---------------------------------------------------------------------------
# Task retrieval
# ---------------------------------------------------------------------------


def test_get_returns_same_task(service: TaskService) -> None:
    created = service.create(goal="Retrieve me")
    fetched = service.get(created.id)
    assert fetched.id == created.id
    assert fetched.goal == created.goal


def test_get_unknown_id_raises_task_not_found_error(service: TaskService) -> None:
    with pytest.raises(TaskNotFoundError):
        service.get("nonexistent-id-000")


def test_list_all_returns_all_tasks(service: TaskService) -> None:
    service.create(goal="Task one")
    service.create(goal="Task two")
    all_tasks = service.list_all()
    assert len(all_tasks) == 2


def test_count_reflects_stored_tasks(service: TaskService) -> None:
    assert service.count() == 0
    service.create(goal="a")
    service.create(goal="b")
    assert service.count() == 2


# ---------------------------------------------------------------------------
# Task API response helpers
# ---------------------------------------------------------------------------


def test_task_create_via_api_endpoint() -> None:
    """Validate CreateTaskRequest and TaskResponse models directly."""
    from app.tasks.models import CreateTaskRequest, TaskResponse

    req = CreateTaskRequest(goal="Inspect files")
    task = Task(goal=req.goal)
    resp = TaskResponse.from_task(task)

    assert resp.goal == "Inspect files"
    assert resp.status == TaskStatus.PENDING
    assert resp.id == task.id
