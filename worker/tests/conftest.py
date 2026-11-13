import pytest


@pytest.fixture(autouse=True)
def plenty_of_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cache keeps `DISK_RESERVE` free on the real disk; tests' tmp_path may have less (a
    small /tmp tmpfs), which would evict everything. Tests of that rule patch it again."""
    monkeypatch.setattr("degas_worker.cache._disk_free", lambda _path: 1 << 50)
