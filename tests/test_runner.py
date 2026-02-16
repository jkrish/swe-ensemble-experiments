from coder42.runner import _task_filter_regex


def test_task_filter_regex_escapes_ids() -> None:
    regex = _task_filter_regex(["django__django-11099", "repo.name-1"]) 
    assert regex.startswith("^(")
    assert regex.endswith(")$")
    assert "repo\\.name" in regex
