import re

from coder42.runner import _build_guided_instance_template, _build_standard_instance_template, _task_filter_regex


def test_task_filter_regex_escapes_ids() -> None:
    regex = _task_filter_regex(["django__django-11099", "repo.name-1"]) 
    assert regex.startswith("^(")
    assert regex.endswith(")$")
    assert "repo\\.name" in regex


def test_standard_instance_template_uses_double_brace_task_placeholder() -> None:
    template = _build_standard_instance_template()
    assert "{{task}}" in template
    assert re.search(r"(?<!\{)\{task\}(?!\})", template) is None


def test_standard_instance_template_includes_retry_hint() -> None:
    hint = "<retry_hint>\nFocus on astropy/modeling/separable.py\n</retry_hint>\n\n"
    template = _build_standard_instance_template(hint_block=hint)
    assert hint in template
    assert "Do not run pip install, setup.py, or build commands." in template


def test_guided_instance_template_uses_double_brace_task_placeholder() -> None:
    template = _build_guided_instance_template()
    assert "{{task}}" in template
    assert re.search(r"(?<!\{)\{task\}(?!\})", template) is None
    assert "Do not run pip install, setup.py, or build commands." in template
