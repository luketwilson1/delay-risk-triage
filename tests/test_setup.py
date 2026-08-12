"""Smoke tests for the initial project setup."""


def test_project_package_is_importable() -> None:
    """Confirm the source package is importable from the repository root."""
    import src

    assert src.__doc__
