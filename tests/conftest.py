"""Keep regression tests offline unless an explicit HTTP mock is provided."""

import pytest
import requests


@pytest.fixture(autouse=True, scope="session")
def kaleido_without_chrome_extensions():
    """Launch Kaleido's headless Chrome with --disable-extensions.

    Every ``fig.to_image()`` starts Chrome with a brand-new profile. A fresh profile installs the
    extensions registered on the machine (Acrobat, McAfee, Docs Offline, ...), which downloads
    several MB into %TEMP% per launch and leaves it behind -- tens of GB over a full test run.
    """
    try:
        import kaleido
    except ImportError:
        yield
        return

    original_init = kaleido.Kaleido.__init__

    def init_without_extensions(self, *args, **kwargs):
        kwargs.setdefault("enable_extensions", False)
        original_init(self, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(kaleido.Kaleido, "__init__", init_without_extensions)
        yield


@pytest.fixture(autouse=True)
def block_unmocked_http(monkeypatch):
    """Fail if a UI rerun or test attempts an actual HTTP request."""
    def blocked(*args, **kwargs):
        raise AssertionError("Unexpected HTTP access in an offline regression test")
    monkeypatch.setattr(requests.sessions.Session, "request", blocked)
