# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import site
import sys
from pathlib import Path

import uvicorn


def _disable_user_site_packages():
    user_site = site.getusersitepackages()
    normalized_user_site = os.path.normcase(os.path.abspath(user_site))
    sys.path[:] = [
        path
        for path in sys.path
        if os.path.normcase(os.path.abspath(path or os.getcwd())) != normalized_user_site
    ]
    site.ENABLE_USER_SITE = False


def _configure_utf8_stdio():
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


_disable_user_site_packages()
_configure_utf8_stdio()

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR / "project"
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from project.demo_server import DEMO_PORT, app


if __name__ == "__main__":
    host = os.environ.get("COURSE_DEMO_HOST", "0.0.0.0")
    port = int(os.environ.get("COURSE_DEMO_PORT", str(DEMO_PORT)))
    uvicorn.run(app, host=host, port=port)
