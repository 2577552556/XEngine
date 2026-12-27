# Copyright (c) 2026 xengine Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Verify the installed EvoKernels package before enabling adaptive inference."""

from __future__ import annotations

from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile


def verify_worker_wheel(path: str, expected_sha256: str) -> None:
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != expected_sha256.lower():
        raise ValueError("adaptive wheel changed after policy approval")
    spec = find_spec("evokernels")
    if spec is None or not spec.origin or not spec.submodule_search_locations:
        raise ValueError("cannot locate installed evokernels package")
    root = Path(spec.origin).parent
    if list(spec.submodule_search_locations) != [str(root)]:
        raise ValueError("ambiguous evokernels import path")
    with ZipFile(BytesIO(data)) as wheel:
        expected = {
            name
            for name in wheel.namelist()
            if name.startswith("evokernels/") and not name.endswith("/")
        }
        installed = {
            file.relative_to(root.parent).as_posix()
            for file in root.rglob("*")
            if file.is_file() and "__pycache__" not in file.parts
        }
        if "evokernels/__init__.py" not in expected or installed != expected:
            raise ValueError("installed evokernels files differ from approved wheel")
        for name in expected:
            if (root.parent / name).read_bytes() != wheel.read(name):
                raise ValueError(f"installed {name} differs from approved wheel")
