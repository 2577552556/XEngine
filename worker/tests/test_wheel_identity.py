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

from hashlib import sha256
import sys
from zipfile import ZipFile

import pytest

from xengine_worker.wheel_identity import verify_worker_wheel


def test_worker_checks_imported_package_against_wheel(tmp_path, monkeypatch):
    wheel = tmp_path / "kernels.whl"
    with ZipFile(wheel, "w") as archive:
        archive.writestr("evokernels/__init__.py", "")
        archive.writestr("evokernels/kernel.py", "version = 1")
        archive.extractall(tmp_path)
    monkeypatch.delitem(sys.modules, "evokernels", raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))
    digest = sha256(wheel.read_bytes()).hexdigest()
    verify_worker_wheel(str(wheel), digest)
    with pytest.raises(ValueError, match="changed"):
        verify_worker_wheel(str(wheel), "0" * 64)
    kernel = tmp_path / "evokernels/kernel.py"
    kernel.write_text("version = 2")
    with pytest.raises(ValueError, match="kernel.py"):
        verify_worker_wheel(str(wheel), digest)
    kernel.unlink()
    with pytest.raises(ValueError, match="files differ"):
        verify_worker_wheel(str(wheel), digest)
