"""Version-neutral atomic text writes: a crash never leaves half a file."""
import os
from pathlib import Path
import shutil
from uuid import uuid4


def write_text(path, text):
    """Write ``text`` next to ``path``, then replace ``path`` in one step (its file mode is kept)."""
    path = Path(path)
    temp = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        with temp.open('x', encoding='utf8') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            shutil.copymode(path, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return path
