"""Build the installable extension zip: dist/marble_music-<version>.zip

Blender 4.2+: Edit > Preferences > Get Extensions > (v) > Install from Disk.
The zip has blender_manifest.toml at its root, as Blender expects.
"""

import os
import re
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = os.path.join(ROOT, "marble_music")


def version() -> str:
    with open(os.path.join(PACKAGE, "blender_manifest.toml"), encoding="utf-8") as fh:
        return re.search(r'^version\s*=\s*"([^"]+)"', fh.read(), re.M).group(1)


def build(out_dir: str = os.path.join(ROOT, "dist")) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"marble_music-{version()}.zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(os.listdir(PACKAGE)):
            if name.endswith((".py", ".toml")):
                zf.write(os.path.join(PACKAGE, name), name)
        zf.write(os.path.join(ROOT, "LICENSE"), "LICENSE")
    return path


if __name__ == "__main__":
    print(build(*sys.argv[1:]))
