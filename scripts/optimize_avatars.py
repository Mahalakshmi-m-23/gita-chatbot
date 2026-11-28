"""Shrink the avatar PNGs (they are generated at 448x448 but displayed
at 44-140 px). Resizes to 256x256 and re-saves optimised, keeping the
same filenames and format, so nothing in app.py changes. Also shrinks
the preview sheet. Run:  python scripts/optimize_avatars.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = 256

try:
    from PIL import Image
except ImportError:
    sys.exit("Pillow is required (it is in requirements.txt).")


def shrink(path, size):
    before = path.stat().st_size
    with Image.open(path) as im:
        im = im.convert("RGBA") if im.mode in ("RGBA", "LA", "P") else im.convert("RGB")
        if max(im.size) > size:
            im.thumbnail((size, size), Image.LANCZOS)
        tmp = path.with_suffix(".tmp.png")
        im.save(tmp, optimize=True)
    if tmp.stat().st_size < before:
        tmp.replace(path)
        return before, path.stat().st_size
    tmp.unlink()
    return before, before


def main():
    files = sorted((ROOT / "assets" / "avatars").glob("*.png"))
    files.append(ROOT / "assets" / "bot_avatar.png")
    total_b = total_a = 0
    for f in files:
        if not f.exists():
            continue
        b, a = shrink(f, TARGET)
        total_b += b; total_a += a
        print(f"{f.name:28s} {b/1024:7.0f} KB -> {a/1024:7.0f} KB")
    prev = ROOT / "assets" / "avatars_preview.png"
    if prev.exists():
        with Image.open(prev) as im:
            w, h = im.size
            b = prev.stat().st_size
            if w > 1100:
                im.resize((1100, int(h * 1100 / w)), Image.LANCZOS).save(prev, optimize=True)
            a = prev.stat().st_size
            total_b += b; total_a += a
            print(f"{'avatars_preview.png':28s} {b/1024:7.0f} KB -> {a/1024:7.0f} KB")
    print(f"\nTotal: {total_b/1048576:.2f} MB -> {total_a/1048576:.2f} MB "
          f"({100 - 100 * total_a / max(total_b, 1):.0f}% smaller)")


if __name__ == "__main__":
    main()
