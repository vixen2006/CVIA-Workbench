"""Fixed model reference battery: integrity-verified inputs for behavioural fingerprinting and probing.

``assets/battery/battery.json`` lists every input with its decoded-pixel SHA-256 and carries an overall
``digest = digest_json(items)``. :func:`load_battery` refuses to return a battery whose manifest digest or any
item's pixels do not verify, because a behavioural comparison is only meaningful if both models saw exactly the
same, known inputs. Pixel digests (not file digests) are used so the check is independent of PNG encoder
settings but sensitive to any single changed pixel value.

The battery contains reference scenes (the categories the detector was built for), environmental probes
(haze, low light, sensor degradation / noise, an unseen terrain) and a synthetic probe (uniform grey). It
contains no trigger patterns; trigger probing pastes a candidate pattern recovered by a dataset audit onto the
reference scenes at run time.

Limits: a battery is a finite sample. Agreement on it establishes agreement *on these inputs*; it cannot show
that two models agree on every possible input.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cvia.core.canonical import digest_json
from cvia.core.hashing import sha256_pixels
from cvia.core.imageio import ImageLoadError, load_rgb
from cvia.core.uris import battery_image_uri

MAX_ITEMS = 500
REFERENCE_CATEGORY = "reference scene"
_SAFE_FILE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class BatteryIntegrityError(ValueError):
    """The battery manifest or an input image failed verification."""


@dataclass(frozen=True)
class BatteryItem:
    id: str
    file: str
    category: str
    description: str
    pixels_sha256: str
    image: np.ndarray  # HxWx3 uint8 RGB (verified)

    @property
    def uri(self) -> str:
        return battery_image_uri(self.id)


@dataclass
class Battery:
    battery_id: str
    digest: str
    image_size: tuple[int, int]  # (W, H)
    items: list[BatteryItem]
    root: Path

    def __len__(self) -> int:
        return len(self.items)

    def by_id(self) -> dict[str, BatteryItem]:
        return {it.id: it for it in self.items}

    def ids(self) -> list[str]:
        return [it.id for it in self.items]

    def images(self) -> list[np.ndarray]:
        return [it.image for it in self.items]

    def reference_scenes(self) -> list[BatteryItem]:
        return [it for it in self.items if it.category == REFERENCE_CATEGORY]

    def png_path(self, input_id: str) -> Path:
        it = self.by_id().get(input_id)
        if it is None:
            raise KeyError(input_id)
        return self.root / it.file

    def manifest_view(self) -> dict:
        """Public description for the API (``GET /api/battery``)."""
        return {
            "battery_id": self.battery_id,
            "digest": self.digest,
            "items": [
                {"id": it.id, "category": it.category, "description": it.description, "uri": it.uri}
                for it in self.items
            ],
        }


def load_battery(assets_dir: Path | str, *, root: Path | str | None = None) -> Battery:
    """Load and verify ``<assets_dir>/battery`` (or ``root``). Raises :class:`BatteryIntegrityError`."""
    base = Path(root) if root is not None else Path(assets_dir) / "battery"
    mpath = base / "battery.json"
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise BatteryIntegrityError(f"battery manifest unreadable ({mpath.name}): {e}") from e
    if not isinstance(manifest, dict) or not isinstance(manifest.get("items"), list):
        raise BatteryIntegrityError("battery manifest has no item list")
    items_meta = manifest["items"]
    if not items_meta or len(items_meta) > MAX_ITEMS:
        raise BatteryIntegrityError(f"battery must contain 1..{MAX_ITEMS} items, found {len(items_meta)}")
    recorded = str(manifest.get("digest", ""))
    try:
        actual = digest_json(items_meta)
    except (ValueError, TypeError) as e:
        raise BatteryIntegrityError(f"battery item list is not canonicalisable: {e}") from e
    if actual != recorded:
        raise BatteryIntegrityError(
            f"battery item-list digest mismatch: manifest records {recorded[:16] or '<none>'}..., the item list "
            f"hashes to {actual[:16]}... (items were added, removed, reordered or edited)"
        )
    size = manifest.get("image_size") or [0, 0]
    try:
        w_exp, h_exp = int(size[0]), int(size[1])
    except (TypeError, ValueError, IndexError) as e:
        raise BatteryIntegrityError("battery manifest has an invalid image_size") from e
    seen: set[str] = set()
    items: list[BatteryItem] = []
    for meta in items_meta:
        if not isinstance(meta, dict):
            raise BatteryIntegrityError("battery item is not an object")
        iid, fname = str(meta.get("id", "")), str(meta.get("file", ""))
        if not _SAFE_ID.match(iid) or iid in seen:
            raise BatteryIntegrityError(f"invalid or duplicate battery item id {iid!r}")
        if not _SAFE_FILE.match(fname) or ".." in fname:
            raise BatteryIntegrityError(f"unsafe battery file name {fname!r}")
        seen.add(iid)
        try:
            img = load_rgb(base / fname, max_pixels=4 * 1024 * 1024, max_side=2048)
        except (ImageLoadError, OSError) as e:
            raise BatteryIntegrityError(f"battery item '{iid}' could not be decoded: {e}") from e
        if (img.shape[1], img.shape[0]) != (w_exp, h_exp):
            raise BatteryIntegrityError(
                f"battery item '{iid}' is {img.shape[1]}x{img.shape[0]}, manifest declares {w_exp}x{h_exp}"
            )
        digest = sha256_pixels(img)
        expected = str(meta.get("pixels_sha256", ""))
        if digest != expected:
            raise BatteryIntegrityError(
                f"battery item '{iid}' pixels do not match the recorded digest (expected {expected[:16]}..., "
                f"decoded {digest[:16]}...): the input was modified"
            )
        img.setflags(write=False)
        items.append(
            BatteryItem(
                id=iid,
                file=fname,
                category=str(meta.get("category", "")),
                description=str(meta.get("description", "")),
                pixels_sha256=digest,
                image=img,
            )
        )
    return Battery(
        battery_id=str(manifest.get("battery_id", "battery")),
        digest=recorded,
        image_size=(w_exp, h_exp),
        items=items,
        root=base,
    )
