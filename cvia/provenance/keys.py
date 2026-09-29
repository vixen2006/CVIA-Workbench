"""Ed25519 signing keys for inference records, checkpoints, the workbench audit log and reports.

Key source precedence (first match wins):

1. ``CVIA_SIGNING_KEY`` environment variable (surfaced as ``Settings.signing_key_b64``). Accepted encodings:
   a PEM ``PRIVATE KEY`` block (literal newlines or ``\\n`` escapes), base64 of a PKCS#8 DER private key, or
   base64 of a raw 32-byte Ed25519 seed. This is the recommended deployment option: the key lives in the
   platform's secret store and every restart signs with the same identity.
2. ``<data_dir>/keys/signing_key.pem`` (PKCS#8 PEM, unencrypted). Created on first use with ``os.open(...,
   0o600)`` inside a directory created with mode ``0o700``. On Windows the POSIX mode bits are not enforced;
   the file inherits the ACL of the data directory, which must therefore be restricted by the operator.
   An existing but unreadable/corrupt key file is an error — it is never silently replaced, because replacing
   it would make every record signed with the old key unverifiable against the published public key.
3. Otherwise a fresh key is generated. In **public** mode (ephemeral hosting, e.g. Render free plan) no key
   file is written; one in-memory key is generated per process and per data directory. Consequence: records
   and reports produced before a restart verify only with the public key exported *by that boot* (every export
   bundle and report embeds its public key and key id for exactly this reason).

``key_id`` = first 16 hex characters of SHA-256 over the raw 32-byte public key. It identifies which key a
record claims to be signed with; it is not a secret and not a substitute for comparing the full public key
(or its SHA-256 fingerprint) against a value obtained out of band.

Private key material is never logged, never included in ``repr``, cannot be pickled and is never exported:
the only way the private key leaves this module is the one-time write of the local key file.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import logging
import os
import stat
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

if TYPE_CHECKING:
    from cvia.config import Settings

log = logging.getLogger(__name__)

KeySource = Literal["env", "file", "generated_file", "ephemeral"]

KEY_DIR_NAME = "keys"
KEY_FILE_NAME = "signing_key.pem"
PUBLIC_KEY_FILE_NAME = "signing_key.pub.pem"


class KeyConfigurationError(ValueError):
    """The configured signing key cannot be used. Messages never contain key material."""


def raw_public_bytes(pk: Ed25519PublicKey) -> bytes:
    """Raw 32-byte encoding of an Ed25519 public key."""
    return pk.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def key_id_for_raw_public_key(raw: bytes) -> str:
    """16-hex key id of a raw 32-byte Ed25519 public key."""
    if len(raw) != 32:
        raise ValueError(f"Ed25519 public key must be 32 bytes, got {len(raw)}")
    return hashlib.sha256(raw).hexdigest()[:16]


def public_key_from_pem(pem: str | bytes) -> Ed25519PublicKey:
    """Parse a ``PUBLIC KEY`` PEM and require it to be Ed25519.

    Private-key PEMs are rejected explicitly so that a private key can never be mistaken for (and published
    as) a verification key.
    """
    data = pem.encode("ascii", "strict") if isinstance(pem, str) else bytes(pem)
    if b"PRIVATE KEY" in data:
        raise ValueError("expected a PUBLIC KEY PEM, got a private key; refusing to use or publish it")
    try:
        pk = serialization.load_pem_public_key(data)
    except (ValueError, TypeError) as e:
        raise ValueError(f"public key PEM could not be parsed: {e}") from e
    if not isinstance(pk, Ed25519PublicKey):
        raise ValueError(f"public key is {type(pk).__name__}, expected Ed25519")  # noqa: TRY004 - bad input data
    return pk


def key_id_for_public_pem(pem: str | bytes) -> str:
    """Key id (first 16 hex of SHA-256 of the raw public key) for a ``PUBLIC KEY`` PEM."""
    return key_id_for_raw_public_key(raw_public_bytes(public_key_from_pem(pem)))


def public_key_fingerprint(pem: str | bytes) -> str:
    """Full SHA-256 (hex) of the raw 32-byte public key — the value to compare out of band."""
    return hashlib.sha256(raw_public_bytes(public_key_from_pem(pem))).hexdigest()


def verify_signature(public_key: Ed25519PublicKey | str | bytes, signature: bytes, data: bytes) -> bool:
    """Ed25519 verification returning a bool (never raises for a bad signature)."""
    pk = public_key if isinstance(public_key, Ed25519PublicKey) else public_key_from_pem(public_key)
    if len(signature) != 64:
        return False
    try:
        pk.verify(signature, data)
        return True
    except InvalidSignature:
        return False


class SigningKey:
    """An Ed25519 private key plus its public identity.

    Only :meth:`sign` touches the private key. ``repr`` shows the key id and source, never key bytes, and the
    object refuses to be pickled.
    """

    __slots__ = ("_pk", "_sk", "key_id", "public_key_pem", "public_key_raw", "source")

    def __init__(self, private_key: Ed25519PrivateKey, source: KeySource):
        if not isinstance(private_key, Ed25519PrivateKey):
            raise KeyConfigurationError(f"signing key must be Ed25519, got {type(private_key).__name__}")
        self._sk = private_key
        self._pk = private_key.public_key()
        self.public_key_raw: bytes = raw_public_bytes(self._pk)
        self.key_id: str = key_id_for_raw_public_key(self.public_key_raw)
        self.public_key_pem: str = self._pk.public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        ).decode("ascii")
        self.source: KeySource = source

    @classmethod
    def generate(cls, source: KeySource = "ephemeral") -> SigningKey:
        return cls(Ed25519PrivateKey.generate(), source)

    def sign(self, data: bytes) -> bytes:
        """Raw 64-byte Ed25519 signature over ``data``."""
        return self._sk.sign(bytes(data))

    def public_key(self) -> Ed25519PublicKey:
        return self._pk

    def verify(self, signature: bytes, data: bytes) -> bool:
        return verify_signature(self._pk, signature, data)

    @property
    def fingerprint(self) -> str:
        """SHA-256 (hex) of the raw public key."""
        return hashlib.sha256(self.public_key_raw).hexdigest()

    @property
    def persistent(self) -> bool:
        return self.source in ("env", "file", "generated_file")

    def __repr__(self) -> str:
        return f"SigningKey(key_id={self.key_id!r}, source={self.source!r})"

    def __reduce__(self):
        raise TypeError("SigningKey holds private key material and cannot be pickled")


# ------------------------------------------------------------------------------------------ loading


def _parse_env_key(value: str) -> Ed25519PrivateKey:
    text = value.strip()
    if "\\n" in text and "-----BEGIN" in text:
        text = text.replace("\\n", "\n")
    try:
        if text.startswith("-----BEGIN"):
            key = serialization.load_pem_private_key(text.encode("ascii"), password=None)
        else:
            compact = "".join(text.split())
            try:
                raw = base64.b64decode(compact, validate=True)
            except (binascii.Error, ValueError):
                raw = base64.urlsafe_b64decode(compact + "=" * (-len(compact) % 4))
            if raw.startswith(b"-----BEGIN"):
                key = serialization.load_pem_private_key(raw, password=None)
            elif len(raw) == 32:
                key = Ed25519PrivateKey.from_private_bytes(raw)
            else:
                key = serialization.load_der_private_key(raw, password=None)
    except (ValueError, TypeError, binascii.Error, UnicodeError, UnsupportedAlgorithm) as e:
        # Do not include the value or the parser message (which may echo input) in the error.
        raise KeyConfigurationError(
            "CVIA_SIGNING_KEY could not be parsed (expected PEM, base64 PKCS#8 DER or base64 32-byte seed)"
        ) from e
    if not isinstance(key, Ed25519PrivateKey):
        raise KeyConfigurationError(f"CVIA_SIGNING_KEY is a {type(key).__name__}, expected an Ed25519 private key")
    return key


def _private_pem(key: Ed25519PrivateKey) -> bytes:
    return key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        try:
            os.chmod(path, 0o700)
        except OSError as e:  # pragma: no cover - platform dependent
            log.warning("could not restrict permissions of key directory %s: %s", path, e)


def _load_key_file(path: Path) -> Ed25519PrivateKey:
    if os.name == "posix":
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & 0o077:
            log.warning("signing key file %s is accessible by group/other (mode %o); restrict it to 0600", path, mode)
    try:
        key = serialization.load_pem_private_key(path.read_bytes(), password=None)
    except (ValueError, TypeError, UnsupportedAlgorithm) as e:
        raise KeyConfigurationError(
            f"signing key file {path} exists but could not be parsed; it is not replaced automatically "
            "because records signed with it would become unverifiable"
        ) from e
    if not isinstance(key, Ed25519PrivateKey):
        raise KeyConfigurationError(f"signing key file {path} does not hold an Ed25519 private key")
    return key


def _create_key_file(path: Path) -> tuple[Ed25519PrivateKey, bool]:
    """Create the key file exclusively (0600). Returns (key, created). Loses races gracefully."""
    _ensure_private_dir(path.parent)
    key = Ed25519PrivateKey.generate()
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(str(path), flags, 0o600)
    except FileExistsError:
        return _load_key_file(path), False
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(_private_pem(key))
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        try:
            path.unlink()
        except OSError:
            pass
        raise
    pub_path = path.with_name(PUBLIC_KEY_FILE_NAME)
    try:
        pub_path.write_text(SigningKey(key, "generated_file").public_key_pem, encoding="ascii")
    except OSError as e:  # pragma: no cover - the public copy is a convenience only
        log.warning("could not write public key copy %s: %s", pub_path, e)
    return key, True


_ephemeral_lock = threading.Lock()
_ephemeral_keys: dict[str, SigningKey] = {}


def key_file_path(settings: Settings | None = None) -> Path:
    from cvia.config import get_settings

    s = settings or get_settings()
    return Path(s.data_dir) / KEY_DIR_NAME / KEY_FILE_NAME


def load_or_create_signing_key(settings: Settings | None = None) -> SigningKey:
    """Return the workbench signing key following the documented precedence (module docstring)."""
    from cvia.config import get_settings

    s = settings or get_settings()
    env_value = s.signing_key_b64 or os.environ.get("CVIA_SIGNING_KEY") or None
    if env_value:
        return SigningKey(_parse_env_key(env_value), "env")
    if s.is_public:
        cache_key = str(Path(s.data_dir))
        with _ephemeral_lock:
            key = _ephemeral_keys.get(cache_key)
            if key is None:
                key = SigningKey.generate("ephemeral")
                _ephemeral_keys[cache_key] = key
                log.info("public mode: generated ephemeral signing key %s (not persisted)", key.key_id)
            return key
    path = key_file_path(s)
    if path.is_file():
        return SigningKey(_load_key_file(path), "file")
    sk, created = _create_key_file(path)
    if created:
        log.info("created signing key %s at %s", SigningKey(sk, "generated_file").key_id, path)
    return SigningKey(sk, "generated_file" if created else "file")


def reset_ephemeral_keys() -> None:
    """For tests: forget per-process ephemeral keys."""
    with _ephemeral_lock:
        _ephemeral_keys.clear()


def raw_public_key_from_pem(pem: str | bytes) -> bytes:
    """Raw 32-byte public key from a ``PUBLIC KEY`` PEM."""
    return raw_public_bytes(public_key_from_pem(pem))
