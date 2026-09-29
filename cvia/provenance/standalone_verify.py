#!/usr/bin/env python3
"""CVIA Workbench - standalone verifier for signed inference-record logs (``cvia.inference-record/v1``).

Usage::

    python verify.py records.jsonl --pubkey public_key.pem [--approved approved_models.json]
                     [--checkpoint checkpoint.json] [--json] [--pure-python]

Exit status: 0 only if every record verifies (and the checkpoint, if given, matches); 1 if verification
fails; 2 for usage or input errors (unreadable files, unusable public key).

This file is self-contained: Python 3.8+ standard library only. If the ``cryptography`` package is
importable it is used for Ed25519; otherwise - or with ``--pure-python`` - the pure-Python RFC 8032
verifier embedded below is used (slower, roughly a few milliseconds per record, but dependency-free and
short enough to audit). It is an independent implementation of the checks performed by the workbench
(``cvia.provenance.verify``); the workbench test-suite cross-checks both on valid and tampered logs.

Per record it checks: structure; key id; Ed25519 signature over the canonical payload; ``record_hash``;
output digest (detections -> ``output.sha256``); config digest (params -> ``config.sha256``); approved model
digest (with ``--approved``); chain link to the preceding record (genesis = 64 zeros); contiguous sequence;
replayed records (duplicate run_id / nonce / record). With ``--checkpoint`` it also detects deletion of the
newest records (tail truncation) and rewriting of the log up to the checkpoint head.

Canonical JSON = ``json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`` encoded
as UTF-8. Signed payloads contain no floating-point numbers, so this equals RFC 8785 (JCS).

Trust anchors: the public key and the approved-model list must come from an authoritative source. Compare
the printed key fingerprint with the value published out of band; do not trust a key only because it was
shipped next to the records. A valid chain shows the key holder sealed these records in this order; it does
not show that a model is free of hidden behaviour.
"""

# This script is shipped to third parties and promises Python 3.8+: it keeps printf-style formatting and
# does not use str.removeprefix (3.9+), whatever the workbench's own lint target is.
# ruff: noqa: UP031, FURB188

from __future__ import annotations

import argparse
import base64
import binascii
import bisect
import hashlib
import json
import re
import sys

# ------------------------------------------------------------------------------ Ed25519 (RFC 8032, pure Python)

_P = 2 ** 255 - 19
_L = 2 ** 252 + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_SQRT_M1 = pow(2, (_P - 1) // 4, _P)


def _recover_x(y, sign):
    if y >= _P:
        return None
    x2 = (y * y - 1) * pow(_D * y * y + 1, _P - 2, _P) % _P
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P != 0:
        x = x * _SQRT_M1 % _P
    if (x * x - x2) % _P != 0:
        return None
    if (x & 1) != sign:
        x = _P - x
    return x


_BY = 4 * pow(5, _P - 2, _P) % _P
_BX = _recover_x(_BY, 0)
_B = (_BX, _BY, 1, _BX * _BY % _P)  # extended coordinates (X, Y, Z, T), x = X/Z, y = Y/Z, xy = T/Z
_IDENTITY = (0, 1, 1, 0)


def _pt_add(p, q):
    """RFC 8032 section 5.1.4 addition (complete for edwards25519)."""
    a = (p[1] - p[0]) * (q[1] - q[0]) % _P
    b = (p[1] + p[0]) * (q[1] + q[0]) % _P
    c = 2 * p[3] * q[3] * _D % _P
    d = 2 * p[2] * q[2] % _P
    e, f, g, h = b - a, d - c, d + c, b + a
    return (e * f % _P, g * h % _P, f * g % _P, e * h % _P)


def _pt_double(p):
    a = p[0] * p[0] % _P
    b = p[1] * p[1] % _P
    c = 2 * p[2] * p[2] % _P
    h = a + b
    e = h - (p[0] + p[1]) * (p[0] + p[1])
    g = a - b
    f = c + g
    return (e * f % _P, g * h % _P, f * g % _P, e * h % _P)


def _pt_neg(p):
    return ((_P - p[0]) % _P, p[1], p[2], (_P - p[3]) % _P)


def _double_scalar_mul(s, p, t, q):
    """[s]p + [t]q with one shared doubling chain (Straus/Shamir)."""
    pq = _pt_add(p, q)
    r = _IDENTITY
    for i in range(max(s.bit_length(), t.bit_length()) - 1, -1, -1):
        r = _pt_double(r)
        bs, bt = (s >> i) & 1, (t >> i) & 1
        if bs and bt:
            r = _pt_add(r, pq)
        elif bs:
            r = _pt_add(r, p)
        elif bt:
            r = _pt_add(r, q)
    return r


def _pt_encode(p):
    zi = pow(p[2], _P - 2, _P)
    x, y = p[0] * zi % _P, p[1] * zi % _P
    return (y | ((x & 1) << 255)).to_bytes(32, "little")


def _pt_decode(s):
    if len(s) != 32:
        return None
    y = int.from_bytes(s, "little")
    sign = y >> 255
    y &= (1 << 255) - 1
    x = _recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, x * y % _P)


def ed25519_verify_pure(public_key, message, signature):
    """RFC 8032 Ed25519 verification (cofactorless: encode([S]B - [k]A) == R, as OpenSSL does)."""
    if len(public_key) != 32 or len(signature) != 64:
        return False
    a = _pt_decode(public_key)
    if a is None:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _L:
        return False
    k = int.from_bytes(hashlib.sha512(signature[:32] + public_key + message).digest(), "little") % _L
    return _pt_encode(_double_scalar_mul(s, _B, k, _pt_neg(a))) == signature[:32]


def _cryptography_verifier():
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except Exception:  # noqa: BLE001 - any import problem means "not available"
        return None

    def _verify(public_key, message, signature):
        if len(signature) != 64:
            return False
        try:
            Ed25519PublicKey.from_public_bytes(bytes(public_key)).verify(bytes(signature), bytes(message))
            return True
        except (InvalidSignature, ValueError):
            return False

    return _verify


def get_verifier(force_pure=False):
    """(verify_function, backend_name)."""
    if not force_pure:
        fn = _cryptography_verifier()
        if fn is not None:
            return fn, "cryptography"
    return ed25519_verify_pure, "pure-python (RFC 8032)"


# ------------------------------------------------------------------------------ keys, JSON

_SPKI_PREFIX = bytes.fromhex("302a300506032b6570032100")


def load_public_key_pem(text):
    """Raw 32-byte Ed25519 public key from a PEM 'PUBLIC KEY' block (SubjectPublicKeyInfo)."""
    if "PRIVATE KEY" in text:
        raise ValueError("this is a PRIVATE key; supply the public key")
    m = re.search(r"-----BEGIN PUBLIC KEY-----(.*?)-----END PUBLIC KEY-----", text, re.DOTALL)
    if not m:
        raise ValueError("no 'PUBLIC KEY' PEM block found")
    der = base64.b64decode("".join(m.group(1).split()), validate=True)
    if len(der) != 44 or der[:12] != _SPKI_PREFIX:
        raise ValueError("not an Ed25519 public key (unexpected SubjectPublicKeyInfo)")
    return der[12:]


def key_id(raw_public_key):
    return hashlib.sha256(raw_public_key).hexdigest()[:16]


class CanonicalError(ValueError):
    pass


def _check_canonical(obj, depth=0):
    if depth > 64:
        raise CanonicalError("structure too deep")
    if obj is None or isinstance(obj, (bool, str)):
        return
    if isinstance(obj, int):
        if abs(obj) > 2 ** 53 - 1:
            raise CanonicalError("integer outside interoperable range")
        return
    if isinstance(obj, float):
        raise CanonicalError("floating-point number in a signed payload")
    if isinstance(obj, list):
        for v in obj:
            _check_canonical(v, depth + 1)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise CanonicalError("object keys must be strings")
            _check_canonical(v, depth + 1)
        return
    raise CanonicalError("unsupported JSON type %s" % type(obj).__name__)


def _dumps(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def canonical(obj):
    """Canonical bytes; rejects floats and other non-canonical content."""
    _check_canonical(obj)
    return _dumps(obj)


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def _pairs_no_dup(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("duplicate key %r" % k)
        out[k] = v
    return out


def _bad_constant(name):
    raise ValueError("non-standard JSON constant %s" % name)


def parse_json(text):
    """Strict JSON: duplicate keys, NaN/Infinity and excessive nesting raise ValueError."""
    try:
        return json.loads(text, object_pairs_hook=_pairs_no_dup, parse_constant=_bad_constant)
    except RecursionError:
        raise ValueError("JSON nesting too deep") from None


class LineError:
    """Placeholder for a JSONL line that is not valid JSON (reported as a structural failure)."""

    def __init__(self, line, error):
        self.line = line
        self.error = error


def parse_jsonl(text):
    """List of parsed objects; an unparseable line becomes a LineError. Splits on newline characters only."""
    if text.startswith("\ufeff"):
        text = text[1:]
    out = []
    for n, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            out.append(parse_json(line))
        except ValueError as e:
            out.append(LineError(n, str(e)))
    return out


def load_approved(obj):
    """{sha256: info} from the exported approved_models.json (or a bare mapping / list of digests)."""
    if isinstance(obj, dict) and isinstance(obj.get("models"), (dict, list)):
        obj = obj["models"]
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            info = v if isinstance(v, dict) else {}
            d = str(k).lower()
            if not _HEX64.fullmatch(d) and isinstance(info.get("sha256"), str):
                d = info["sha256"].lower()
            if _HEX64.fullmatch(d):
                out[d] = info
    elif isinstance(obj, list):
        for v in obj:
            if isinstance(v, str) and _HEX64.fullmatch(v.lower()):
                out[v.lower()] = {}
            elif isinstance(v, dict) and isinstance(v.get("sha256"), str) and _HEX64.fullmatch(v["sha256"].lower()):
                out[v["sha256"].lower()] = v
    return out


# ------------------------------------------------------------------------------ record checks

GENESIS = "0" * 64
RECORD_SCHEMA = "cvia.inference-record/v1"
CHECKPOINT_SCHEMA = "cvia.checkpoint/v1"
PRIORITY = ["schema", "replay", "key", "output_digest", "config_digest", "model_approved", "input_digest",
            "reexecution", "signature", "record_hash", "chain_link", "sequence", "checkpoint"]

# Always used with .fullmatch(): "$" would also accept a trailing newline and "\d" any Unicode digit.
_HEX64 = re.compile(r"[0-9a-f]{64}")
_HEX32 = re.compile(r"[0-9a-f]{32}")
_HEX16 = re.compile(r"[0-9a-f]{16}")
_UUID4 = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")
_TS = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}Z")
_DEC = re.compile(r"-?[0-9]+\.[0-9]+")


def _short(h, n=12):
    h = str(h)
    return h[:n] + "..." if len(h) > n else h


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool) and abs(v) <= 2 ** 53 - 1


def structure_error(env):
    """First structural problem of an envelope, or None.

    Every payload leaf is type-checked (strings, bounded integers, exact key sets); config.params, the only
    free-form part, goes through the float-free canonical check. A payload that passes is canonical JSON.
    """
    if isinstance(env, LineError):
        return "line %d is not valid JSON (%s)" % (env.line, env.error)
    if not isinstance(env, dict):
        return "record is not a JSON object"
    if set(env) != {"payload", "record_hash", "signature", "alg"}:
        return "envelope must have exactly payload, record_hash, signature, alg"
    if env["alg"] != "Ed25519":
        return "unsupported signature algorithm %r" % (env["alg"],)
    if not isinstance(env["record_hash"], str) or not _HEX64.fullmatch(env["record_hash"]):
        return "record_hash must be 64 lowercase hex characters"
    if not isinstance(env["signature"], str):
        return "signature must be a base64 string"
    p = env["payload"]
    if not isinstance(p, dict):
        return "payload must be an object"
    need = {"schema", "log_id", "sequence", "run_id", "nonce", "timestamp", "input", "model", "config", "output",
            "prev_record_hash", "key_id"}
    if set(p) != need:
        return "payload fields wrong"
    if p["schema"] != RECORD_SCHEMA:
        return "payload schema %r is not %s" % (p["schema"], RECORD_SCHEMA)
    checks = [
        (isinstance(p["log_id"], str) and p["log_id"] != "", "log_id must be a non-empty string"),
        (_is_int(p["sequence"]) and p["sequence"] >= 0, "sequence must be a non-negative integer"),
        (isinstance(p["run_id"], str) and _UUID4.fullmatch(p["run_id"]), "run_id must be a lowercase UUID4"),
        (isinstance(p["nonce"], str) and _HEX32.fullmatch(p["nonce"]), "nonce must be 32 lowercase hex characters"),
        (isinstance(p["timestamp"], str) and _TS.fullmatch(p["timestamp"]),
         "timestamp must be RFC 3339 UTC with microseconds"),
        (isinstance(p["prev_record_hash"], str) and _HEX64.fullmatch(p["prev_record_hash"]),
         "prev_record_hash must be 64 hex"),
        (isinstance(p["key_id"], str) and _HEX16.fullmatch(p["key_id"]), "key_id must be 16 hex"),
    ]
    for ok, msg in checks:
        if not ok:
            return msg
    inp = p["input"]
    if not isinstance(inp, dict) or not {"sha256", "width", "height", "source"} <= set(inp) or not set(inp) <= {
            "sha256", "width", "height", "source", "digest_kind", "pixels_sha256"}:
        return "input fields wrong"
    if not (isinstance(inp["sha256"], str) and _HEX64.fullmatch(inp["sha256"])):
        return "input.sha256 must be 64 hex"
    if "pixels_sha256" in inp and not (isinstance(inp["pixels_sha256"], str)
                                       and _HEX64.fullmatch(inp["pixels_sha256"])):
        return "input.pixels_sha256 must be 64 hex"
    if "digest_kind" in inp and inp["digest_kind"] not in ("file_bytes", "decoded_pixels"):
        return "input.digest_kind invalid"
    if not (_is_int(inp["width"]) and _is_int(inp["height"]) and inp["width"] > 0 and inp["height"] > 0):
        return "input.width/height must be positive integers"
    if not isinstance(inp["source"], str):
        return "input.source must be a string"
    m = p["model"]
    if not isinstance(m, dict) or set(m) != {"model_id", "name", "sha256", "format"}:
        return "model fields wrong"
    if not all(isinstance(v, str) for v in m.values()) or not _HEX64.fullmatch(m["sha256"]):
        return "model fields must be strings and model.sha256 64 hex"
    c = p["config"]
    if not isinstance(c, dict) or set(c) != {"sha256", "params"} or not isinstance(c["params"], dict):
        return "config fields wrong"
    if not (isinstance(c["sha256"], str) and _HEX64.fullmatch(c["sha256"])):
        return "config.sha256 must be 64 hex"
    try:
        _check_canonical(c["params"])
    except CanonicalError as e:
        return "config.params is not float-free canonical JSON (%s)" % e
    o = p["output"]
    if not isinstance(o, dict) or set(o) != {"sha256", "detections"} or not isinstance(o["detections"], list):
        return "output fields wrong"
    if not (isinstance(o["sha256"], str) and _HEX64.fullmatch(o["sha256"])):
        return "output.sha256 must be 64 hex"
    for i, d in enumerate(o["detections"]):
        if not isinstance(d, dict) or set(d) != {"label", "score", "bbox"}:
            return "output.detections[%d] must have exactly label, score, bbox" % i
        if not (isinstance(d["label"], str) and isinstance(d["score"], str) and _DEC.fullmatch(d["score"])):
            return "output.detections[%d] label/score malformed" % i
        if not (isinstance(d["bbox"], list) and len(d["bbox"]) == 4
                and all(isinstance(v, str) and _DEC.fullmatch(v) for v in d["bbox"])):
            return "output.detections[%d].bbox malformed" % i
    return None


def parse_envelope(env):
    """(error, canonical payload bytes): exactly one is None. Text that cannot be UTF-8 encoded (an unpaired
    UTF-16 surrogate) cannot have been signed and is reported as a structural failure."""
    err = structure_error(env)
    if err is not None:
        return err, None
    try:
        return None, _dumps(env["payload"])
    except UnicodeEncodeError:
        return "payload contains a string that is not valid Unicode (unpaired UTF-16 surrogate)", None


def reference_log_id(log_ids, preferred=None):
    """The log being verified: `preferred` (a valid checkpoint's log id) if some record carries it, otherwise
    the most frequent log id, ties broken by first appearance."""
    if not log_ids:
        return None
    if isinstance(preferred, str) and preferred in log_ids:
        return preferred
    counts = {}
    for lid in log_ids:
        counts[lid] = counts.get(lid, 0) + 1
    top = max(counts.values())
    for lid in log_ids:
        if counts[lid] == top:
            return lid
    return None


def _missing_between(present_sorted, lo, hi):
    """Number of integers in [lo, hi) absent from the sorted list present_sorted."""
    if hi <= lo:
        return 0
    return (hi - lo) - (bisect.bisect_left(present_sorted, hi) - bisect.bisect_left(present_sorted, lo))


def _checkpoint_payload(cp, public_key_raw, kid, verify_fn):
    """(payload, error) for a checkpoint envelope."""
    need = {"schema", "log_id", "sequence", "head_hash", "n_records", "timestamp", "key_id"}
    if not (isinstance(cp, dict) and set(cp) == {"payload", "signature", "alg"}
            and isinstance(cp["payload"], dict) and set(cp["payload"]) == need
            and cp["payload"]["schema"] == CHECKPOINT_SCHEMA and cp["alg"] == "Ed25519"
            and isinstance(cp["signature"], str)):
        return None, "checkpoint malformed"
    cpp = cp["payload"]
    if not (_is_int(cpp["sequence"]) and _is_int(cpp["n_records"]) and cpp["n_records"] >= 0
            and cpp["sequence"] == cpp["n_records"] - 1
            and isinstance(cpp["head_hash"], str) and _HEX64.fullmatch(cpp["head_hash"])
            and all(isinstance(cpp[k], str) for k in ("log_id", "timestamp", "key_id"))):
        return None, "checkpoint malformed"
    try:
        csig = base64.b64decode(cp["signature"], validate=True)
        cdata = canonical(cpp)
    except (binascii.Error, ValueError):  # includes UnicodeEncodeError
        return None, "checkpoint malformed"
    if cpp["key_id"] != kid or len(csig) != 64 or not verify_fn(public_key_raw, cdata, csig):
        return None, "checkpoint signature invalid: altered or not signed by the supplied key"
    return cpp, None


def verify_chain(envelopes, public_key_raw, approved=None, checkpoint=None, force_pure=False):
    """Verify a list of envelopes. Returns a JSON-serialisable result dictionary."""
    verify_fn, backend = get_verifier(force_pure)
    kid = key_id(public_key_raw)
    recs = []
    for i, env in enumerate(envelopes):
        r = {"index": i, "line": i + 1, "sequence": None, "valid": False, "record_hash": None,
             "failures": [], "_p": None, "_sig": None, "_kmis": False}
        recs.append(r)

        def fail(check, reason, _r=r):
            _r["failures"].append({"check": check, "reason": reason})

        err, data = parse_envelope(env)
        if err:
            fail("schema", "malformed record: " + err)
            continue
        p = env["payload"]
        r["_p"] = p
        r["sequence"] = p["sequence"]
        h = sha256_hex(data)
        r["record_hash"] = h
        mismatch = p["key_id"] != kid
        r["_kmis"] = mismatch
        if mismatch:
            fail("key", "signed by a different key: record key_id %s is not the verification key %s"
                 % (p["key_id"], kid))
        try:
            sig = base64.b64decode(env["signature"], validate=True)
        except (binascii.Error, ValueError):
            sig = b""
        if len(sig) != 64:
            r["_sig"] = False
            fail("signature", "signature malformed: Ed25519 needs 64 bytes of base64")
        else:
            r["_sig"] = bool(verify_fn(public_key_raw, data, sig))
            if not r["_sig"]:
                fail("signature", "signature invalid: does not verify under the supplied public key %s" % kid
                     if mismatch else "signature invalid: record content changed after signing")
        if env["record_hash"] != h:
            fail("record_hash", "record_hash field does not match the payload (envelope %s, payload %s)"
                 % (_short(env["record_hash"]), _short(h)))
        now = sha256_hex(_dumps(p["output"]["detections"]))
        if now != p["output"]["sha256"]:
            fail("output_digest", ("output digest inconsistent inside a validly signed record" if r["_sig"] else
                                   "output altered after signing") + ": detections hash to %s, signed digest %s"
                 % (_short(now), _short(p["output"]["sha256"])))
        now = sha256_hex(_dumps(p["config"]["params"]))
        if now != p["config"]["sha256"]:
            fail("config_digest", ("config digest inconsistent inside a validly signed record" if r["_sig"] else
                                   "config altered after signing") + ": parameters hash to %s, signed digest %s"
                 % (_short(now), _short(p["config"]["sha256"])))
        if approved is not None and p["model"]["sha256"] not in approved:
            fail("model_approved", "model digest not approved: %s is not in the approved-model registry "
                 "(possible model substitution)" % _short(p["model"]["sha256"]))

    parsed = [r for r in recs if r["_p"] is not None]
    cpp, cp_err = (None, None)
    if checkpoint is not None:
        cpp, cp_err = _checkpoint_payload(checkpoint, public_key_raw, kid, verify_fn)
    ref_log = reference_log_id([r["_p"]["log_id"] for r in parsed], cpp["log_id"] if cpp is not None else None)
    own = [r for r in parsed if r["_p"]["log_id"] == ref_log]
    by_hash = {}
    for r in parsed:
        by_hash.setdefault(r["record_hash"], []).append(r["index"])
    seen_hash, seen_run, seen_nonce, seen_seq = {}, {}, {}, {}
    present_seqs = sorted({r["sequence"] for r in own})
    prev = None
    running = -1
    for r in recs:
        p = r["_p"]
        if p is None:
            prev = r
            running += 1
            continue

        def fail(check, reason, _r=r):
            _r["failures"].append({"check": check, "reason": reason})

        seq, actual = p["sequence"], p["prev_record_hash"]
        foreign = p["log_id"] != ref_log
        if foreign:
            fail("chain_link", "record belongs to log %r, not %r (spliced from another log)" % (p["log_id"], ref_log))
        else:
            plabel = ("#%s" % prev["sequence"]) if prev is not None and prev["_p"] is not None else None
            if prev is None:
                if actual != GENESIS:
                    fail("chain_link", "broken chain: the first record does not start from genesis (head truncated "
                         "or spliced)")
            elif prev["_p"] is None:
                fail("chain_link", "chain link cannot be confirmed: the preceding record (line %d) is malformed"
                     % prev["line"])
            elif actual != prev["record_hash"]:
                if prev["_sig"] is False and not prev["_kmis"]:
                    fail("chain_link", "chain link broken by alteration of record %s (it was modified after "
                         "sealing)" % plabel)
                else:
                    others = [j for j in by_hash.get(actual, []) if j != r["index"]]
                    if others:
                        fail("chain_link", "broken chain: prev_record_hash points to record #%s, not to the "
                             "preceding record %s (reordered, inserted or replayed)"
                             % (recs[others[0]]["sequence"], plabel))
                    elif seq > prev["sequence"] + 1:
                        fail("chain_link", "broken chain: %d record(s) between sequence %d and %d are missing "
                             "(record deleted)" % (seq - prev["sequence"] - 1, prev["sequence"], seq))
                    else:
                        fail("chain_link", "broken chain: prev_record_hash does not match the hash of record %s "
                             "(record deleted, inserted or reordered)" % plabel)
            expected = 0 if prev is None else ((prev["sequence"] + 1) if prev["_p"] is not None else running + 1)
            if seq > expected:
                missing = seq if prev is None else _missing_between(present_seqs, expected, seq)
                fail("sequence", ("sequence gap: expected %d, found %d (%d record(s) missing)"
                                  % (expected, seq, missing)) if missing else
                     ("out of order: expected %d, found %d (reordered)" % (expected, seq)))
            elif seq < expected:
                fail("sequence", ("duplicate sequence %d (replayed, forked or spliced)" % seq) if seq in seen_seq
                     else ("out of order: sequence %d appears after %d (reordered)" % (seq, expected - 1)))
        h = r["record_hash"]
        if h in seen_hash:
            fail("replay", "replayed record: run_id/nonce already seen at sequence %s (byte-identical copy)"
                 % seen_hash[h]["sequence"])
        elif p["run_id"] in seen_run:
            fail("replay", "replayed record: run_id already seen at sequence %s" % seen_run[p["run_id"]]["sequence"])
        elif p["nonce"] in seen_nonce:
            fail("replay", "replayed record: nonce already seen at sequence %s" % seen_nonce[p["nonce"]]["sequence"])
        seen_hash.setdefault(h, r)
        seen_run.setdefault(p["run_id"], r)
        seen_nonce.setdefault(p["nonce"], r)
        if not foreign:
            seen_seq.setdefault(seq, r)
            prev = r
            running = seq

    errors = []
    cp_out = None
    if checkpoint is not None:
        cp_out = {"status": "fail"}
        if cpp is None:
            errors.append(cp_err)
        else:
            cp_out.update({k: cpp[k] for k in ("log_id", "sequence", "n_records", "head_hash", "timestamp")})
            cseq, chead = cpp["sequence"], cpp["head_hash"]
            max_seq = max([r["sequence"] for r in own] or [-1])
            at = [r for r in own if r["sequence"] == cseq]
            if ref_log is not None and cpp["log_id"] != ref_log:
                errors.append("checkpoint is for log %r, not %r" % (cpp["log_id"], ref_log))
            elif cpp["n_records"] == 0:
                cp_out["status"] = "pass"
            elif not at and max_seq < cseq:
                errors.append("tail truncation: the signed checkpoint covers records up to sequence %d, but the "
                              "chain ends at sequence %d (%d newest record(s) missing)"
                              % (cseq, max_seq, cseq - max_seq))
            elif not any(r["record_hash"] == chead for r in at):
                msg = ("checkpoint head mismatch: record #%d does not hash to the signed checkpoint head %s "
                       "(log rewritten after the checkpoint)" % (cseq, _short(chead)))
                errors.append(msg)
                if at:
                    at[0]["failures"].append({"check": "checkpoint", "reason": msg})
            else:
                cp_out["status"] = "pass"
        if errors:
            cp_out["detail"] = errors[-1]

    rank = {c: i for i, c in enumerate(PRIORITY)}
    for r in recs:
        r["failures"].sort(key=lambda f: rank[f["check"]])
        r["valid"] = not r["failures"] and r["_sig"] is True
    out_records = [{k: v for k, v in r.items() if not k.startswith("_")} for r in recs]
    n_valid = sum(1 for r in recs if r["valid"])
    if not recs:
        errors.append("no records supplied")
    return {
        "tool": "cvia-standalone-verify",
        "backend": backend,
        "key_id": kid,
        "valid": bool(recs) and n_valid == len(recs) and not errors,
        "n_records": len(recs),
        "n_valid": n_valid,
        "head_hash": recs[-1]["record_hash"] if recs else None,
        "approved_registry": approved is not None,
        "checkpoint": cp_out,
        "errors": errors,
        "records": out_records,
    }


# ------------------------------------------------------------------------------ CLI


def _read_text(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        return f.read()


def _print_report(res, records_path, fingerprint):
    w = sys.stdout.write
    w("CVIA inference-record verification\n")
    w("  records     : %d  (%s)\n" % (res["n_records"], records_path))
    w("  public key  : key_id %s  sha256 %s\n" % (res["key_id"], fingerprint))
    w("  Ed25519     : %s\n" % res["backend"])
    w("  registry    : %s\n" % ("supplied" if res["approved_registry"]
                                  else "not supplied (model approval not checked)"))
    cp = res["checkpoint"]
    w("  checkpoint  : %s\n" % ("not supplied (deletion of the newest records is not detectable)" if cp is None
                                 else cp["status"]))
    w("\n")
    for r in res["records"]:
        label = ("#%d" % r["sequence"]) if r["sequence"] is not None else ("line %d" % r["line"])
        if r["valid"]:
            w("  %-8s OK\n" % label)
            continue
        fails = r["failures"] or [{"check": "signature", "reason": "not verified"}]
        w("  %-8s FAIL  %s\n" % (label, fails[0]["reason"]))
        for f in fails[1:]:
            w("  %-8s       also: %s\n" % ("", f["reason"]))
    for e in res["errors"]:
        w("  CHAIN    FAIL  %s\n" % e)
    w("\n")
    if res["valid"]:
        w("RESULT: VALID - all %d record(s) verified; chain head %s\n" % (res["n_records"], res["head_hash"]))
    else:
        w("RESULT: INVALID - %d of %d record(s) failed%s\n"
          % (res["n_records"] - res["n_valid"], res["n_records"], "; chain errors present" if res["errors"] else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Verify a CVIA signed inference-record log (Ed25519, hash chain).")
    ap.add_argument("records", help="records.jsonl (one signed envelope per line)")
    ap.add_argument("--pubkey", required=True, help="Ed25519 public key (PEM)")
    ap.add_argument("--approved", help="approved_models.json (approved model digests)")
    ap.add_argument("--checkpoint", help="checkpoint.json (signed log head; detects tail truncation)")
    ap.add_argument("--json", action="store_true", help="print the machine-readable result as JSON")
    ap.add_argument("--pure-python", action="store_true", help="use the embedded RFC 8032 verifier")
    args = ap.parse_args(argv)
    # Record fields are untrusted text: never let a console that cannot encode them abort the report.
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        try:
            reconfigure(errors="backslashreplace")
        except (ValueError, OSError):
            pass
    try:
        raw = load_public_key_pem(_read_text(args.pubkey))
        envelopes = parse_jsonl(_read_text(args.records))
        approved = load_approved(parse_json(_read_text(args.approved))) if args.approved else None
        checkpoint = parse_json(_read_text(args.checkpoint)) if args.checkpoint else None
    except (OSError, ValueError, UnicodeDecodeError) as e:
        sys.stderr.write("error: %s\n" % e)
        return 2
    res = verify_chain(envelopes, raw, approved, checkpoint, force_pure=args.pure_python)
    if args.json:
        res["public_key_sha256"] = sha256_hex(raw)
        sys.stdout.write(json.dumps(res, indent=2, sort_keys=True) + "\n")
    else:
        _print_report(res, args.records, sha256_hex(raw))
    return 0 if res["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
