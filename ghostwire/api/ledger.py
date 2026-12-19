"""Tamper-evident hash-chained ledger with Ed25519 signatures.

Each block hashes ``index, tx_hash, decision, model_version, model_sha256,
timestamp, prev_hash`` with SHA-256. The block hash is signed with an Ed25519
private key. ``verify_chain`` recomputes every hash, checks the chain link and
verifies every signature; it reports the first block that fails.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from sqlalchemy import select
from sqlalchemy.orm import Session

from ghostwire.api.db import LedgerBlock

GENESIS_HASH = "0" * 64
HASH_FIELDS: tuple[str, ...] = (
    "index",
    "tx_hash",
    "decision",
    "model_version",
    "model_sha256",
    "timestamp",
    "prev_hash",
)


class LedgerError(RuntimeError):
    """Raised when the ledger cannot be read or written."""


class LedgerSigner:
    """Loads (or creates once) the Ed25519 key used to sign blocks."""

    def __init__(self, private_key: Ed25519PrivateKey, path: Path | None = None) -> None:
        self.private_key = private_key
        self.public_key: Ed25519PublicKey = private_key.public_key()
        self.path = path
        self._lock = threading.Lock()

    @classmethod
    def load_or_create(cls, path: str | Path) -> LedgerSigner:
        """Read a PEM private key, generating and persisting one on first use."""
        target = Path(path)
        if target.exists():
            data = target.read_bytes()
            key = serialization.load_pem_private_key(data, password=None)
            if not isinstance(key, Ed25519PrivateKey):
                raise LedgerError(f"{target} is not an Ed25519 private key")
            return cls(key, target)
        target.parent.mkdir(parents=True, exist_ok=True)
        key = Ed25519PrivateKey.generate()
        pem = key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
        target.write_bytes(pem)
        with contextlib.suppress(OSError):
            target.chmod(0o600)
        return cls(key, target)

    def public_key_hex(self) -> str:
        """Raw 32-byte public key as hex (shown in verification output)."""
        return self.public_key.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        ).hex()

    def sign(self, block_hash: str) -> str:
        """Sign a block hash and return the hex signature."""
        return self.private_key.sign(block_hash.encode("utf-8")).hex()

    def verify(self, block_hash: str, signature_hex: str) -> bool:
        """Verify a hex signature over a block hash."""
        try:
            self.public_key.verify(
                bytes.fromhex(signature_hex), block_hash.encode("utf-8")
            )
        except (InvalidSignature, ValueError):
            return False
        return True


def compute_block_hash(
    *,
    index: int,
    tx_hash: str,
    decision: str,
    model_version: str,
    model_sha256: str,
    timestamp: str,
    prev_hash: str,
) -> str:
    """Deterministic SHA-256 of the block contents."""
    payload = {
        "index": int(index),
        "tx_hash": tx_hash,
        "decision": decision,
        "model_version": model_version,
        "model_sha256": model_sha256,
        "timestamp": timestamp,
        "prev_hash": prev_hash,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def block_to_dict(block: LedgerBlock) -> dict[str, Any]:
    """Serialise a stored block."""
    return {
        "id": block.id,
        "index": block.index,
        "tx_hash": block.tx_hash,
        "decision": block.decision,
        "model_version": block.model_version,
        "model_sha256": block.model_sha256,
        "timestamp": block.timestamp,
        "prev_hash": block.prev_hash,
        "block_hash": block.block_hash,
        "signature": block.signature,
    }


def append_block(
    session: Session,
    signer: LedgerSigner,
    *,
    tx_hash: str,
    decision: str,
    model_version: str,
    model_sha256: str,
    timestamp: str | None = None,
) -> LedgerBlock:
    """Append the next signed block to the chain."""
    last = session.execute(
        select(LedgerBlock).order_by(LedgerBlock.index.desc()).limit(1)
    ).scalar_one_or_none()
    index = (last.index + 1) if last is not None else 1
    prev_hash = last.block_hash if last is not None else GENESIS_HASH
    moment = timestamp or datetime.now(UTC).isoformat(timespec="seconds")
    block_hash = compute_block_hash(
        index=index,
        tx_hash=tx_hash,
        decision=decision,
        model_version=model_version,
        model_sha256=model_sha256,
        timestamp=moment,
        prev_hash=prev_hash,
    )
    signature = signer.sign(block_hash)
    block = LedgerBlock(
        index=index,
        tx_hash=tx_hash,
        decision=decision,
        model_version=model_version,
        model_sha256=model_sha256,
        timestamp=moment,
        prev_hash=prev_hash,
        block_hash=block_hash,
        signature=signature,
    )
    session.add(block)
    session.flush()
    return block


def verify_chain(blocks: list[dict[str, Any]], signer: LedgerSigner) -> dict[str, Any]:
    """Recompute and verify every block; report the first broken block."""
    expected_prev = GENESIS_HASH
    expected_index = 1
    for block in blocks:
        details: dict[str, Any] = {
            "index": block.get("index"),
            "block_id": block.get("id"),
            "stored_block_hash": block.get("block_hash"),
        }
        if int(block.get("index", -1)) != expected_index:
            details["reason"] = (
                f"index mismatch: expected {expected_index}, found {block.get('index')}"
            )
            return {
                "valid": False,
                "blocks_checked": expected_index - 1,
                "blocks_total": len(blocks),
                "first_broken": details,
            }
        if block.get("prev_hash") != expected_prev:
            details["reason"] = "prev_hash does not match the previous block hash"
            details["expected_prev_hash"] = expected_prev
            return {
                "valid": False,
                "blocks_checked": expected_index - 1,
                "blocks_total": len(blocks),
                "first_broken": details,
            }
        recomputed = compute_block_hash(
            index=int(block["index"]),
            tx_hash=str(block["tx_hash"]),
            decision=str(block["decision"]),
            model_version=str(block["model_version"]),
            model_sha256=str(block["model_sha256"]),
            timestamp=str(block["timestamp"]),
            prev_hash=str(block["prev_hash"]),
        )
        if recomputed != block.get("block_hash"):
            details["reason"] = "block_hash does not match the block contents"
            details["recomputed_hash"] = recomputed
            return {
                "valid": False,
                "blocks_checked": expected_index - 1,
                "blocks_total": len(blocks),
                "first_broken": details,
            }
        if not signer.verify(recomputed, str(block.get("signature", ""))):
            details["reason"] = "Ed25519 signature verification failed"
            return {
                "valid": False,
                "blocks_checked": expected_index - 1,
                "blocks_total": len(blocks),
                "first_broken": details,
            }
        expected_prev = recomputed
        expected_index += 1
    return {
        "valid": True,
        "blocks_checked": len(blocks),
        "blocks_total": len(blocks),
        "first_broken": None,
        "head_hash": expected_prev if blocks else GENESIS_HASH,
        "public_key_hex": signer.public_key_hex(),
    }


def load_blocks(session: Session) -> list[dict[str, Any]]:
    """All blocks ordered by chain index."""
    rows = session.execute(select(LedgerBlock).order_by(LedgerBlock.index.asc())).scalars()
    return [block_to_dict(row) for row in rows]


def tamper_copy(
    blocks: list[dict[str, Any]], signer: LedgerSigner, block_index: int | None = None
) -> dict[str, Any]:
    """Tamper with one block on an in-memory copy and verify the copy.

    The stored chain is never modified: ``blocks`` is deep-copied first.
    """
    if not blocks:
        raise LedgerError("the ledger is empty; approve a transaction first")
    copy = [dict(block) for block in blocks]
    target = int(block_index) if block_index is not None else 1
    position = next((i for i, b in enumerate(copy) if int(b["index"]) == target), None)
    if position is None:
        raise LedgerError(f"no block with index {target}")
    original_decision = copy[position]["decision"]
    new_decision = "TAMPERED" if original_decision != "TAMPERED" else "APPROVE"
    copy[position]["decision"] = new_decision
    verification = verify_chain(copy, signer)
    return {
        "copied_chain": True,
        "tampered_index": target,
        "mutation": f"decision changed from {original_decision!r} to {new_decision!r}",
        "verification": verification,
        "stored_chain_modified": False,
    }
