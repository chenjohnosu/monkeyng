"""The HTTPS certificate: private key, request for the certificate authority, and installing the answer.

Everything is in certs/, which is never committed. Caddy serves every certificate in certs/live/, where
each .pem file holds a certificate chain and its private key.
"""

from __future__ import annotations

import os
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

FOLDER = Path(__file__).resolve().parent.parent / "certs"
KEY, REQUEST, SERVER = "server.key", "server.csr", "live/server.pem"
_PEM = re.compile(r"-----BEGIN CERTIFICATE-----.+?-----END CERTIFICATE-----", re.DOTALL)
_NAME = re.compile(r"(?=.{4,253}$)([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}")


class CertificateError(Exception):
    """The certificate cannot be used; the message is for the administrator."""


def _openssl(*arguments: str, text: str | None = None) -> str:
    done = subprocess.run(["openssl", *arguments], input=text, capture_output=True, text=True, check=False)
    if done.returncode:
        raise CertificateError(f"openssl {arguments[0]} failed: {done.stderr.strip()[-400:]}")
    return done.stdout


def _save(path: Path, content: str) -> None:
    """Write a file that only its owner can read, replacing the old one in one step."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    new = path.with_name(path.name + ".new")
    new.unlink(missing_ok=True)
    with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
        file.write(content)
    if os.geteuid() == 0:  # under sudo, keep the files with the owner of the project
        owner = FOLDER.parent.stat()
        for item in (new, path.parent):
            os.chown(item, owner.st_uid, owner.st_gid)
    new.replace(path)


def create_request(names: list[str], subject: str = "", folder: Path = FOLDER) -> Path:
    """Make a key (once) and a signing request; serve a temporary certificate until the real one comes."""
    names = [name.lower() for name in names]
    if bad := [name for name in names if not _NAME.fullmatch(name)]:
        raise CertificateError(f"Not a full computer name: {', '.join(bad)}")
    key = folder / KEY
    if not key.exists():
        _save(key, _openssl("genpkey", "-algorithm", "RSA", "-pkeyopt", "rsa_keygen_bits:3072"))
    about = ["-key", str(key), "-subj", f"{subject}/CN={names[0]}", "-addext",
             "subjectAltName=" + ",".join(f"DNS:{name}" for name in names)]
    _save(folder / REQUEST, _openssl("req", "-new", "-sha256", *about))
    if not (folder / SERVER).exists():
        temporary = _openssl("req", "-x509", "-sha256", "-days", "90", *about,
                             "-addext", "extendedKeyUsage=serverAuth")
        _save(folder / SERVER, temporary + key.read_text())
    return folder / REQUEST


def install(file: Path, folder: Path = FOLDER) -> None:
    """Install the certificate (with its chain, PEM) that the authority made from our request."""
    key = folder / KEY
    if not key.exists():
        raise CertificateError("There is no private key here. Make a request first.")
    chain = _PEM.findall(file.read_text(encoding="ascii", errors="replace"))
    if not chain:
        raise CertificateError("This file has no certificate in text (PEM) form. Ask for PEM or Base64.")
    ours = _openssl("pkey", "-in", str(key), "-pubout")
    # Authorities send the certificates in any order; the server's own has to come first.
    chain.sort(key=lambda item: _openssl("x509", "-noout", "-pubkey", text=item) != ours)
    if _openssl("x509", "-noout", "-pubkey", text=chain[0]) != ours:
        raise CertificateError("This certificate does not belong to the key on this PC. Nothing was changed.")
    if expires(chain[0]) <= datetime.now(UTC):
        raise CertificateError("This certificate has expired. Nothing was changed.")
    _save(folder / SERVER, "\n".join(chain) + "\n" + key.read_text())


def expires(certificate: str) -> datetime:
    """Return when a certificate ends."""
    line = _openssl("x509", "-noout", "-enddate", text=certificate).strip().removeprefix("notAfter=")
    return datetime.strptime(line, "%b %d %H:%M:%S %Y GMT").replace(tzinfo=UTC)


def status(folder: Path = FOLDER) -> tuple[str, int]:
    """Describe the installed certificate; return the text and the days left."""
    file = folder / SERVER
    if not file.exists():
        raise CertificateError("There is no certificate yet. Make a request first.")
    certificate = _PEM.findall(file.read_text())[0]
    issuer = _openssl("x509", "-noout", "-issuer", text=certificate).strip().removeprefix("issuer=").strip()
    own = issuer == _openssl("x509", "-noout", "-subject", text=certificate).strip().removeprefix("subject=").strip()
    end = expires(certificate)
    kind = "temporary, browsers will warn" if own else f"issued by {issuer}"
    return f"{kind}; valid until {end:%Y-%m-%d}", (end - datetime.now(UTC)).days
