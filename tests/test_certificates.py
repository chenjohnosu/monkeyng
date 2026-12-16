"""The HTTPS certificate: private key kept safe, and only a matching certificate is installed."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from scripts import certificates as certs

PC = "pc1.example.edu"


def _openssl(*arguments: str) -> str:
    return subprocess.run(["openssl", *arguments], capture_output=True, text=True, check=True).stdout


def _authority(folder: Path, request: Path) -> tuple[str, str]:
    """Return (certificate for the request, the authority's own certificate)."""
    ca, key = folder / "ca.pem", folder / "ca.key"
    _openssl("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-subj", "/CN=Test CA", "-days", "30",
             "-keyout", str(key), "-out", str(ca))
    signed = _openssl("x509", "-req", "-in", str(request), "-CA", str(ca), "-CAkey", str(key), "-days", "20",
                      "-copy_extensions", "copy")
    return signed, ca.read_text()


def test_the_request_names_the_pc_and_a_temporary_certificate_is_served(tmp_path: Path) -> None:
    request = certs.create_request([PC.upper()], "/O=Example", tmp_path)
    text = _openssl("req", "-in", str(request), "-noout", "-text", "-verify")
    assert f"DNS:{PC}" in text and "PRIVATE" not in request.read_text()
    assert "temporary" in certs.status(tmp_path)[0]
    for name in (certs.KEY, certs.SERVER):
        assert (tmp_path / name).stat().st_mode & 0o077 == 0
    key = (tmp_path / certs.KEY).read_text()
    certs.create_request([PC], folder=tmp_path)
    assert (tmp_path / certs.KEY).read_text() == key, "a request in progress stays valid"


def test_a_matching_certificate_is_installed_server_first(tmp_path: Path) -> None:
    signed, ca = _authority(tmp_path, certs.create_request([PC], folder=tmp_path))
    answer = tmp_path / "answer.pem"
    answer.write_text(ca + signed)
    certs.install(answer, tmp_path)
    live = (tmp_path / certs.SERVER).read_text()
    assert live.startswith(signed.strip()) and ca.strip() in live and "PRIVATE KEY" in live
    text, days = certs.status(tmp_path)
    assert "Test CA" in text and 18 <= days <= 20


def test_a_foreign_or_unreadable_certificate_changes_nothing(tmp_path: Path) -> None:
    certs.create_request([PC], folder=tmp_path)
    before = (tmp_path / certs.SERVER).read_text()
    other = tmp_path / "other"
    foreign, _ = _authority(tmp_path, certs.create_request([PC], folder=other))
    answer = tmp_path / "answer.pem"
    for content, message in ((foreign, "does not belong"), ("\x00binary", "PEM")):
        answer.write_text(content)
        with pytest.raises(certs.CertificateError, match=message):
            certs.install(answer, tmp_path)
    assert (tmp_path / certs.SERVER).read_text() == before


@pytest.mark.parametrize("name", ["pc1", "pc1.example.edu,DNS:evil.test", "-x.example.edu", "/CN=x"])
def test_odd_names_are_refused(name: str, tmp_path: Path) -> None:
    with pytest.raises(certs.CertificateError, match="full computer name"):
        certs.create_request([name], folder=tmp_path)
