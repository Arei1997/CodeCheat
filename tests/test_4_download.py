"""Part 4: download a file once, and check it is the right one.

fetch() downloads a file, compares its SHA-256 checksum (a fingerprint of its contents)
with the one we expect, and saves it. The next call reads the saved copy instead.

Why it matters: results are only repeatable if everyone uses exactly the same data. A
changed, damaged or half-saved file must cause an error, not slightly different results.

These tests work offline: the "server" is a temporary folder reached through a file:// URL.
"""
import hashlib
import importlib
import os
import socket

import pytest

# Two different files, so a fixed answer cannot pass.
FILES = [("one.jsonl.gz", b"first payload"), ("m_temp_0.0.zip", b"\x00\r\n\xff second")]


@pytest.fixture
def codecheat():
    """The module under test. Imported here so each test fails on its own if it is missing."""
    return importlib.import_module("codecheat_data")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a test tried to use the network")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


@pytest.fixture
def publish(codecheat, tmp_path):
    """Put a file on the pretend server and return the Source describing it."""
    def _publish(filename, raw, sha256=None):
        path = tmp_path / "server" / filename
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(raw)
        return codecheat.Source(url=path.as_uri(), sha256=sha256 or sha(raw), count=1)
    return _publish


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def files_under(folder):
    return {p for p in folder.rglob("*") if p.is_file()}


@pytest.mark.parametrize("filename, raw", FILES)
def test_first_fetch_creates_folder_saves_file_and_returns_bytes(codecheat, publish, tmp_path, filename, raw):
    data_dir = tmp_path / "data"
    assert codecheat.fetch(publish(filename, raw), data_dir) == raw
    assert files_under(data_dir) == {data_dir / filename}
    assert (data_dir / filename).read_bytes() == raw


@pytest.mark.parametrize("filename, raw", FILES)
def test_second_fetch_uses_the_saved_file(codecheat, publish, tmp_path, filename, raw):
    source = publish(filename, raw)
    codecheat.fetch(source, tmp_path / "data")
    (tmp_path / "server" / filename).unlink()       # a second download would now fail
    assert codecheat.fetch(source, tmp_path / "data") == raw


@pytest.mark.parametrize("filename, raw", FILES)
def test_download_with_wrong_checksum_is_rejected_and_leaves_nothing(codecheat, publish, tmp_path, filename, raw):
    expected = sha(b"something else")
    source = publish(filename, raw, sha256=expected)
    before = files_under(tmp_path)
    with pytest.raises(codecheat.ChecksumError) as error:
        codecheat.fetch(source, tmp_path / "data")
    for detail in (filename, expected, sha(raw)):
        assert detail in str(error.value)
    assert files_under(tmp_path) == before          # no final file and no temporary file


@pytest.mark.parametrize("filename, raw", FILES)
def test_corrupted_saved_file_is_reported_not_replaced(codecheat, publish, tmp_path, filename, raw):
    source = publish(filename, raw)                 # a good copy is available, but must not be used
    saved = tmp_path / "data" / filename
    saved.parent.mkdir()
    saved.write_bytes(b"corrupted")
    with pytest.raises(codecheat.ChecksumError) as error:
        codecheat.fetch(source, tmp_path / "data")
    for detail in (filename, sha(raw), sha(b"corrupted")):
        assert detail in str(error.value)
    assert saved.read_bytes() == b"corrupted"


# Saving under a temporary name and renaming at the end means a crash never leaves half a file.
@pytest.mark.parametrize("filename, raw", FILES)
def test_failed_final_rename_leaves_no_file_under_the_final_name(
        codecheat, publish, tmp_path, monkeypatch, filename, raw):
    def broken_replace(*args, **kwargs):
        raise OSError("disk trouble")
    monkeypatch.setattr(os, "replace", broken_replace)
    with pytest.raises(OSError, match="disk trouble"):
        codecheat.fetch(publish(filename, raw), tmp_path / "data")
    assert not (tmp_path / "data" / filename).exists()


# The website could delete a file one day. That must be a clear failure, not an empty file.
@pytest.mark.parametrize("filename, raw", FILES)
def test_file_missing_from_the_server_is_an_error_and_saves_nothing(codecheat, publish, tmp_path, filename, raw):
    source = publish(filename, raw)
    (tmp_path / "server" / filename).unlink()
    with pytest.raises(OSError):                    # Python's download errors are kinds of OSError
        codecheat.fetch(source, tmp_path / "data")
    assert files_under(tmp_path) == set()


@pytest.mark.parametrize("filename, raw", FILES)
def test_trying_again_after_a_bad_download_works(codecheat, publish, tmp_path, filename, raw):
    source = publish(filename, raw[:4], sha256=sha(raw))    # the server sends only part of the file
    with pytest.raises(codecheat.ChecksumError):
        codecheat.fetch(source, tmp_path / "data")
    publish(filename, raw)                                  # now it sends all of it
    assert codecheat.fetch(source, tmp_path / "data") == raw
    assert (tmp_path / "data" / filename).read_bytes() == raw


# An empty file is easy to mistake for "no file".
@pytest.mark.parametrize("filename, raw", FILES)
def test_empty_saved_file_counts_as_damaged(codecheat, publish, tmp_path, filename, raw):
    source = publish(filename, raw)
    saved = tmp_path / "data" / filename
    saved.parent.mkdir()
    saved.write_bytes(b"")
    with pytest.raises(codecheat.ChecksumError):
        codecheat.fetch(source, tmp_path / "data")
    assert saved.read_bytes() == b""


def test_files_in_the_same_folder_do_not_affect_each_other(codecheat, publish, tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "my_notes.txt").write_text("keep me")
    sources = [publish(filename, raw) for filename, raw in FILES]
    for _ in range(2):                              # first downloaded, then read from the saved copies
        assert [codecheat.fetch(source, data_dir) for source in sources] == [raw for _, raw in FILES]
    assert {p.name: p.read_bytes() for p in files_under(data_dir)} == {**dict(FILES), "my_notes.txt": b"keep me"}
