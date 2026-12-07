import hashlib
import io

import pytest

from scripts import prepare_demo


def test_public_download_verifies_bytes_before_install(tmp_path, monkeypatch):
    data = b'verified-checkpoint-download-fixture'
    monkeypatch.setattr(prepare_demo, 'M6_SHA256', hashlib.sha256(data).hexdigest())
    calls = []

    def download(url, timeout):
        calls.append(url)
        return io.BytesIO(data)

    monkeypatch.setattr(prepare_demo.urllib.request, 'urlopen', download)
    target = tmp_path / 'checkpoints' / 'best.pt'
    prepare_demo.download_checkpoint(target)
    assert target.read_bytes() == data
    assert calls == [prepare_demo.M6_URL]
    prepare_demo.download_checkpoint(target)
    assert len(calls) == 1
    assert not list(target.parent.glob('*.part'))


def test_bad_download_is_removed_and_existing_file_is_preserved(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_demo.urllib.request, 'urlopen', lambda *a, **k: io.BytesIO(b'wrong'))
    target = tmp_path / 'best.pt'
    with pytest.raises(ValueError, match='SHA256'):
        prepare_demo.download_checkpoint(target)
    assert not target.exists()
    assert not list(tmp_path.glob('*.part'))
    target.write_bytes(b'existing-file')
    with pytest.raises(ValueError, match='existing file was not replaced'):
        prepare_demo.download_checkpoint(target)
    assert target.read_bytes() == b'existing-file'
