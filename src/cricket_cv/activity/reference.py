"""Restore the verified upstream feature/model implementation used in training."""
import hashlib
import json
import sys
from pathlib import Path

from cricket_cv.files import sha256_file

REV = 'dd447f70ba68f49b2247576ea266b0a8116a7acb'


def verify_source(root):
    manifest = root / 'source_manifest.json'
    entries = json.loads(manifest.read_text())
    assert {'src/activity/features.py', 'src/activity/model.py'} <= {e['path'] for e in entries}
    for entry in entries:
        path = Path(entry['path'])
        assert not path.is_absolute() and path.parts[0] == 'src' and '..' not in path.parts
        data = (root / path).read_bytes()
        digest = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
        assert digest == entry['sha'], path
    return sha256_file(manifest)


def dino_checkpoint(folder):
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    def valid():
        try:
            if not (folder / 'config.json').is_file():
                return False
            with safe_open(str(folder / 'model.safetensors'), framework='pt', device='cpu') as f:
                return bool(list(f.keys()))
        except Exception:
            return False

    if not valid():
        snapshot_download(
            repo_id='facebook/dinov2-small',
            local_dir=str(folder),
            allow_patterns=['config.json', 'preprocessor_config.json', 'model.safetensors'],
            force_download=True,
        )
    assert valid(), 'Unable to verify DINOv2 weights'
    return folder


def load_reference(code, dino_dir=None):
    verify_source(code)
    sys.path.insert(0, str(code.resolve()))
    from src.activity.model import build_model

    if dino_dir is None:
        return build_model
    from src.activity import features

    folder = dino_checkpoint(dino_dir)
    original = features.AppearanceEncoder

    class LocalAppearanceEncoder(original):
        def __init__(self, name='facebook/dinov2-small', device=None):
            super().__init__(name=str(folder), device=device)

    features.AppearanceEncoder = LocalAppearanceEncoder
    return features, build_model
