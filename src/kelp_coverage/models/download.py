import glob
import importlib.util
from pathlib import Path

MOBILE_SAM_URL = "https://github.com/ultralytics/assets/releases/download/v8.2.0/{name}"
SAM3_BPE_NAME = "bpe_simple_vocab_16e6.txt.gz"
SAM3_BPE_URL = f"https://raw.githubusercontent.com/facebookresearch/sam3/main/sam3/assets/{SAM3_BPE_NAME}"
SAM3_BPE_SHA256 = "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a"


def models_dir() -> Path:
    path = Path.home() / ".cache" / "kelp_coverage" / "models"
    path.mkdir(parents=True, exist_ok=True)
    assert path.is_dir(), f"could not create {path}"
    return path


def ensure_mobile_sam(checkpoint: str) -> str:
    assert "://" not in checkpoint, "checkpoint must be a file name or path, not a URL"
    assert checkpoint, "checkpoint must be non-empty"
    path = Path(checkpoint)
    if path.is_absolute() or path.exists():
        return str(path)

    dest = models_dir() / checkpoint
    if dest.exists():
        return str(dest)

    import torch
    url = MOBILE_SAM_URL.format(name=checkpoint)
    print(f"Downloading MobileSAM weights from {url}", flush=True)
    torch.hub.download_url_to_file(url, str(dest), progress=True)
    if not dest.exists():
        raise FileNotFoundError(f"Download did not produce {dest}")
    return str(dest)


def ensure_sam3_bpe() -> str:
    spec = importlib.util.find_spec("sam3")
    assert spec is not None, "sam3 is not installed"
    for location in spec.submodule_search_locations or []:
        bundled = Path(location) / "assets" / SAM3_BPE_NAME
        if bundled.is_file():
            return str(bundled)

    # Some sam3 wheels (e.g. 0.1.4 on PyPI) omit the tokenizer vocabulary.
    dest = models_dir() / SAM3_BPE_NAME
    if not dest.exists():
        import torch
        print(f"Downloading SAM3 tokenizer vocabulary from {SAM3_BPE_URL}", flush=True)
        torch.hub.download_url_to_file(SAM3_BPE_URL, str(dest), hash_prefix=SAM3_BPE_SHA256, progress=False)
    assert dest.is_file(), f"missing {dest}"
    return str(dest)


def ensure_sam3(checkpoint: str) -> str:
    assert "://" not in checkpoint, "checkpoint must be a path or HF repo ID, not a URL"
    assert checkpoint, "checkpoint must be non-empty"
    path = Path(checkpoint)
    if path.is_absolute() or (path.suffix and path.exists()):
        return checkpoint

    if "/" in checkpoint and not path.suffix:
        _ensure_hf_login(checkpoint)
        return _download_hf_checkpoint(checkpoint)

    dest = models_dir() / checkpoint
    if dest.exists():
        return str(dest)
    raise FileNotFoundError(
        f"SAM3 checkpoint '{checkpoint}' not found.\n"
        f"  To auto-download, pass a HF repo ID:  --sam-checkpoint facebook/sam3\n"
        f"  Or place the weights file at:          {dest}"
    )


def _find_weights(local_dir: Path) -> list:
    assert local_dir.is_dir(), f"{local_dir} is not a directory"
    found = sorted(glob.glob(str(local_dir / "*.pt")) + glob.glob(str(local_dir / "*.pth")))
    assert all(isinstance(f, str) for f in found)
    return found


def _download_hf_checkpoint(repo_id: str) -> str:
    assert repo_id.count("/") == 1, "repo_id must look like 'org/name'"
    assert not repo_id.startswith("/"), "repo_id must not be an absolute path"
    from huggingface_hub import snapshot_download

    local_dir = models_dir() / repo_id.replace("/", "--")
    local_dir.mkdir(parents=True, exist_ok=True)
    weights = _find_weights(local_dir)
    if not weights:
        print(f"Downloading {repo_id} from Hugging Face (this may take a while)...", flush=True)
        snapshot_download(repo_id=repo_id, local_dir=str(local_dir))
        weights = _find_weights(local_dir)
    if not weights:
        raise FileNotFoundError(
            f"Downloaded {repo_id} to {local_dir} but found no .pt / .pth file.\n"
            f"Contents: {list(local_dir.iterdir())}"
        )
    return weights[0]


def _ensure_hf_login(repo_id: str) -> None:
    assert "/" in repo_id, "repo_id must look like 'org/name'"
    assert repo_id, "repo_id must be non-empty"
    try:
        from huggingface_hub import get_token, login
    except ImportError:
        return
    if get_token():
        return

    print(f"SAM3 weights are hosted on Hugging Face ({repo_id}). Please log in once.", flush=True)
    try:
        login()
    except Exception as exc:
        print(f"HF login failed: {exc}\n  You can also set the HF_TOKEN environment variable.", flush=True)
