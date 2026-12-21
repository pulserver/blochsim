"""Populate the DeepMRIprep model directory before executing the full gallery."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
from pathlib import Path
from time import sleep

# The v0.3.0 upstream revision contains the exact weights used by DeepMRIprep.
# Direct immutable URLs avoid a separate GitHub Contents API request per file.
VERSION = "0.3.0"
BASE_URL = (
    "https://raw.githubusercontent.com/wwu-mmll/deepmriprep/"
    "a2974b461b28ab77956d9511a21a89891bb7f208/deepmriprep/data/models"
)
SHA256 = {
    "brain_extraction_bbox_model.pt": "39a7b2b5f799faa1391ea97bfcdc0b9299f20d84f2316a4ff8918dc4685e40aa",
    "brain_extraction_model.pt": "de8ee7c69654d0dd3935dc4a5d84571d8ecf4637a6bfc01df399c4c2bc86e0fd",
    "segmentation_model.pt": "6885288a8784f76ff5421108a030b35ad62d8394883e03c35476c989713763f7",
    "segmentation_nogm_model.pt": "d8f2ae4aea986b07732e13bb89ffefe538129a89b6c9dd698185d93067e1445c",
    "segmentation_patch_0_model.pt": "97188b3a90ca214083f3ba7021cda2ceb0d148cb2293e60b91042ad12bc716ba",
    "segmentation_patch_10_model.pt": "309f4332110e1b644211afabd93f1eec448008036418491a3096560aed053725",
    "segmentation_patch_11_model.pt": "7b91e0159a21699d93b82ecf01b9cb170ba56e16a708e69e98739da3ed87667a",
    "segmentation_patch_12_model.pt": "7b5f4f2f282d477f0cb835534c04911ee1597fcff08e28c10a69d79a49eb3f34",
    "segmentation_patch_13_model.pt": "52e7e12a54e5f3a2b93f329860d772da47d4cb646f8c8762595e48cc1e3b490b",
    "segmentation_patch_14_model.pt": "85a6939230626a709ed686932368f504c9cd703e0b4ab688ce27bffeca254c6f",
    "segmentation_patch_15_model.pt": "bf8daa5a8db092b1feb16cf5c26e7d4c0a21b79afc58e038c3a94fd0420171ad",
    "segmentation_patch_16_model.pt": "91fea24befd5ce362d8f6e8f8e2b81997d79057b6b17c063bc0395f3875c95f0",
    "segmentation_patch_17_model.pt": "80dbe27d52d1ee99fa6d0986782b03dd0dcb48b042530bc117dd4c251ed9e9bf",
    "segmentation_patch_1_model.pt": "976c08ffaaa9e3f0a4d23f33101eeb197204dba1f69e1aaf90444d5bef084925",
    "segmentation_patch_2_model.pt": "942b49aec59828f44528b2c6248da331d0df90faaead262a59161356215a0fda",
    "segmentation_patch_3_model.pt": "63fdd884602d2a0c23f51038dd6e3e17c2598ccad1b428e9f71e7aef30d891b8",
    "segmentation_patch_4_model.pt": "632e67aebde5eb5bbfd0fe366cf34bcf933a027c9b87e89aa776ecab0fcd9ec8",
    "segmentation_patch_5_model.pt": "462fa4d54a7937e25b5eae4578400b1a37b6bda25cd7a9d20b502c243a6d3628",
    "segmentation_patch_6_model.pt": "23d6fed65a95dc69c3b366a136a27f36abac6973a516dbea4ee1f452ba1fefdf",
    "segmentation_patch_7_model.pt": "7da266fa4577b6daeb0e1402e163214c6776b5b44175570ef125e30d7b31e147",
    "segmentation_patch_8_model.pt": "f3e8b341fbc2fb0b403f00c4ee1138cf5298924f037a36120e6c0b7db99327c8",
    "segmentation_patch_9_model.pt": "b4b4f1144d0cb9b067f16cf808385cb78db6a32eb4bff50a677e16bfe147eefa",
    "warp_model.pt": "2418706bcb4d1e22a8d1ef6a6285b09b5efb67c3d0c4d244ae4449de23c38ee2",
}


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_model(name: str, temporary: Path) -> None:
    # Requests supports HTTPS and the runner's proxy configuration. Reject
    # redirects so a download cannot leave the pinned upstream host.
    import requests

    with requests.get(
        f"{BASE_URL}/{name}", stream=True, timeout=60, allow_redirects=False
    ) as response:
        if response.status_code != 200:
            raise OSError(f"{name}: HTTP {response.status_code}")
        with temporary.open("wb") as target:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                target.write(chunk)


def _prepare_model(destination: Path, expected_digest: str) -> None:
    if destination.is_file() and _digest(destination) == expected_digest:
        print(f"Verified cached {destination.name}", flush=True)
        return
    destination.unlink(missing_ok=True)
    temporary = destination.with_suffix(".pt.part")
    for attempt in range(4):
        try:
            _download_model(destination.name, temporary)
            if _digest(temporary) != expected_digest:
                raise ValueError(f"SHA256 mismatch for {destination.name}")
            temporary.replace(destination)
            print(f"Downloaded {destination.name}", flush=True)
            return
        except (OSError, ValueError) as error:
            if attempt == 3:
                raise RuntimeError(f"Could not prepare {destination.name}") from error
            print(f"{destination.name}: {error}; retrying", flush=True)
            sleep(2 ** (attempt + 1))
        finally:
            temporary.unlink(missing_ok=True)


def _model_directory() -> Path:
    version = importlib.metadata.version("deepmriprep")
    if version != VERSION:
        raise RuntimeError(f"Expected DeepMRIprep {VERSION}, found {version}")
    spec = importlib.util.find_spec("deepmriprep")
    if spec is None or spec.origin is None:
        raise RuntimeError("Cannot locate DeepMRIprep")
    return Path(spec.origin).resolve().parent / "data" / "models"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", action="store_true", help="Print the cache directory")
    args = parser.parse_args()
    directory = _model_directory()
    if args.path:
        print(directory)
        return

    from deepmriprep.utils import DATA_PATH, MODEL_FILES

    if set(MODEL_FILES) != SHA256.keys() or Path(DATA_PATH) / "models" != directory:
        raise RuntimeError("DeepMRIprep model layout does not match the pinned weights")
    directory.mkdir(parents=True, exist_ok=True)
    for name, digest in SHA256.items():
        _prepare_model(directory / name, digest)


if __name__ == "__main__":
    main()
