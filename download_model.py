"""Download and safely extract the pretrained FaceNet graph used by the article."""

import argparse
from pathlib import Path
import tempfile
import zipfile


MODEL_NAME = "20170511-185253"
GOOGLE_DRIVE_FILE_ID = "0B5MzpY9kBtDVOTVnU3NIaUdySFE"
DOWNLOAD_URL = "https://drive.google.com/uc?export=download"


def _confirm_token(response):
    for key, value in response.cookies.items():
        if key.startswith("download_warning"):
            return value
    return None


def _extract_safely(archive_path: Path, destination: Path) -> None:
    root = destination.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Unsafe path in model archive: {member.filename}")
        archive.extractall(destination)


def download_model(model_dir: Path) -> Path:
    try:
        import requests
    except ImportError as exc:
        raise RuntimeError(
            "The requests package is required; install dependencies from requirements.txt."
        ) from exc

    model_dir.mkdir(parents=True, exist_ok=True)
    graph_path = model_dir / MODEL_NAME / f"{MODEL_NAME}.pb"
    if graph_path.is_file():
        return graph_path

    with tempfile.NamedTemporaryFile(
        prefix=f"{MODEL_NAME}-", suffix=".zip", dir=model_dir, delete=False
    ) as temporary_file:
        archive_path = Path(temporary_file.name)

    try:
        with requests.Session() as session:
            response = session.get(
                DOWNLOAD_URL,
                params={"id": GOOGLE_DRIVE_FILE_ID},
                stream=True,
                timeout=(15, 120),
            )
            token = _confirm_token(response)
            if token:
                response.close()
                response = session.get(
                    DOWNLOAD_URL,
                    params={"id": GOOGLE_DRIVE_FILE_ID, "confirm": token},
                    stream=True,
                    timeout=(15, 120),
                )
            with response, archive_path.open("wb") as output:
                response.raise_for_status()
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        output.write(chunk)

        if not zipfile.is_zipfile(archive_path):
            raise RuntimeError(
                "Google Drive did not return the model archive; check the network "
                "connection and model availability."
            )
        _extract_safely(archive_path, model_dir)
        if not graph_path.is_file():
            raise RuntimeError(
                f"Model archive did not contain the expected graph: {graph_path}"
            )
        return graph_path
    finally:
        archive_path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download the pretrained 20170511-185253 FaceNet graph."
    )
    parser.add_argument("--model-dir", type=Path, default=Path("etc"))
    args = parser.parse_args()
    graph_path = download_model(args.model_dir)
    print(f"FaceNet graph available at {graph_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
