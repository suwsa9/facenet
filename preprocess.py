"""Step 1: detect, align and crop the largest face in every image."""
import argparse
import logging
import os
from multiprocessing import Pool

import cv2

from align_dlib import AlignDlib

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
_aligner = None
_crop_dim = None


def _init_worker(predictor_path, crop_dim):
    # dlib objects can't be pickled, so each worker process builds its own.
    global _aligner, _crop_dim
    _aligner = AlignDlib(predictor_path)
    _crop_dim = crop_dim


def _process(job):
    src, dst = job
    if os.path.exists(dst):
        return True
    bgr = cv2.imread(src)
    if bgr is None:
        logging.warning("Could not read %s", src)
        return False
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    aligned = _aligner.align(_crop_dim, rgb)
    if aligned is None:
        logging.warning("No face found in %s", src)
        return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not cv2.imwrite(dst, cv2.cvtColor(aligned, cv2.COLOR_RGB2BGR)):
        logging.warning("Could not write %s", dst)
        return False
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--predictor", default="shape_predictor_68_face_landmarks.dat")
    p.add_argument("--crop-dim", type=int, default=180)
    p.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, os.cpu_count() or 1)),
    )
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.crop_dim < 1:
        p.error("--crop-dim must be positive")
    if args.workers < 1:
        p.error("--workers must be positive")
    if not os.path.isdir(args.input_dir):
        p.error(f"Input directory does not exist: {args.input_dir}")
    if not os.path.isfile(args.predictor):
        p.error(
            f"Landmark predictor not found: {args.predictor}. Download and extract "
            "shape_predictor_68_face_landmarks.dat, or pass its path with --predictor."
        )

    try:
        AlignDlib(args.predictor)
    except (OSError, RuntimeError) as exc:
        p.error(f"Could not load landmark predictor {args.predictor}: {exc}")

    input_dir = os.path.abspath(args.input_dir)
    output_dir = os.path.abspath(args.output_dir)
    common = os.path.commonpath((input_dir, output_dir))
    if common in (input_dir, output_dir):
        p.error("Input and output directories must not overlap")

    jobs = []
    for identity in sorted(os.listdir(args.input_dir)):
        identity_dir = os.path.join(args.input_dir, identity)
        if not os.path.isdir(identity_dir):
            continue
        for name in sorted(os.listdir(identity_dir)):
            image_path = os.path.join(identity_dir, name)
            if name.lower().endswith(IMAGE_EXTS) and os.path.isfile(image_path):
                jobs.append(
                    (
                        image_path,
                        os.path.join(args.output_dir, identity, name),
                    )
                )

    if not jobs:
        p.error(f"No supported images found in identity folders under {args.input_dir}")

    worker_count = min(args.workers, len(jobs))
    with Pool(worker_count, _init_worker, (args.predictor, args.crop_dim)) as pool:
        results = pool.map(_process, jobs, chunksize=16)
    logging.info("Aligned %d / %d images", sum(results), len(jobs))


if __name__ == "__main__":
    main()
