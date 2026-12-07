"""Step 3: identify the largest face in a new, unprocessed image."""
import argparse
import pickle

import cv2
import numpy as np
import tensorflow as tf

from align_dlib import AlignDlib
from embeddings import IMAGE_SIZE, load_facenet


def main():
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--model-path", required=True)
    p.add_argument("--classifier-path", required=True)
    p.add_argument("--predictor", default="shape_predictor_68_face_landmarks.dat")
    p.add_argument("--top", type=int, default=3)
    args = p.parse_args()
    if args.top < 1:
        p.error("--top must be positive")

    bgr = cv2.imread(args.image)
    if bgr is None:
        raise SystemExit(f"Could not read {args.image}")
    face = AlignDlib(args.predictor).align(180, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if face is None:
        raise SystemExit("No face found")

    face = tf.image.resize_with_crop_or_pad(face, IMAGE_SIZE, IMAGE_SIZE)
    face = tf.image.per_image_standardization(tf.cast(face, tf.float32))
    emb = load_facenet(args.model_path)(face[None], tf.constant(False)).numpy()

    with open(args.classifier_path, "rb") as f:
        clf, class_names = pickle.load(f)
    probs = clf.predict_proba(emb)[0]
    for i in np.argsort(probs)[::-1][:args.top]:
        print(f"{class_names[clf.classes_[i]]}: {probs[i]:.1%}")


if __name__ == "__main__":
    main()
