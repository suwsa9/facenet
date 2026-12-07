# FaceNet recognition pipeline

This project follows the linked article's three-stage TensorFlow/Dlib pipeline:

1. Detect the largest face, align it using the eyes and bottom lip, and save a
   180×180 crop.
2. Center-crop and standardize the face, then generate 128-dimensional
   embeddings with a pretrained frozen FaceNet TensorFlow graph.
3. Train a linear SVM on the embeddings and rank identities for a new image.

## Requirements and models

Use Python 3.11 (the included Dockerfile provides this runtime). Install the
dependencies with:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download Dlib's 68-point landmark predictor:

```bash
curl -fL -o shape_predictor_68_face_landmarks.dat.bz2 \
  https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
bzip2 -d shape_predictor_68_face_landmarks.dat.bz2
```

Run preprocessing from this directory, or pass the extracted file's full path
with `--predictor`. The script checks the predictor before starting worker
processes and reports a direct error if the file is missing or invalid.

Download the frozen FaceNet graph used by the article:

```bash
python download_model.py --model-dir etc
```

This retrieves the `20170511-185253` model archive from Google Drive and
extracts `etc/20170511-185253/20170511-185253.pb`. The graph must expose
`input:0`, `phase_train:0`, and `embeddings:0`. The predictor and FaceNet graph
are separate model files. The pretrained model was published by
[David Sandberg's FaceNet project](https://github.com/davidsandberg/facenet).

You can build the container with:

```bash
docker build -t facenet-pipeline .
```

## Dataset layout

For the Labeled Faces in the Wild (LFW) dataset used in the article, download
the archive from the dataset host (not `www.cics.umass.edu`, which returns an
HTML not-found page):

```bash
curl -fL --retry 3 -o lfw.tgz http://vis-www.cs.umass.edu/lfw/lfw.tgz
gzip -t lfw.tgz
mkdir -p data/raw
tar -xzf lfw.tgz -C data/raw
```

The extracted archive contains `data/raw/lfw/<identity>/<image>`. Use
`data/raw/lfw` as `preprocess.py`'s `--input-dir`. `gzip -t` verifies that the
download is actually a gzip archive before extraction.

Put images in one directory per identity. The preprocessing and training
scripts accept `.jpg`, `.jpeg`, `.png`, and `.bmp` images.

```text
data/raw/
├── person_a/
│   ├── image_01.jpg
│   └── image_02.jpg
└── person_b/
    ├── image_01.jpg
    └── image_02.jpg
```

Use only images you have permission to process. Images without a detectable
face are reported and skipped. Training defaults to keeping identities with
at least 10 images so stratified train/test evaluation is possible.

## Run the pipeline

```bash
python preprocess.py \
  --input-dir data/raw \
  --output-dir data/aligned \
  --predictor shape_predictor_68_face_landmarks.dat

python train_classifier.py \
  --input-dir data/aligned \
  --model-path path/to/20170511-185253.pb \
  --classifier-path artifacts/classifier.pkl

python predict.py path/to/photo.jpg \
  --model-path path/to/20170511-185253.pb \
  --classifier-path artifacts/classifier.pkl \
  --predictor shape_predictor_68_face_landmarks.dat
```

`preprocess.py` supports `--workers` and `--crop-dim`. `train_classifier.py`
supports `--min-num-images-per-class`, `--test-size`, and `--batch-size`.
`predict.py --top` controls how many ranked identity scores are displayed.

Classifier files use Python pickle. Load only classifier files you created or
otherwise trust; loading an untrusted pickle can execute code. The resulting
scores are relative SVM probabilities, not a calibrated guarantee of identity.
