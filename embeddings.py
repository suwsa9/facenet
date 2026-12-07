"""Load the pretrained FaceNet graph and compute 128-d face embeddings with TF2."""
import os

IMAGE_SIZE = 160
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def _tensorflow():
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is required; install the dependencies from requirements.txt."
        ) from exc
    return tf


def load_facenet(pb_path):
    """Wrap David Sandberg's TF1 frozen graph as a callable TF2 function.

    Returns fn(images, phase_train) -> embeddings, where images is a float32
    tensor [N, 160, 160, 3] and phase_train is a scalar bool tensor.
    """
    tf = _tensorflow()
    graph_def = tf.compat.v1.GraphDef()
    with tf.io.gfile.GFile(pb_path, "rb") as f:
        graph_def.ParseFromString(f.read())

    def _import():
        tf.compat.v1.import_graph_def(graph_def, name="")

    wrapped = tf.compat.v1.wrap_function(_import, [])
    graph = wrapped.graph
    return wrapped.prune(
        feeds=[graph.get_tensor_by_name("input:0"),
               graph.get_tensor_by_name("phase_train:0")],
        fetches=graph.get_tensor_by_name("embeddings:0"),
    )


def list_dataset(root, min_images_per_class=10):
    """Scan root/<identity>/<image>; drop identities with too few images."""
    if min_images_per_class < 1:
        raise ValueError("min_images_per_class must be at least 1")
    if not os.path.isdir(root):
        raise ValueError(f"Dataset directory does not exist: {root}")

    paths, labels, class_names = [], [], []
    for name in sorted(os.listdir(root)):
        folder = os.path.join(root, name)
        if not os.path.isdir(folder):
            continue
        files = sorted(
            f for f in os.listdir(folder)
            if f.lower().endswith(IMAGE_EXTS) and os.path.isfile(os.path.join(folder, f))
        )
        if len(files) < min_images_per_class:
            continue
        class_names.append(name)
        for f in files:
            paths.append(os.path.join(folder, f))
            labels.append(len(class_names) - 1)
    if len(class_names) < 2:
        raise ValueError(
            "At least two identity folders must meet min_images_per_class."
        )
    return paths, labels, class_names


def _load_image(path):
    tf = _tensorflow()
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize_with_crop_or_pad(img, IMAGE_SIZE, IMAGE_SIZE)  # 180 -> 160
    img = tf.cast(img, tf.float32)
    # Same as FaceNet's "prewhiten": (x - mean) / max(std, 1/sqrt(N))
    return tf.image.per_image_standardization(img)


def compute_embeddings(model, paths, batch_size=64):
    import numpy as np

    if not paths:
        raise ValueError("No images to embed.")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    tf = _tensorflow()
    ds = (tf.data.Dataset.from_tensor_slices(paths)
          .map(lambda path: _load_image(path), num_parallel_calls=tf.data.AUTOTUNE)
          .batch(batch_size)
          .prefetch(tf.data.AUTOTUNE))
    out = []
    for i, batch in enumerate(ds):
        out.append(model(batch, tf.constant(False)).numpy())
        print(f"\rEmbedded {min((i + 1) * batch_size, len(paths))}/{len(paths)}",
              end="", flush=True)
    print()
    return np.concatenate(out)
