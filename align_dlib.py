"""Face detection + alignment with dlib (simplified from CMU OpenFace's align_dlib)."""
import cv2
import dlib
import numpy as np

# dlib 68-point landmark indices: inner corners of both eyes and the bottom lip.
INNER_EYES_AND_BOTTOM_LIP = [39, 42, 57]

# Where those three points should land, as fractions of the output size.
TEMPLATE = np.float32([
    [0.35, 0.36],  # inner corner, eye on the left of the image
    [0.65, 0.36],  # inner corner, eye on the right of the image
    [0.50, 0.80],  # bottom lip
])


class AlignDlib:
    def __init__(self, predictor_path):
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(predictor_path)

    def largest_face(self, rgb):
        """Return the bounding box of the largest face, or None."""
        rects = self.detector(rgb, 1)
        if not rects:
            return None
        return max(rects, key=lambda r: r.width() * r.height())

    def landmarks(self, rgb, rect):
        shape = self.predictor(rgb, rect)
        return np.array([(p.x, p.y) for p in shape.parts()], dtype=np.float32)

    def align(self, size, rgb, rect=None):
        """Return a size x size aligned RGB face crop, or None if no face is found."""
        if rect is None:
            rect = self.largest_face(rgb)
        if rect is None:
            return None
        points = self.landmarks(rgb, rect)[INNER_EYES_AND_BOTTOM_LIP]
        transform = cv2.getAffineTransform(points, TEMPLATE * size)
        return cv2.warpAffine(rgb, transform, (size, size))
