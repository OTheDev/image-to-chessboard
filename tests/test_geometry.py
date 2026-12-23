import cv2
import numpy as np

from imagetochessboard.geometry import (
    camera_homography,
    expand,
    homography,
    is_convex,
    letterbox,
    project,
    rect,
    warp,
)

QUAD = np.array([[12.0, 20.0], [210.0, 35.0], [190.0, 220.0], [25.0, 180.0]])


def test_homography_maps_correspondences_and_matches_opencv() -> None:
    src = rect(0, 0, 100, 100)
    h = homography(src, QUAD)
    np.testing.assert_allclose(project(h, src), QUAD, atol=1e-9)
    reference = cv2.getPerspectiveTransform(
        src.astype(np.float32), QUAD.astype(np.float32)
    )
    np.testing.assert_allclose(h, reference, atol=1e-4)


def test_expand_zero_is_identity_and_positive_grows() -> None:
    np.testing.assert_allclose(expand(QUAD, 0), QUAD, atol=1e-9)
    assert cv2.contourArea(
        expand(QUAD, 0.1).astype(np.float32)
    ) > cv2.contourArea(QUAD.astype(np.float32))


def test_frontal_camera_preserves_shape() -> None:
    points = project(
        camera_homography(400, 300, 0, 0, 0, 1.5), rect(0, 0, 400, 300)
    )
    width, height = points[1, 0] - points[0, 0], points[3, 1] - points[0, 1]
    assert np.isclose(width / height, 4 / 3)
    np.testing.assert_allclose(points.mean(0), 0, atol=1e-9)


def test_letterbox_centres_the_image() -> None:
    points = project(letterbox(400, 200, 256), rect(0, 0, 400, 200))
    np.testing.assert_allclose(points, rect(0, 64, 256, 192))


def test_warp_puts_content_where_project_says() -> None:
    image = np.zeros((1000, 1000, 3), dtype=np.uint8)
    image[600:680, 200:280] = 255
    h = letterbox(1000, 1000, 200)
    out = warp(image, h, (200, 200))[..., 0].astype(float)
    ys, xs = np.mgrid[0:200, 0:200] + 0.5
    centroid = np.array([(xs * out).sum(), (ys * out).sum()]) / out.sum()
    np.testing.assert_allclose(
        centroid, project(h, np.array([[240, 640]]))[0], atol=0.1
    )


def test_convexity() -> None:
    assert is_convex(QUAD)
    assert not is_convex(QUAD[[0, 2, 1, 3]])
    assert not is_convex(QUAD[::-1])
