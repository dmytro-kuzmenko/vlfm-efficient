import numpy as np
import pytest

from vlfm_efficient.config import VLM
from vlfm_efficient.vlm.factory import create_vlm
from vlfm_efficient.vlm.hybrid_text_itm import project_text, projection_weights
from vlfm_efficient.vqa import nanollava as vqa


@pytest.mark.parametrize("encoder", ["distilbert", "roberta"])
def test_projection(tmp_path, encoder):
    weights = projection_weights()
    assert weights.shape == (512, 768)
    np.testing.assert_array_equal(weights, projection_weights())
    path = tmp_path / (encoder + ".npy")
    np.save(path, weights)
    features = np.eye(2, 768, dtype=np.float32)
    result = project_text(features, projection_weights(path))
    np.testing.assert_allclose(result[0], weights[:, 0] / np.linalg.norm(weights[:, 0]), rtol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(result, axis=1), 1, atol=1e-6)
    np.save(path, weights.T)
    with pytest.raises(ValueError):
        projection_weights(path)


def test_offline_registry():
    assert create_vlm(VLM(backend="mock")).cosine(np.zeros((1, 1, 3)), "label") == 0


@pytest.mark.parametrize(
    "answer,accepted", [("  YeS, it is", True), ("no", False), ("maybe yes", False), ("", False)]
)
def test_verify_contour(answer, accepted, monkeypatch):
    monkeypatch.setattr(vqa, "optional_cv2", lambda: None)
    image = np.zeros((32, 32, 3), np.uint8)
    mask = np.zeros((32, 32), np.uint8)
    mask[6:24, 6:24] = 1

    class Recorder:
        def ask(self, frame, prompt):
            self.prompt = prompt
            np.testing.assert_array_equal(frame[6, 10], [255, 0, 0])
            assert not frame[15, 15].any() and not frame[0, 0].any()
            return answer

    server = Recorder()
    assert vqa.verify_contour(server, image, mask, "chair") is accepted
    assert server.prompt == "Question: Is this a chair? Answer:"
    vqa.verify_contour(server, image, mask, "seating")
    assert server.prompt == "Question: Is this seating? Answer:"
    assert not image.any()
