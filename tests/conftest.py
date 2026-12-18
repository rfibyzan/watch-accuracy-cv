import pytest

from tools.synthetic_watch import WatchParams, write_video


@pytest.fixture(scope="session")
def make_clip(tmp_path_factory):
    """Tulis video sintetis sekali per kombinasi parameter."""
    folder = tmp_path_factory.mktemp("clips")
    cache = {}

    def make(**kwargs):
        params = WatchParams(**kwargs)
        if params not in cache:
            cache[params] = write_video(folder / f"clip{len(cache)}.mp4", params)
        return cache[params], params

    return make


@pytest.fixture(scope="session", autouse=True)
def no_keypoint_model(tmp_path_factory):
    """Test lama memakai deteksi klasik, walaupun ada file model di models/.
    Lingkup sesi, supaya berlaku juga untuk fixture berlingkup modul."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("WATCH_KEYPOINT_MODEL", str(tmp_path_factory.mktemp("model") / "tidak-ada.onnx"))
        yield
