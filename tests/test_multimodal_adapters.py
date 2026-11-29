from __future__ import annotations

import pandas as pd

from pss.sensors.adapters.audio import BundleAudioAdapter
from pss.sensors.adapters.lidar import BundleLidarAdapter
from pss.sensors.adapters.tactile import BundleTactileAdapter


def _bundle(root):
    pd.DataFrame(
        [{"step": 0, "t_s": 0.0, "points": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]}]
    ).to_parquet(root / "lidar.parquet", index=False)
    pd.DataFrame(
        [{"step": 0, "t_s": 0.0, "pressure": [0.1, 0.2], "image_ref": "tac0.png", "sensor": "left"}]
    ).to_parquet(root / "tactile.parquet", index=False)
    pd.DataFrame(
        [{"step": 0, "t_s": 0.0, "path": "audio/0.wav", "sample_rate": 16000}]
    ).to_parquet(root / "audio_meta.parquet", index=False)
    return root


def test_lidar_tactile_audio_adapters_read_synthetic_data(tmp_path):
    _bundle(tmp_path)
    lidar = list(BundleLidarAdapter(tmp_path).read())
    tactile = list(BundleTactileAdapter(tmp_path).read())
    audio = list(BundleAudioAdapter(tmp_path).read())
    assert lidar[0].modality == "lidar.pointcloud"
    assert len(lidar[0].payload["points"]) == 2
    assert list(tactile[0].payload["pressure"]) == [0.1, 0.2]
    assert audio[0].payload["path"] == "audio/0.wav"


def test_missing_modalities_return_empty_without_error(tmp_path):
    assert list(BundleLidarAdapter(tmp_path).read()) == []
    assert list(BundleTactileAdapter(tmp_path).read()) == []
    assert list(BundleAudioAdapter(tmp_path).read()) == []


def test_manifests_mark_interfaces_available():
    assert BundleLidarAdapter.manifest.field("lidar.pointcloud").available is True
    assert BundleTactileAdapter.manifest.field("tactile").available is True
    assert BundleAudioAdapter.manifest.field("audio").available is True
