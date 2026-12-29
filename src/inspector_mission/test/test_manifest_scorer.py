"""Unit tests for inspector_mission manifest_scorer."""

from inspector_mission.manifest_scorer import score_run


def test_manifest_scorer_pass_case():
    """Verify recall, false-alarm rate, and mean 3D error scoring."""
    defects = [
        {'id': 'DMG-01', 'type': 'hotspot', 'xyz': (2.10, -0.85, 0.40), 'sunlit': True},
        {'id': 'DMG-02', 'type': 'crack', 'xyz': (1.40, 1.80, 0.12), 'sunlit': True},
        {'id': 'DMG-03', 'type': 'dent', 'xyz': (-0.65, 0.92, 0.55), 'sunlit': True},
        {'id': 'DMG-04', 'type': 'hotspot', 'xyz': (-1.85, -1.60, -0.10), 'sunlit': False},
        {'id': 'DMG-05', 'type': 'crack', 'xyz': (0.10, -0.95, 0.80), 'sunlit': False},
    ]
    findings = [
        {'id': 'F-1', 'kind': 'hotspot', 'xyz': (2.16, -0.82, 0.37), 'confidence': 0.95},
        {'id': 'F-2', 'kind': 'crack', 'xyz': (1.48, 1.74, 0.18), 'confidence': 0.88},
        {'id': 'F-3', 'kind': 'dent', 'xyz': (-0.58, 0.97, 0.61), 'confidence': 0.82},
        {'id': 'F-4', 'kind': 'hotspot', 'xyz': (-1.79, -1.53, -0.05), 'confidence': 0.91},
    ]
    res = score_run(defects, findings)
    assert res['matched'] == 4
    assert res['false_alarms'] == 0
    assert abs(res['recall'] - 0.8) < 1e-6
    assert res['mean_3d_error_m'] < 0.15
    assert res['passed'] is True
