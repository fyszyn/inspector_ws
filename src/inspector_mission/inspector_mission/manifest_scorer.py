#!/usr/bin/env python3
"""Score 3D inspection findings against damage_manifest.yaml."""

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import yaml


def _extract_xyz(item: Dict) -> Optional[Tuple[float, float, float]]:
    """Extract 3D coordinates from flexible manifest or finding JSON schemas."""
    if 'xyz' in item and isinstance(item['xyz'], (list, tuple)) and len(item['xyz']) == 3:
        return (float(item['xyz'][0]), float(item['xyz'][1]), float(item['xyz'][2]))
    if 'position_world' in item and isinstance(item['position_world'], dict):
        pw = item['position_world']
        return (float(pw['x']), float(pw['y']), float(pw['z']))
    if all(k in item for k in ('world_x', 'world_y', 'world_z')):
        return (float(item['world_x']), float(item['world_y']), float(item['world_z']))
    if all(k in item for k in ('x', 'y', 'z')):
        return (float(item['x']), float(item['y']), float(item['z']))
    return None


def load_manifest(path: Path) -> List[Dict]:
    """Load planted defects from damage_manifest.yaml."""
    data = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    defects = data.get('defects', [])
    parsed = []
    for idx, item in enumerate(defects):
        xyz = _extract_xyz(item)
        if xyz is None:
            continue
        parsed.append({
            'id': str(item.get('id', f'DMG-{idx + 1:02d}')),
            'type': str(item.get('type', item.get('kind', 'unknown'))).lower(),
            'xyz': xyz,
            'sunlit': item.get('sunlit', True),
        })
    return parsed


def load_findings(path: Path) -> List[Dict]:
    """Load detected findings from JSON (list or {'findings': [...]}) or JSONL."""
    raw = path.read_text(encoding='utf-8').strip()
    if not raw:
        return []
    try:
        loaded = json.loads(raw)
        items = loaded.get('findings', []) if isinstance(loaded, dict) else loaded
    except json.JSONDecodeError:
        items = [json.loads(line) for line in raw.splitlines() if line.strip()]

    parsed = []
    for idx, item in enumerate(items):
        xyz = _extract_xyz(item)
        if xyz is None:
            continue
        parsed.append({
            'id': str(item.get('id', f'F-{idx + 1:04d}')),
            'kind': str(item.get('kind', item.get('type', item.get('label', 'unknown')))).lower(),
            'xyz': xyz,
            'confidence': float(item.get('confidence', item.get('conf', 0.0))),
        })
    return parsed


def cluster_findings(findings: List[Dict], radius_m: float) -> List[Dict]:
    """Merge repeated observations of the same defect within radius_m."""
    if radius_m <= 0.0:
        return list(findings)
    clusters: List[Dict] = []
    for f in findings:
        matched = None
        for c in clusters:
            if c['kind'] != f['kind']:
                continue
            if math.dist(c['xyz'], f['xyz']) <= radius_m:
                matched = c
                break
        if matched is None:
            clusters.append({
                'id': f['id'],
                'kind': f['kind'],
                'xyz': list(f['xyz']),
                'confidence': f['confidence'],
                'count': 1,
            })
        else:
            n = matched['count'] + 1
            matched['xyz'] = [
                (matched['xyz'][i] * matched['count'] + f['xyz'][i]) / n
                for i in range(3)
            ]
            matched['confidence'] = max(matched['confidence'], f['confidence'])
            matched['count'] = n
    return [
        {
            'id': c['id'],
            'kind': c['kind'],
            'xyz': tuple(c['xyz']),
            'confidence': c['confidence'],
        }
        for c in clusters
    ]


def score_run(
    defects: List[Dict],
    findings: List[Dict],
    match_radius_m: float = 0.50,
    cluster_radius_m: float = 0.45,
    require_type_match: bool = False,
) -> Dict:
    """Match clustered 3D findings against manifest defects and compute metrics."""
    clustered = cluster_findings(findings, cluster_radius_m)

    candidates = []
    for d_idx, defect in enumerate(defects):
        for f_idx, finding in enumerate(clustered):
            if require_type_match and defect['type'] != finding['kind']:
                continue
            dist = math.dist(defect['xyz'], finding['xyz'])
            if dist <= match_radius_m:
                candidates.append((dist, d_idx, f_idx))
    candidates.sort(key=lambda item: item[0])

    matched_defects = {}
    used_findings = set()
    for dist, d_idx, f_idx in candidates:
        if d_idx in matched_defects or f_idx in used_findings:
            continue
        matched_defects[d_idx] = (f_idx, dist)
        used_findings.add(f_idx)

    rows = []
    errors = []
    for d_idx, defect in enumerate(defects):
        if d_idx in matched_defects:
            f_idx, dist = matched_defects[d_idx]
            errors.append(dist)
            rows.append({
                'id': defect['id'],
                'type': defect['type'],
                'true_xyz': defect['xyz'],
                'found_xyz': clustered[f_idx]['xyz'],
                'err_m': dist,
                'result': 'MATCH',
            })
        else:
            note = 'in deep shadow' if not defect.get('sunlit', True) else 'missed'
            rows.append({
                'id': defect['id'],
                'type': defect['type'],
                'true_xyz': defect['xyz'],
                'found_xyz': None,
                'err_m': None,
                'result': f'MISS ({note})',
            })

    false_alarms = []
    for f_idx, finding in enumerate(clustered):
        if f_idx not in used_findings:
            false_alarms.append(finding)
            rows.append({
                'id': f'FP-{len(false_alarms):02d}',
                'type': f"{finding['kind']}?",
                'true_xyz': None,
                'found_xyz': finding['xyz'],
                'err_m': None,
                'result': 'FALSE ALARM',
            })

    planted_n = len(defects)
    matched_n = len(matched_defects)
    total_f = len(clustered)
    recall = (matched_n / planted_n) if planted_n > 0 else 0.0
    false_alarm_rate = (len(false_alarms) / total_f) if total_f > 0 else 0.0
    mean_err = (sum(errors) / len(errors)) if errors else float('inf')

    passed = (
        recall >= 0.80
        and false_alarm_rate <= 0.15
        and (mean_err <= 0.20 if errors else False)
    )
    return {
        'planted': planted_n,
        'matched': matched_n,
        'recall': recall,
        'false_alarms': len(false_alarms),
        'false_alarm_rate': false_alarm_rate,
        'mean_3d_error_m': mean_err,
        'passed': passed,
        'rows': rows,
    }


def _fmt_xyz(xyz: Optional[Tuple[float, float, float]]) -> str:
    if xyz is None:
        return '-'
    return f'({xyz[0]:.2f}, {xyz[1]:.2f}, {xyz[2]:.2f})'


def print_report(result: Dict) -> None:
    """Print summary line and per-defect score table."""
    mean_str = (
        f"{result['mean_3d_error_m']:.2f} m"
        if math.isfinite(result['mean_3d_error_m'])
        else 'N/A'
    )
    status = 'PASS' if result['passed'] else 'FAIL'
    print(
        f"Planted: {result['planted']} | "
        f"Matched: {result['matched']} ({result['recall'] * 100:.1f}%) | "
        f"False Alarms: {result['false_alarms']} ({result['false_alarm_rate'] * 100:.1f}%)"
    )
    print(f"Mean 3D Error: {mean_str} | Status: {status}")
    print('-' * 82)
    print(f"{'ID':<8} {'Type':<10} {'True XYZ':<22} {'Found XYZ':<22} {'Err(m)':<8} {'Result'}")
    print('-' * 82)
    for row in result['rows']:
        err_s = f"{row['err_m']:.2f}" if row['err_m'] is not None else '-'
        print(
            f"{row['id']:<8} {row['type']:<10} "
            f"{_fmt_xyz(row['true_xyz']):<22} "
            f"{_fmt_xyz(row['found_xyz']):<22} "
            f"{err_s:<8} {row['result']}"
        )


def main(argv=None) -> int:
    """CLI entrypoint for manifest_scorer."""
    parser = argparse.ArgumentParser(
        description='Score 3D inspection findings against damage_manifest.yaml'
    )
    parser.add_argument('--findings', required=True, help='Path to run findings JSON')
    parser.add_argument('--manifest', required=True, help='Path to damage_manifest.yaml')
    parser.add_argument(
        '--match-radius',
        type=float,
        default=0.50,
        help='Max 3D match distance (m)',
    )
    parser.add_argument('--cluster-radius', type=float, default=0.45, help='Clustering radius (m)')
    parser.add_argument('--strict', action='store_true', help='Exit 1 if pass targets fail')
    parser.add_argument('--match-type', action='store_true', help='Require defect type match')
    args = parser.parse_args(argv)

    defects = load_manifest(Path(args.manifest))
    findings = load_findings(Path(args.findings))
    result = score_run(
        defects,
        findings,
        match_radius_m=args.match_radius,
        cluster_radius_m=args.cluster_radius,
        require_type_match=args.match_type,
    )
    print_report(result)
    if args.strict and not result['passed']:
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
