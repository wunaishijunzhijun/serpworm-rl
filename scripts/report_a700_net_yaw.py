#!/usr/bin/env python3
"""Report the matched physical evaluation of the historical and new A1200."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


ARMS = {'frozen':'冻结 A700','control':'历史原奖励 A1200','paired':'新净偏航 A1200'}
FLOORS = {'held_low_friction':'低摩擦','nominal':'名义硬地','held_high_friction':'高摩擦'}
METRICS = ('time_to_2m_s','max_abs_lateral_first_2m_mm','net_yaw_deg_per_m_steady','projected_speed_mae_mm_s')
PERIODIC_GAITS = {'mixed','snake','extension_dominant'}


def read(path):
    return json.loads(path.read_text())


def aggregate(values):
    valid = [v for v in values if v is not None]
    return dict(median=median(valid) if valid else None,n=len(valid),total=len(values))


def fmt(value):
    return '不可测' if value is None else f'{value:.2f}'


def ground_cases(root, speed, ground, entry):
    data = read(root/entry/ground/'summary.json')
    assert data['actual_solver']=='fused_cuda'
    by_arm = {arm:{} for arm in ARMS}
    for row in data['rows']:
        if row['speed_mm_s']!=speed:
            continue
        by_arm[row['arm']][row['case']] = row
    names = sorted(by_arm['frozen'])
    assert len(names)==(1 if entry=='straight' else 4)
    assert all(set(cases)==set(names) for cases in by_arm.values())
    results = {}
    for name in names:
        triplet = {arm:cases[name] for arm,cases in by_arm.items()}
        baseline = triplet['frozen']
        assert baseline['paired_state'] and all(
            r['paired_state']==baseline['paired_state'] and r['target_axis']==baseline['target_axis']
            and r['floor_mu']==baseline['floor_mu'] for r in triplet.values())
        scores = {}
        for arm,row in triplet.items():
            straight = row.get('straight',{})
            scores[arm] = {k:straight.get(k) for k in METRICS} | dict(
                reached_2m=bool(straight.get('reached_2m')),failure=row['failure'])
        prefix = None
        if entry=='gait':
            prefix = baseline['gait']['prefix']
            assert all(r['gait']['prefix']==prefix for r in triplet.values())
        results[name] = dict(mu=baseline['floor_mu'],start_sha256=baseline['paired_state']['sha256'],
                             periodic_prefix=prefix,scores=scores)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    args = p.parse_args()
    root = args.out
    provenance = read(root/'provenance.json')
    assert provenance['training']['rollout']==1200 and provenance['training']['added_steps']==98304000
    regression = read(root/'comparison.json')['regression']
    groups = []
    lines = ['# A700 → A1200 六节净偏航奖励验收', '',
        'A700 恢复后只训练净偏航支，新增 500 轮及 98,304,000 环境步。历史原奖励 A1200 用同一评测器重新回放。',
        '候选从 A700 重新初始化环境与采样随机流。旧 A1200 在原训练进程持续采样。这个对照保留了原配置与样本预算，随机轨迹随恢复改变。',
        '未到两米计入到达率。横偏和用时按可测回合报告。接管相位共享冻结 A700 的前缀。',
        '稳定接管汇总使用已识别周期的前缀，未确认相位保留在逐场明细。',
        '', '## 三种摩擦的 70 mm/s 直行', '',
        '| 地面 | 进入方式 | 权重 | 到达两米 | 用时 s | 最大横偏 mm | 后段净转角 °/m | 前速 MAE mm/s |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |']
    csv_rows = []
    for speed in (70,100,130):
        for ground in FLOORS:
            for entry,label in (('straight','静止起步'),('gait','稳定步态接管')):
                cases = ground_cases(root,speed,ground,entry)
                eligible = [r for r in cases.values() if entry=='straight'
                            or r['periodic_prefix']['gait'] in PERIODIC_GAITS]
                if entry=='gait':
                    label += f'（已确认 {len(eligible)}/{len(cases)}）'
                summary = {}
                for arm,arm_label in ARMS.items():
                    vals = [row['scores'][arm] for row in eligible]
                    summary[arm] = dict(reached=sum(s['reached_2m'] for s in vals),total=len(vals),
                                        guards=sum(bool(s['failure']) for s in vals),
                                        metrics={m:aggregate([s[m] for s in vals]) for m in METRICS})
                    if speed==70:
                        data = summary[arm]
                        lines.append(f"| {FLOORS[ground]} | {label} | {arm_label} | {data['reached']}/{len(vals)} | "
                                     +" | ".join(fmt(data['metrics'][k]['median']) for k in METRICS)+" |")
                differences = {}
                for name in METRICS:
                    paired = [(c['scores']['paired'][name],c['scores']['control'][name]) for c in eligible]
                    differences[name] = aggregate([None if a is None or b is None else a-b for a,b in paired])
                for name,data in cases.items():
                    for arm,score in data['scores'].items():
                        csv_rows.append(dict(speed_mm_s=speed,ground=ground,entry=entry,case=name,arm=arm,
                                             mu=data['mu'],state_sha256=data['start_sha256'],
                                             prefix_gait=(data['periodic_prefix'] or {}).get('gait'),**score))
                groups.append(dict(speed_mm_s=speed,ground=ground,entry=entry,summary=summary,
                                   eligible_starts=len(eligible),total_starts=len(cases),
                                   candidate_minus_historical=differences,cases=cases))
    lines += ['', '## 转向、回中、停车及管道', '',
              '左右持续转向、反拨回中和停车逐阶段结果见 regression-cases.csv。100/130 档及 70 档逐场结果见 matched-directions.csv。', '',
              '| 权重 | 标准管 36 s | 标准管 45 s | −20 mm 偏置 | +20 mm 偏置 | 自然地形 |',
              '| --- | ---: | ---: | ---: | ---: | ---: |']
    for arm,label in ARMS.items():
        data = regression[arm]
        outcomes = [f"{data[k]['passed']}/{data[k]['total']}" for k in
                    ('pipe_standard','pipe_standard_45s','pipe_offset_minus20','pipe_offset_plus20')]
        outcomes.append(f"{data['natural_pass']}/{data['natural_total']}")
        lines.append(f"| {label} | "+" | ".join(outcomes)+" |")
    (root/'A1200-净偏航验收.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (root/'matched-directions.json').write_text(json.dumps(dict(groups=groups,regressions=regression),
                                                           indent=2,allow_nan=False)+'\n')
    with (root/'matched-directions.csv').open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)


if __name__=='__main__':
    main()
