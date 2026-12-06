#!/usr/bin/env python3
"""Assemble the frozen-anchor and same-budget A1700 direction evidence."""
import argparse
import importlib.util
import json
from pathlib import Path
from statistics import median


def load(path):
    return json.loads(path.read_text())


def fmt(value):
    return '未达或不可测' if value is None else f'{value:.2f}'


def summarize(scores, name):
    vals = [s[name] for s in scores if s[name] is not None]
    return dict(median=median(vals) if vals else None, n=len(vals), total=len(scores))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    args = p.parse_args()
    root = args.root
    out = root/'evaluation-r1700'
    previous = load(root/'verified-r1300-cases.json')
    provenance = load(out/'provenance.json')
    recipe = importlib.util.spec_from_file_location('matched_milestone_reader',root/'compare_milestones.py')
    matched = importlib.util.module_from_spec(recipe)
    recipe.loader.exec_module(matched)
    matched.ROOTS[1700] = out
    current = matched.extract(1700,tuple(provenance['model_sha256']),out/'artifacts.sha256')
    assert previous['rollout']==1300 and provenance['new_steps']==78643200
    metrics = ('peak_first2m_mm','yaw_after6_deg_per_m','abs_yaw_after6_deg_per_m',
               'speed_mae_mm_s','time_to_2m_s','yaw_6s_deg','lateral_40s_mm')
    names = ('A1200','A1300原奖励','A1300净偏航','A1700原奖励','A1700净偏航')
    cases = []
    for old,new in zip(previous['cases'],current['cases'],strict=True):
        for k in ('floor','entry','case','shared','frozen_trace'):
            assert old[k]==new[k], (old['floor'],old['case'],k)
        series = dict(zip(names,(old['scores']['frozen'],old['scores']['control'],old['scores']['paired'],
                                 new['scores']['control'],new['scores']['paired'])))
        cases.append(dict(floor=old['floor'], entry=old['entry'], case=old['case'], results=series))
    floors = dict(held_low_friction='低摩擦',nominal='名义硬地',held_high_friction='高摩擦')
    entries = dict(straight='静止起步',gait='稳定步态接管')
    groups = []
    lines = ['# 六节机器人 A1700 配对复盘', '',
             '两支各自恢复 A1300，继续 400 轮、78,643,200 步。自 A1200 各累计 500 轮、98,304,000 步。',
             '每种地面一个静止起步、四个稳定混合步态相位。跨轮核对分叉状态与 A1200 原始轨迹哈希。',
             '未到两米的回合计入到达率。横偏按已达两米样本统计，保留有效分母。',
             '数值为工况内中位数。相对差按同一工况逐一配对后取中位数。', '',
             '| 地面 | 进入方式 | 节点 | 两米到达 | 两米横偏 mm | 后段净转角 °/m | 前速 MAE mm/s |',
             '| --- | --- | --- | ---: | ---: | ---: | ---: |']
    for ground in floors:
        for entry in entries:
            selected = [r for r in cases if r['floor']==ground and r['entry']==entry]
            levels = {}
            for name in names:
                scores = [r['results'][name] for r in selected]
                level = dict(reached_2m=sum(s['reached_2m'] for s in scores),total=len(scores),
                             guards=sum(bool(s['failure']) for s in scores),
                             metrics={k:summarize(scores,k) for k in metrics})
                levels[name] = level
                values = level['metrics']
                lines.append(f"| {floors[ground]} | {entries[entry]} | {name} | {level['reached_2m']}/{len(scores)} | "
                             f"{fmt(values['peak_first2m_mm']['median'])} | {fmt(values['yaw_after6_deg_per_m']['median'])} | "
                             f"{fmt(values['speed_mae_mm_s']['median'])} |")
            pairs = {}
            for left,right in ((names[2],names[1]),(names[4],names[3]),(names[4],names[2]),(names[4],names[0])):
                deltas = [{k:matched.diff(r['results'][left][k],r['results'][right][k]) for k in metrics}
                          for r in selected]
                pairs[left+' 减 '+right] = {k:summarize(deltas,k) for k in metrics}
            groups.append(dict(floor=ground,entry=entry,levels=levels,paired_deltas=pairs))
    lines += ['', '## 同轮差值与关键回归', '',
              '净偏航支减原奖励支。绝对转角和横偏的负值代表误差下降。', '',
              '| 地面 | 进入方式 | A1300 横偏差 mm | A1700 横偏差 mm | A1700 绝对净转角差 °/m | A1700 前速 MAE 差 mm/s |',
              '| --- | --- | ---: | ---: | ---: | ---: |']
    for group in groups:
        early,late = list(group['paired_deltas'].values())[:2]
        values = [early['peak_first2m_mm'],late['peak_first2m_mm'],
                  late['abs_yaw_after6_deg_per_m'],late['speed_mae_mm_s']]
        lines.append(f"| {floors[group['floor']]} | {entries[group['entry']]} | "
                     +" | ".join(fmt(v['median']) for v in values)+" |")
    final_score = load(out/'comparison.json')
    lines += ['', '两米到达率与前速辨别是否靠减速变直。按既有协议记录速度 MAE 退化超过 5 mm/s 的样本。',
              '100/130 档、左右持续转向、反拨回中、停车和管道的逐项证据见 straight-cases.csv 和 regression-cases.csv。']
    for arm in ('control','paired'):
        regression = final_score['regression'][arm]
        lines += ['', f"- {arm} 标准管 36 秒整机通过 {regression['pipe_standard']['passed']}/15，"
                  f"45 秒 {regression['pipe_standard_45s']['passed']}/15，"
                  f"自然地形 {regression['natural_pass']}/{regression['natural_total']}。"]
    (out/'A1700-配对复盘.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (out/'milestone-comparison.json').write_text(json.dumps(dict(
        training=provenance['training'],by_ground_and_entry=groups,cases=cases,
        regressions=final_score['regression']),indent=2,allow_nan=False)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
