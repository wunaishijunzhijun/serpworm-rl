"""Verify and compare the stopped six-segment checkpoint against net-yaw A1200."""
import csv
import json
import math
from pathlib import Path
from statistics import median
import tarfile


OUT = Path(__file__).resolve().parent
REF = OUT.parents[1] / 'A700-net-yaw-A1200'
STOP = OUT.parent / 'manual-stop-dec07'
ARMS = ('control', 'paired')
KEYS = ('max_abs_lateral_first_2m_mm', 'net_yaw_deg_per_m_steady',
        'projected_speed_mae_mm_s', 'time_to_2m_s', 'lateral_40s_mm')
GAITS = {'mixed', 'snake', 'extension_dominant'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def aggregate(values):
    values = [value for value in values if value is not None]
    return median(values) if values else None


def same(left, right):
    if left is None or right is None:
        return left is right
    return math.isclose(left, right, rel_tol=0., abs_tol=1e-7)


def archived_formal():
    archive = REF / 'export-dec07' / 'evaluation-native.tar.gz'
    with tarfile.open(archive, 'r|gz') as raw:
        return {m.name.removeprefix('./'): json.load(raw.extractfile(m))
                for m in raw if m.name.endswith('/summary.json')
                and m.name.removeprefix('./').startswith(('straight/', 'gait/'))}


def directions(stop_hash):
    data = []
    original = archived_formal()
    base_hash = read(REF/'evaluation-new-r1200'/'provenance.json')['checkpoint_sha256'][2]
    for suite in ('holdout','formal'):
        files = sorted((OUT/suite).glob('*/*/summary.json'))
        assert len(files)==(6 if suite=='holdout' else 8)
        for path in files:
            rel = path.relative_to(OUT/suite)
            entry, floor = rel.parts[:2]
            now = read(path)
            old = read(REF/'independent-holdout'/rel) if suite=='holdout' else original[rel.as_posix()]
            assert now['actual_solver']==old['actual_solver']=='fused_cuda'
            assert now['checkpoint_sha256']==[old['checkpoint_sha256'][0],base_hash,stop_hash]
            inputs = {a:{r['case']:r for r in now['rows'] if r['arm']==a} for a in ARMS}
            previous = {r['case']:r for r in old['rows'] if r['arm']=='paired'}
            assert inputs['control'].keys()==inputs['paired'].keys()==previous.keys()
            for case,left in inputs['control'].items():
                right = inputs['paired'][case]
                origin = previous[case]
                if left['paired_state'] is not None:
                    assert left['paired_state']==right['paired_state']==origin['paired_state'], (suite,rel,case)
                assert left['floor_mu']==right['floor_mu']==origin['floor_mu']
                assert left['failure']==origin['failure']
                lhs,rhs,ref = (r.get('straight') or {} for r in (left,right,origin))
                assert lhs.get('reached_2m')==ref.get('reached_2m')
                for key in KEYS:
                    assert same(lhs.get(key),ref.get(key)), (suite,rel,case,key,lhs.get(key),ref.get(key))
                prefix = (left.get('gait') or {}).get('prefix',{}).get('gait')
                data.append(dict(suite=suite,entry=entry,floor=floor,mu=left['floor_mu'],case=case,
                    speed=left['speed_mm_s'],prefix=prefix,state_verified=left['paired_state'] is not None,
                    control_recenter=left.get('recenter'),paired_recenter=right.get('recenter'),
                    control=lhs,paired=rhs,control_failure=left['failure'],paired_failure=right['failure']))
    return data


def regression():
    with (REF/'evaluation-new-r1200'/'regression-cases.csv').open(encoding='utf-8') as f:
        old = [r for r in csv.DictReader(f) if r['arm']=='paired']
    old_by_case = {(r['suite'],r['track']):r for r in old}
    raw = OUT/'regression'
    assert read(raw/'extension_verification.json')['actual_solver']=='fused_cuda'
    inputs = [('formal_open','formal/open_summary.json'),('long_open','long/open_summary.json'),
              ('speed_step','speed-step/open_summary.json')]
    for key in ('pipe_standard','pipe_offset_minus20','pipe_offset_plus20','pipe_standard_45s'):
        root = raw if key.endswith('_45s') else raw/'formal'
        inputs.append((key,root/key/'eval_v6_summary.json'))
    result = {}
    for suite, file in inputs:
        doc = read(raw/file)
        assert doc.get('plate_solver_actual',doc.get('plate_solver'))=='fused_cuda' and doc['seed']==907
        records = {}
        fields = ('exited_pipe','exit_time_s','outlet_crossed_plate_count') if suite.startswith('pipe') else (
                   'command_wz_rad_s','mean_wz_rad_s','wz_mae_rad_s','vx_mae_mm_s','terrain','dynamic')
        fields = ('failed',*fields)
        for candidate in doc['results']:
            track = candidate['track']
            previous = old_by_case[suite,track]
            def parse(v):
                if isinstance(v,str):
                    if not v:
                        return None
                    if v in ('True','False'):
                        return v=='True'
                    return json.loads(v)
                return v
            records[track] = {a:{k:parse(row.get(k)) for k in fields}
                              for a,row in zip(ARMS,(previous,candidate))}
        assert len(records)==sum(r['suite']==suite for r in old)
        result[suite] = records
    return result


def write_report(cases, reg, stop):
    def fmt(v):
        return '—' if v is None else f'{v:.1f}'
    lines = ['# 六节机器人 A1991 停训验收','',
             f"正式在 A{stop['rollout']} 停训，新增 {stop['added_steps']:,} 环境步。"
             '候选为停训 A1991，对照为本轮的起点新净偏航 A1200。固定物理求解器 fused_cuda。',
             '已核对配对分叉状态，并复核本次 A1200 对照与之前归档结果的一致性。',
             '表中首两米最大横偏按到达样本统计，未达单列。接管汇总仅使用已识别周期步态的前缀。',
             '两组高摩擦的 70 档直行均改善，低摩擦及名义地面的部分工况回退。'
             '这次比较能评估续训后的权重，新增轮次与采样改动的贡献仍需同预算配对来分辨。',
             '', '## 70 mm/s 零转向', '',
             '| 测试集 | 摩擦 | 进入方式 | 两米到达 A1200 → A1991 | 最大横偏 mm | 绝对净转角 °/m | 前速 MAE mm/s |',
             '| --- | ---: | --- | --- | --- | --- | --- |']
    for suite in ('formal','holdout'):
        for mu in sorted({r['mu'] for r in cases if r['suite']==suite}):
            for entry,label in (('straight','静止起步'),('gait','稳定步态接管')):
                group = [r for r in cases if r['suite']==suite and r['entry']==entry
                         and r['mu']==mu and r['speed']==70 and (entry=='straight' or r['prefix'] in GAITS)]
                if not group:
                    continue
                label = {'held_left_entry':'左转后回中','held_right_entry':'右转后回中'}.get(group[0]['floor'],label)
                score = []
                for arm in ARMS:
                    vals=[r[arm] for r in group]
                    hit=sum(bool(v.get('reached_2m')) for v in vals)
                    yaw=[abs(v['net_yaw_deg_per_m_steady']) if v.get('net_yaw_deg_per_m_steady') is not None
                         else None for v in vals]
                    score.append([f'{hit}/{len(vals)}',fmt(aggregate([v.get(KEYS[0]) for v in vals])),
                                  fmt(aggregate(yaw)),fmt(aggregate([v.get(KEYS[2]) for v in vals]))])
                diff = [' → '.join(s) for s in zip(*score)]
                lines.append(f"| {suite} | {mu:.4f} | {label} | "+" | ".join(diff)+" |")
    lines += ['', '回中场景需先达到原评测的收转条件，再计两米直行。表中两条 70 档回中两支都未在窗口内确认收转。',
              '', '## 100 与 130 mm/s 直行补测', '',
              '横偏差按成对已达场景计算，负值代表 A1991 更直。',
              '', '| 测试集 | 指令 mm/s | 两米到达 A1200 → A1991 | 横偏改善的场景 | 横偏差中位数 mm |',
              '| --- | ---: | --- | ---: | ---: |']
    for suite in ('formal','holdout'):
        for speed in (100,130):
            group = [r for r in cases if r['suite']==suite and r['speed']==speed]
            hits = [sum(bool(r[a].get('reached_2m')) for r in group) for a in ARMS]
            diffs = [r['paired'][KEYS[0]]-r['control'][KEYS[0]] for r in group
                     if all(r[a].get('reached_2m') for a in ARMS)]
            lines.append(f"| {suite} | {speed} | {hits[0]}/{len(group)} → {hits[1]}/{len(group)} | "
                         f"{sum(d<0 for d in diffs)}/{len(diffs)} | {fmt(aggregate(diffs))} |")
    lines += ['', '## 管道与自然地形', '']
    for suite in ('pipe_standard','pipe_standard_45s','pipe_offset_minus20','pipe_offset_plus20'):
        rows = list(reg[suite].values())
        rates = [sum(bool(r[a]['exited_pipe']) for r in rows) for a in ARMS]
        lines.append(f'- {suite} 整机出管 {rates[0]}/{len(rows)} → {rates[1]}/{len(rows)}。')
    natural = [p for p in reg['formal_open'].values() if p['control']['terrain']]
    rates = [sum(not r[a]['failed'] for r in natural) for a in ARMS]
    lines.append(f'- 自然地形完成 {rates[0]}/{len(natural)} → {rates[1]}/{len(natural)}。')
    lines += ['', '## 主动转向、回中和停车', '',
              '| 反拨场景 | 阶段 | 实际稳态转速 rad/s | 进入转速带 s | 停车路径 mm |',
              '| --- | --- | --- | --- | --- |']
    for track in ('hard_profile_+1','hard_profile_-1'):
        rows = reg['long_open'][track]
        for index,(a,b) in enumerate(zip(rows['control']['dynamic'],rows['paired']['dynamic'],strict=True)):
            if index<2:
                continue
            label='停车' if a['stop'] else '回中' if a['command_wz_rad_s']==0 else f"{a['command_wz_rad_s']:+.2f}"
            mean = ' → '.join(f"{p['mean_wz_rad_s']:+.3f}" if p.get('mean_wz_rad_s') is not None else '—' for p in (a,b))
            settle=' → '.join(fmt(p.get('wz_response_s')) for p in (a,b))
            stop_path=' → '.join(fmt(p.get('stop_path_mm')) for p in (a,b))
            lines.append(f'| {track} | {label} | {mean} | {settle} | {stop_path} |')
    (OUT/'A1991-停训验收.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    stop = read(STOP/'stop-verification.json')
    assert stop['rollout']==1991
    for name in ('matched','regression'):
        assert (OUT/f'{name}.exit').read_text().strip()=='0'
    cases = directions(stop['sha256'])
    assert len(cases)==103
    reg = regression()
    result=dict(stop=stop,direction_cases=cases,regression=reg)
    (OUT/'verified-comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    write_report(cases,reg,stop)


if __name__=='__main__':
    main()
