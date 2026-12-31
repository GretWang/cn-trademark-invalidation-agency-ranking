#!/usr/bin/env python3
"""Rebuild trademark invalidation rankings from a history XLSX export."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unicodedata

import numpy as np
import pandas as pd

from party import seq


def prepare(source, staging):
    raw = pd.read_excel(source, dtype=str, keep_default_na=False, sheet_name='商标无效宣告请求')
    raw['case_number'] = raw.case_number.map(lambda value: ''.join(unicodedata.normalize('NFKC', value).split()))
    if raw.case_number.eq('').any() or not raw.cause_sum.str.contains('无效宣告请求', regex=False).all():
        raise ValueError('存在空案号或非商标无效宣告请求记录')
    result = raw.result.map(lambda value: ' '.join(seq(value)) or value)
    clean = result.str.replace('“[^”]*”', '', regex=True)
    win = clean.str.contains(r'予以(?:无效宣告|宣告无效|无效)|(?:无效宣告理由|无效宣告请求)成立')
    loss = clean.str.contains(r'予以维持|驳回|(?:理由|请求)(?:均|亦)?(?:不|不能)成立')
    partial = clean.str.contains(r'部分成立|部分予以维持')
    procedural = clean.str.contains(r'终止审理|予以结案|不予受理|视为撤回|准予撤回')
    raw['outcome'] = np.select(
        [procedural, (win & loss) | partial, win, loss],
        ['procedural', 'partial', 'win', 'loss'],
        default='unknown',
    )
    raw['res_text'] = result
    raw['dt'] = pd.to_datetime(raw.verdict_date, format='mixed').dt.strftime('%Y-%m-%d')
    if raw.dt.isna().any():
        raise ValueError('存在缺失裁定日期')
    raw['reg'] = raw.trademark.map(lambda value: '|'.join(sorted(set(seq(value)))))
    raw['priority'] = raw.outcome.map({'unknown': 0, 'procedural': 1, 'win': 2, 'loss': 2, 'partial': 2})
    fields = ['plaintiff', 'plaintiff_lawfirm', 'defendant', 'defendant_lawfirm',
              'claim', 'law', 'trademark_evidence', 'filing_date']
    raw['coverage'] = raw[fields].ne('').sum(axis=1)
    conflicts = raw[raw.priority.eq(2)].groupby('case_number').outcome.nunique().gt(1)
    unique = (raw.sort_values(['priority', 'dt', 'coverage'], ascending=False, kind='stable')
              .drop_duplicates('case_number').copy())
    unique.loc[unique.case_number.isin(conflicts[conflicts].index), 'outcome'] = 'unknown'
    cases = unique[unique.outcome.ne('procedural')].sort_values(['dt', 'case_number'])
    scored = cases[cases.outcome.ne('unknown')]
    cases.drop(columns=['priority', 'coverage']).to_csv(staging / 'cases.csv', index=False)
    meta = dict(source=source.name, raw=len(raw), dup=len(raw) - len(unique),
                conflicts=int(conflicts.sum()), proc=len(unique) - len(cases),
                unknown=len(cases) - len(scored), valid=len(scored),
                min=scored.dt.min(), max=scored.dt.max(),
                outcome=scored.outcome.value_counts().to_dict())
    (staging / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(meta, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--previous-cases', type=Path,
                        help='上一期已清洗 cases.csv；使用同一新版算法重算后生成名次和档位变化')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    scripts = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(dir=args.output) as directory:
        staging = Path(directory)
        prepare(args.source, staging)
        if args.previous_cases:
            previous = pd.read_csv(args.previous_cases, dtype=str, keep_default_na=False)
            required = {'case_number', 'outcome', 'verdict_date', 'plaintiff', 'plaintiff_lawfirm',
                        'defendant', 'defendant_lawfirm'}
            missing = required - set(previous.columns)
            if missing:
                raise ValueError(f'上一期 cases.csv 缺少字段: {sorted(missing)}')
            previous = previous[previous.outcome.isin(['win', 'loss', 'partial'])].copy()
            if previous.case_number.duplicated().any():
                raise ValueError('上一期 cases.csv 存在重复案号')
            previous.to_csv(staging / 'previous_cases.csv', index=False)
        for name, options in [
            ('agencies', [str(staging)]),
            ('party', ['--input', str(staging / 'cases.csv'), '--outdir', str(staging)]),
            ('party_tiers', [str(staging)]),
            ('party_tiers', [str(staging), '--organizations']),
        ]:
            subprocess.run([sys.executable, str(scripts / f'{name}.py'), *options], check=True)
        for workbook in staging.glob('*.xlsx'):
            os.replace(workbook, args.output / workbook.name)
        os.replace(staging / 'meta.json', args.output / '样本核验.json')
        if not args.previous_cases:
            current = pd.read_csv(staging / 'cases.csv', dtype=str, keep_default_na=False)
            current[current.outcome.isin(['win', 'loss', 'partial'])].to_csv(
                args.output / '第1期_cases快照.csv', index=False)


if __name__ == '__main__':
    main()
