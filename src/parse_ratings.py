import re, sys
import pandas as pd

lines = open(sys.argv[1], encoding='utf-8-sig').read().split('\n')
out = sys.argv[2]
cell = lambda s: s.strip().lstrip('|').strip()

# Table "1-jadval Suv olish inshootlari" starts at second '1-jadval' occurrence
starts = [i for i, l in enumerate(lines) if l.strip() == '1-jadval']
i = starts[1]
end = next(j for j in range(i, len(lines)) if lines[j].startswith('2.1-rasm') or lines[j].startswith('§2.1'))
rows, cur = [], None
for l in lines[i:end]:
    c = cell(l)
    if re.fullmatch(r'\d+', c):
        if cur: rows.append(cur)
        cur = {'no': int(c), 'well': None, 'tp_kva': None, 'pump_kva': None}
    elif cur is not None:
        m_tp = re.match(r'TP\s*([\d,\.]+)', c)
        m_p = re.match(r'Nasos\s*([\d,\.]+)', c)
        if cur['well'] is None and not m_tp and not m_p:
            cur['well'] = c
        elif m_tp:
            cur['tp_kva'] = float(m_tp.group(1).replace(',', '.'))
        elif m_p:
            cur['pump_kva'] = float(m_p.group(1).replace(',', '.'))
if cur: rows.append(cur)
df = pd.DataFrame(rows)
df.to_csv(f'{out}/wells_ratings.csv', index=False)
print(len(df), 'wells;', df.pump_kva.notna().sum(), 'with pump rating')
print(df.pump_kva.value_counts(dropna=False))
print(df.to_string())
