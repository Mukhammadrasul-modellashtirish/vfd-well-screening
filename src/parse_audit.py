import re, sys, json
import pandas as pd

lines = open(sys.argv[1], encoding='utf-8-sig').read().split('\n')
out = sys.argv[2]

def cell(s):
    return s.strip().lstrip('|').strip()

def num(s):
    s = cell(s).replace(' ', '').replace(',', '.')
    try:
        return float(s)
    except ValueError:
        return None

def block(start_pat, stop_pat, ncols):
    i0 = next(i for i, l in enumerate(lines) if re.search(start_pat, l))
    rows, i = [], i0 + 1
    while i < len(lines) and not re.search(stop_pat, lines[i]):
        name = cell(lines[i])
        vals = [num(x) for x in lines[i + 1:i + 1 + ncols]]
        if name and num(lines[i]) is None and all(v is not None for v in vals):
            rows.append([name] + vals)
            i += 1 + ncols
        else:
            i += 1
    return rows

months = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
m24 = pd.DataFrame(block(r'^2\.5\.1-jadval', r'^Ushbu jadvalda 2024', 12), columns=['well'] + months)
m24['total'] = m24[months].sum(axis=1)
m24.to_csv(f'{out}/wells_monthly_2024.csv', index=False)

# 2.2.1 annual 2022-2024 per well
ann = pd.DataFrame(block(r'^2\.2\.1-jadval', r'^§2\.3', 3), columns=['well', 'y2022', 'y2023', 'y2024'])
ann.to_csv(f'{out}/wells_annual_2022_2024.csv', index=False)

# 2.7.1 kWh, m3, ratio (rows start with index line "N.")
i0 = next(i for i, l in enumerate(lines) if l.startswith('2.7.1-jadval'))
rows = []
for i in range(i0, len(lines) - 4):
    if re.match(r'^\s*\|?\s*\d+\.\s*$', lines[i]):
        name = cell(lines[i + 1]); a, b, c = (num(x) for x in lines[i + 2:i + 5])
        if a is not None:
            rows.append([name, a, b, c])
    if lines[i].startswith('Umuman olganda, ishlab chiqarish'):
        break
sp = pd.DataFrame(rows, columns=['well', 'kwh', 'm3', 'kwh_per_m3'])
sp.to_csv(f'{out}/wells_specific.csv', index=False)

# district monthly totals (thousand kWh) 2021-2025
dist = {}
for tab, yr in [('2.9.1', 2025), ('2.9.2', 2024), ('2.9.3', 2023), ('2.9.4', 2022), ('2.9.5', 2021)]:
    i0 = next(i for i, l in enumerate(lines) if l.startswith(f'{tab}-jadval'))
    seg = lines[i0:i0 + 40]
    vals = {}
    uz = ['Yanvar','Fevral','Mart','Aprel','May','Iyun','Iyul','Avgust','Sentyabr','Oktyabr','Noyabr','Dekabr']
    for j, l in enumerate(seg):
        c = cell(l)
        if c in uz:
            v = num(seg[j + 1]) if j + 1 < len(seg) else None
            vals[months[uz.index(c)]] = v
    dist[yr] = vals
pd.DataFrame(dist).T.reindex(columns=months).to_csv(f'{out}/district_monthly_mwh.csv')

print('monthly2024 wells:', len(m24), 'sum kWh:', m24.total.sum())
print(m24.sort_values('total', ascending=False).head(12).to_string())
print('annual rows:', len(ann)); print(ann.head(8).to_string())
print('specific rows:', len(sp)); print(sp.kwh_per_m3.round(3).value_counts().head())
print(pd.DataFrame(dist).T.reindex(columns=months))
