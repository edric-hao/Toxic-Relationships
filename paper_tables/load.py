import json,statistics as st,os
import os; R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','analysis_code','results')
SZ=['8m','35m','150m','650m']
def J(p): return json.load(open(p))
def geom(m,pool='mean',hom=False):
    d='geometry_hom' if hom else 'geometry'
    p=f'{R}/analysis/{d}/esm2_{m}/geometry_{pool}.json'
    return J(p) if os.path.exists(p) else None
def stats(m,pool='mean',hom=False):
    d='stats_hom' if hom else 'stats'
    p=f'{R}/analysis/{d}/esm2_{m}/stats_{pool}.json'
    return J(p) if os.path.exists(p) else None
def base(m): return J(f'{R}/analysis/baselines_esm2_{m}.json')
def d5(m): return J(f'{R}/analysis/dataset5/esm2_{m}/esm2_{m}_d5_results.json')
def seeds(): return J(f'{R}/seed_variance.json')
