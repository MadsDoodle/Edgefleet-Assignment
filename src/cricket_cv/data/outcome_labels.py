"""Map source annotation fields into delivery outcomes."""

import json
import math
import re

def norm(x): return re.sub(r'[^a-z0-9]+','',str(x).lower())


def clean(x):
    return '' if x is None or (isinstance(x,float) and math.isnan(x)) else str(x).strip()


def as_dict(value):
    if isinstance(value,dict): return value
    if isinstance(value,str):
        try:
            parsed=json.loads(value)
            return parsed if isinstance(parsed,dict) else {}
        except (TypeError,ValueError): return {}
    return {}


def cric_label(row):
    validity,extra,boundary,wicket=map(norm,[row.get('delivery_validity',''),
        row.get('extras_type',''),row.get('boundary',''),row.get('wicket','')])
    if wicket not in ('no','false','0'): return None
    if validity in ('noball','invalid','unknown',''): return None
    if validity=='wide': return 'wide'
    if validity!='legal': return None
    if extra in ('legbye','legbyes'): return 'legbye'
    if extra not in ('none','noextras','no',''): return None
    # Explicit blank extra value is not reliable; require a checked 'None' in metadata.
    if clean(row.get('extras_type'))=='': return None
    if boundary in ('four','4'): return 'four'
    if boundary in ('six','6'): return 'six'
    if boundary not in ('none','no','noboundary'): return None
    return 'normal'


def delivery_label(value):
    response=as_dict(value)
    outcome=clean(response.get('outcome')) if response else clean(value)
    x=outcome.lower().strip()
    if re.search(r'\b(no[ -]?ball|wicket|lbw|out|dismissed|dead ball|run out)\b',x): return None
    if re.search(r'\bleg[ -]?byes?\b',x): return 'legbye'
    if re.search(r'\bwides?\b',x): return 'wide'
    if re.search(r'\bbyes?\b|\bextras?\b|\bpenalt',x): return None
    if re.fullmatch(r'(?:six|6)(?:\s+runs?)?|(?:boundary\s*[-:]?\s*)?(?:six|6)\s*boundary',x): return 'six'
    if re.fullmatch(r'(?:four|4)(?:\s+runs?)?|(?:boundary\s*[-:]?\s*)?(?:four|4)\s*boundary',x): return 'four'
    if re.fullmatch(r'[0-3](?:\s+runs?)?|dot\s*ball|no\s*runs?|single|double|triple',x): return 'normal'
    return None
