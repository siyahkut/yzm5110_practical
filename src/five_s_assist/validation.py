import json
from collections import Counter
from .paths import repo_path

def load_json(path):
    return json.loads(repo_path(path).read_text(encoding='utf-8'))

def validate(path, check_images=True):
    catalog = {q['id']: q for q in load_json('configs/questions.json')}
    errors, counts, seen, groups, images = [], Counter(), set(), {}, {}
    with repo_path(path).open(encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            if not line.strip(): continue
            try:
                r = json.loads(line)
                for key in ('sample_id','scene_group','image','workspace_id','requirement_revision','question_id','requirements','split','applicable','observable','compliant','annotation_note'):
                    if key not in r: raise ValueError(f'Missing {key}')
                for key in ('sample_id','scene_group','image','workspace_id','requirement_revision','annotation_note'):
                    if not isinstance(r[key],str) or not r[key].strip(): raise ValueError(f'Invalid {key}')
                if r['sample_id'] in seen: raise ValueError('Duplicate sample_id')
                seen.add(r['sample_id'])
                q = catalog[r['question_id']]
                split = r['split']
                if split not in ('train','val','test'): raise ValueError('Invalid split')
                if groups.setdefault(r['scene_group'],split)!=split: raise ValueError('Scene group leakage')
                p = repo_path(r['image'])
                if not p.is_relative_to(repo_path('data/images')): raise ValueError('Image must be in data/images')
                if images.setdefault(p,split)!=split: raise ValueError('Image leakage')
                if check_images and not p.is_file(): raise ValueError(f'Image missing: {r["image"]}')
                a,o,c = r['applicable'],r['observable'],r['compliant']
                if not isinstance(a,bool): raise ValueError('applicable must be boolean')
                if not isinstance(r['requirements'],dict): raise ValueError('requirements must be object')
                if not a:
                    if o is not None or c is not None: raise ValueError('N/A labels must be null')
                    label = 'not_applicable'
                else:
                    if q['requirement_key'] not in r['requirements']: raise ValueError('Missing relevant requirement')
                    if not isinstance(o,bool): raise ValueError('observable must be boolean')
                    if o and not isinstance(c,bool): raise ValueError('observable requires boolean compliant')
                    if not o and c is not None: raise ValueError('unobservable requires null compliant')
                    if o and not q['single_image_supported']: raise ValueError('Temporal criterion requires history; excluded from single-image task')
                    label = 'insufficient_evidence' if not o else 'compliant' if c else 'non_compliant'
                counts[(split,label)] += 1
            except (ValueError, KeyError, TypeError) as e:
                errors.append(f'Line {n}: {e}')
    return errors, counts
