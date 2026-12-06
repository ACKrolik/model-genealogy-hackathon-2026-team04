"""Read-only tokenizer/render samples for Anna's format audit. No labels."""
import json, pathlib, shutil, sys
from common import ROOT, cfg, all_students
from transformers import AutoTokenizer
import score_likelihood_latest as sl

out = ROOT / 'outputs/anna_runs/r6/format_samples'
out.mkdir(parents=True, exist_ok=True)
students = {s['name']: s for s in all_students(cfg())}
teacher_rows = [json.loads(l) for l in (ROOT/'data/teacher_outputs/large.jsonl').read_text().splitlines()]
r = next(r for r in teacher_rows if r.get('reasoning') and r.get('response') and not r['response'].startswith('<<ERROR'))
for name in ['d0f25bd6', '5ea7dcfd', '62760775', '9a2b75d6', '13b7febb']:
    s = students[name]
    path = pathlib.Path.home()/'wo-models'/name if s.get('weights_only') else next((pathlib.Path('/var/cache/genealogy-hackathon/hub')/('models--'+s['path'].replace('/', '--'))/'snapshots').glob('*'))
    dest=out/name; dest.mkdir(exist_ok=True)
    tok=AutoTokenizer.from_pretrained(str(path), trust_remote_code=True, local_files_only=True)
    for filename in ['tokenizer_config.json', 'chat_template.jinja']:
        if (path/filename).exists(): shutil.copyfile(path/filename,dest/filename)
    if not (dest/'chat_template.jinja').exists():
        (dest/'chat_template.jinja').write_text(str(tok.chat_template or ''))
    rows=[json.loads(l) for l in (ROOT/'outputs/paper_b/gen'/f'{name}.jsonl').read_text().splitlines()]
    rows=[x for x in rows if x.get('cond')=='none'][:3]
    (dest/'generations.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
    native=sl.thinking_style(tok); resolved='think' if native=='none' else native
    render={}
    for label,style in [('native',native),('force_style_auto',resolved),('force_style_think','think')]:
        p,q=sl.build(tok,r['prompt'],r.get('reasoning'),r['response'],1300,'always',style)
        render[label]={'style':style,'prefix':tok.decode(p,skip_special_tokens=False),'completion':tok.decode(q,skip_special_tokens=False),'prefix_tokens':len(p),'completion_tokens':len(q)}
    (dest/'rendered.json').write_text(json.dumps({'student':name,'family':s.get('family'),'source':str(path),'teacher':'large','teacher_row':r,'native_style':native,'force_style_auto_resolves':resolved,'renderings':render},ensure_ascii=False,indent=2))
    print(name, s.get('family'), 'native',native,'resolved',resolved,'rows',len(rows),'raw_field',all('raw' in x for x in rows),flush=True)
