import argparse
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from urllib.parse import parse_qs, unquote, urlsplit
import webbrowser

from handwriting_data import read_jsonl, safe_path, write_jsonl


PAGE = '''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Разметка рукописных символов</title>
<style>body{font:16px Segoe UI,sans-serif;background:#15121c;color:#eee;margin:24px}header{position:sticky;top:0;background:#15121c;padding:12px;z-index:2}button,input,select{font:inherit;padding:8px;background:#292034;color:#eee;border:1px solid #745590;border-radius:4px}button{cursor:pointer}article{padding:14px;margin:12px 0;background:#241d2e;border-radius:8px}img{display:block;max-width:100%;background:white;margin:10px 0;image-rendering:auto}input.text{width:min(600px,90%)}small{color:#baaaca}.ok{border-left:5px solid #7bb694}.pending{border-left:5px solid #e7b576}#message{color:#d7baff}</style>
<header><b>Дословная разметка OCR</b><p>Пустая строка = пустое поле. Не исправляйте ответ по смыслу. Сохраняйте регистр, алфавит, запятые и минусы.</p>
<select id="pdf"></select> <input id="page" type="number" min="1" value="1" aria-label="Страница">
<button id="prev">←</button> <button id="next">→</button>
<label><input id="pending" type="checkbox">Только непроверенные</label> <span id="message"></span></header><main id="rows"></main>
<script>
let files=[];
const $=id=>document.getElementById(id);
async function load(){
const q=new URLSearchParams({pdf:$('pdf').value,page:$('page').value});
const data=await fetch('/api/rows?'+q).then(r=>r.json());
$('rows').replaceChildren();
for(const row of data.rows){
 if($('pending').checked&&['visual','legacy_reviewed','reviewed'].includes(row.status))continue;
 const card=document.createElement('article');card.className=['visual','legacy_reviewed','reviewed'].includes(row.status)?'ok':'pending';
 const title=document.createElement('b');title.textContent=row.field+' · '+row.status;card.append(title);
 const img=document.createElement('img');img.src='/image/'+row.image.split('/').map(encodeURIComponent).join('/');card.append(img);
 const input=document.createElement('input');input.className='text';input.value=row.text??row.proposal??'';input.setAttribute('aria-label',row.field);card.append(input);
 const note=document.createElement('small');note.textContent=' OCR: '+row.proposal+' · выделено символов: '+row.symbols.length+(row.segmentation_issue?' · проверьте нарезку':'');card.append(note);
 const details=document.createElement('details');const summary=document.createElement('summary');summary.textContent='Метки отдельных символов (необязательно)';details.append(summary);
 const cells=document.createElement('input');cells.className='text';cells.value=row.cells?JSON.stringify(row.cells):'';cells.placeholder='Например: ["1", null, "7"]';details.append(cells);card.append(details);
 const buttons=document.createElement('p');card.append(buttons);
 async function save(status){let labels=null;try{labels=cells.value.trim()?JSON.parse(cells.value):null}catch(e){$('message').textContent='Неверный JSON меток символов';return}const r=await fetch('/api/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:row.id,text:status==='ambiguous'?null:input.value,status,cells:labels})});if(!r.ok){$('message').textContent=await r.text();return} $('message').textContent='Сохранено на диск';card.className=status==='reviewed'?'ok':'pending';title.textContent=row.field+' · '+status;}
 for(const [label,status] of [['Подтвердить','reviewed'],['Неразборчиво — исключить','ambiguous']]){const b=document.createElement('button');b.textContent=label;b.onclick=()=>save(status);buttons.append(b)}
 $('rows').append(card);
}
$('message').textContent=data.counts;
}
fetch('/api/files').then(r=>r.json()).then(data=>{files=data;for(const f of data){const o=document.createElement('option');o.value=f.pdf;o.textContent=f.pdf;$('pdf').append(o)}load()});
$('pdf').onchange=()=>{$('page').value=1;load()};$('page').onchange=load;$('pending').onchange=load;
$('prev').onclick=()=>{$('page').value=Math.max(1,Number($('page').value)-1);load()};
$('next').onclick=()=>{const f=files.find(f=>f.pdf===$('pdf').value);$('page').value=Math.min(f.pages,Number($('page').value)+1);load()};
</script></html>'''


def main():
    parser = argparse.ArgumentParser(description='Локальная проверка разметки с сохранением на диск; Ctrl+C — остановка.')
    parser.add_argument('--dataset', type=Path, default=Path('data/processed/handwriting/annotations.jsonl'))
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    rows = read_jsonl(args.dataset)
    by_id = {r['id']: r for r in rows}
    lock = threading.Lock()
    backup = args.dataset.with_suffix('.before-review.jsonl')
    if not backup.exists():
        backup.write_bytes(args.dataset.read_bytes())

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, data, kind='application/json; charset=utf-8', status=200):
            body = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == '/':
                self.respond(PAGE.encode(), 'text/html; charset=utf-8')
            elif url.path == '/api/files':
                self.respond([dict(pdf=p, pages=max(r['page'] for r in rows if r['pdf'] == p)) for p in sorted({r['pdf'] for r in rows})])
            elif url.path == '/api/rows':
                params = parse_qs(url.query)
                with lock:
                    selected = [dict(r) for r in rows if r['pdf'] == params.get('pdf', [''])[0] and str(r['page']) == params.get('page', [''])[0]]
                self.respond(dict(rows=selected, counts=str(dict(Counter(r['status'] for r in selected)))))
            elif url.path.startswith('/image/'):
                try:
                    image = safe_path(args.dataset.parent, unquote(url.path[7:]))
                    if image.suffix != '.png':
                        raise ValueError('Недопустимое изображение')
                    self.respond(image.read_bytes(), 'image/png')
                except ValueError:
                    self.respond(dict(error='Изображение недоступно'), status=404)
            else:
                self.respond(dict(error='Не найдено'), status=404)

        def do_POST(self):
            if self.path != '/api/save' or self.headers.get('Origin') not in (None, f'http://127.0.0.1:{args.port}'):
                self.respond(dict(error='Недопустимый запрос'), status=403)
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length < 10000:
                    raise ValueError('Размер запроса')
                payload = json.loads(self.rfile.read(length))
                if payload['status'] not in {'reviewed', 'ambiguous'}:
                    raise ValueError('Неверный статус')
                if payload['status'] == 'reviewed' and not isinstance(payload['text'], str):
                    raise ValueError('Текст должен быть строкой')
                with lock:
                    row = by_id[payload['id']]
                    if row['status'] == 'alignment_error':
                        raise ValueError('Сначала исправьте выделение поля и подготовьте датасет заново')
                    cells = payload.get('cells')
                    if cells is not None and (not isinstance(cells, list) or len(cells) != len(row['symbols']) or
                            any(c is not None and (not isinstance(c, str) or len(c) != 1) for c in cells)):
                        raise ValueError('Укажите по одной метке на выделенный символ, либо null')
                    row.update(text=payload['text'], status=payload['status'], cells=cells, label_source='local_review')
                    row['segmentation_issue'] = row['text'] is not None and len(row['text']) != len(row['symbols'])
                    write_jsonl(args.dataset, rows)
                self.respond(dict(ok=True))
            except (ValueError, KeyError, OSError) as exc:
                self.respond(dict(error=str(exc)), status=400)

    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    address = f'http://127.0.0.1:{args.port}'
    print(address, flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
