"""Local checkpoint verification and a read-only toy inventory demonstration."""
import argparse, sqlite3, re
import torch
from src.baselines.train_baselines import reload_model, get_manifest
from src.baselines.models import encode
from src.data_pipeline import ROOT

def best_model():
    return max(get_manifest(),key=lambda n:get_manifest()[n]['best_val_macro_f1'])

def predict(text,model,tok,c,vocab,labels,device):
    ids,mask=encode([text],c,vocab,tok)
    with torch.inference_mode(): p=model(ids.to(device),mask.to(device)).softmax(-1)[0].cpu()
    inv={v:k for k,v in labels.items()}; return inv[int(p.argmax())],float(p.max())

def setup_inventory():
    db=ROOT/'data/demo_inventory.sqlite'; con=sqlite3.connect(db)
    con.execute('CREATE TABLE IF NOT EXISTS menu (name TEXT PRIMARY KEY, price INTEGER, stock INTEGER)')
    con.executemany('INSERT OR IGNORE INTO menu VALUES (?,?,?)',[('zinger burger',450,12),('chicken pizza',950,0),('cheese fries',350,8)])
    con.commit(); return con

def respond(text,intent,confidence,con):
    if confidence<0.60: return 'Please clarify your question or contact support.'
    if intent in ('check_item_availability','check_item_price'):
        names=[r[0] for r in con.execute('SELECT name FROM menu')]; matches=[n for n in names if re.search(r'\b'+re.escape(n)+r'\b',text.lower())]
        if len(matches)!=1: return 'Please specify one menu item.'
        name,price,stock=con.execute('SELECT name,price,stock FROM menu WHERE name=?',(matches[0],)).fetchone()
        if intent=='check_item_availability': return f'{name.title()} is '+('available.' if stock>0 else 'currently out of stock.')
        return f'{name.title()} costs PKR {price}.'
    return f'Intent recognized: {intent}. Production backend integration is not yet implemented.'

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',default=None); p.add_argument('--query',default=None); a=p.parse_args(); n=a.model or best_model(); args=reload_model(n); con=setup_inventory()
    queries=[a.query] if a.query else ['Is zinger burger in stock right now?','How much is cheese fries?','Is chicken pizza sold out?','Where is my order?','What offers do you have today?']
    for q in queries:
        label,confidence=predict(q,*args); print(f'Query: {q}\nIntent: {label} | Confidence: {confidence:.3f}\nDemo response: {respond(q,label,confidence,con)}\n')
    con.close()
if __name__=='__main__': main()
