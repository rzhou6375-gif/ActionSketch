import hashlib
import ast
from pathlib import Path
import sys
import zipfile

root = Path(__file__).resolve().parent
f = Path(sys.argv[1])
assert hashlib.sha256(f.read_bytes()).hexdigest()=="00f806768829b6b95062d562d467fca811f6f322c48fac948999e52f6aaf33ea"
artifact=root / 'slow.pyz'
src=(root / 'slow.py').read_bytes()
compile(src,'__main__.py','exec')
with zipfile.ZipFile(f) as orig,zipfile.ZipFile(artifact,'w',compression=zipfile.ZIP_DEFLATED) as out:
    for name in orig.namelist():
        if name.startswith("modelscope_hub/") or "dist-info/" in name:
            data=orig.read(name)
            if name=="modelscope_hub/agent_idp.py":
                lines=data.decode().splitlines(True)
                imports=[l for l in lines if l.startswith("from cryptography.")]
                nodes=[n for n in ast.parse(data).body if isinstance(n,ast.FunctionDef) and n.name in {"generate_agent_key_pair","_normalise_private_jwk","sign_agent_token_request"}]
                assert len(imports)==2 and len(nodes)==3
                for node in reversed(nodes):
                    idx=node.body[1 if ast.get_docstring(node) else 0].lineno-1
                    lines[idx:idx]=["    "+l for l in imports]
                data=("# Packaging change: defer optional cryptography imports until the corresponding agent identity call.\n"+''.join(l for l in lines if l not in imports)).encode()
                compile(data,name,"exec")
            out.writestr(zipfile.ZipInfo(name, date_time=(2026,1,1,0,0,0)),data,compress_type=zipfile.ZIP_DEFLATED)
    out.writestr(zipfile.ZipInfo("__main__.py",date_time=(2026,1,1,0,0,0)),src,compress_type=zipfile.ZIP_DEFLATED)
print('pyz',artifact.stat().st_size,hashlib.sha256(artifact.read_bytes()).hexdigest(),flush=True)
