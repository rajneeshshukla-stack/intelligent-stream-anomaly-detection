import pathlib,json,hashlib
root=pathlib.Path(__file__).parent
m=json.loads((root/'original_data_manifest.json').read_text())
for item in m:
 p=root/'data'/item['file']
 assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'],p
print('All 18 original input SHA-256 hashes match.')
