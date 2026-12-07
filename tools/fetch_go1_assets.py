"""Fetch only required Go1 MuJoCo assets at Playground's pinned upstream revision."""
import base64
from hashlib import sha1, sha256
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import build_opener, ProxyHandler, Request

ROOT = Path('/file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum')
REVISION = '1b86ece576591213e2b666ebf59508454200ca97'
BASE = 'https://api.github.com/repos/google-deepmind/mujoco_menagerie'
TARGET = ROOT / 'vendor/mujoco_playground/mujoco_playground/external_deps/mujoco_menagerie'
RELEASE = build_opener(ProxyHandler({}))


def get_json(endpoint):
    request = Request(BASE + endpoint, headers={'User-Agent': 'go1-pinned-assets', 'Accept': 'application/vnd.github+json'})
    with RELEASE.open(request, timeout=40) as response:
        if not response.url.startswith(BASE):
            raise RuntimeError('Unexpected download origin')
        return json.load(response)


def download(item):
    path = TARGET / Path(item['path'])
    if not path.exists():
        for attempt in range(4):
            try:
                request = Request(BASE + '/git/blobs/' + item['sha'],
                                  headers={'User-Agent': 'go1-pinned-assets', 'Accept': 'application/vnd.github.raw+json'})
                with RELEASE.open(request, timeout=50) as response:
                    data = response.read()
                    if response.headers.get('Content-Type', '').startswith('application/json'):
                        data = base64.b64decode(json.loads(data)['content'])
                digest = sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
                if digest != item['sha']:
                    raise ValueError(f'Wrong upstream bytes: {path}')
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                print(f'Verified {item["path"]}: {len(data)} bytes', flush=True)
                break
            except Exception as error:
                if attempt == 3:
                    raise
                print(f'Retry {item["path"]}: {type(error).__name__}', flush=True)
                time.sleep(attempt + 1)
    content = path.read_bytes()
    return {'path': item['path'], 'source_git_sha': item['sha'], 'sha256': sha256(content).hexdigest(), 'bytes': len(content)}


def main():
    unit = get_json(f'/contents/unitree_go1?ref={REVISION}')
    shapes = get_json(f'/contents/unitree_go1/assets?ref={REVISION}')
    files = [x for x in unit if x['type'] == 'file' and (x['name'].endswith('.xml') or x['name'] in ('LICENSE', 'README.md'))] + shapes
    with ThreadPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(download, files))
    (ROOT / 'results/go1_assets.json').write_text(json.dumps({'revision': REVISION, 'files': records}, indent=2) + '\n')
    (ROOT / 'results/ASSETS_OK').touch()


if __name__ == '__main__':
    main()
