"""Loopback-only dashboard for local BM50 experiments."""
import argparse
import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from mimetypes import guess_type
from urllib.parse import parse_qs, urlsplit

import torch

from .replay import ROOT, catalog, geometry, metrics, recorder


WEB = ROOT / 'web'
LIB = ROOT / 'node_modules'
ASSETS = {'/': WEB / 'index.html', '/app.js': WEB / 'app.js', '/style.css': WEB / 'style.css',
          '/scene.js': WEB / 'scene.js', '/icons.js': LIB / 'lucide/dist/umd/lucide.min.js',
          '/controls.js': LIB / 'three/examples/jsm/controls/OrbitControls.js',
          '/three.module.js': LIB / 'three/build/three.module.js',
          '/three.core.js': LIB / 'three/build/three.core.js'}
log = logging.getLogger(__name__)


class Dashboard(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        log.debug(fmt, *args)

    def respond(self, body, mime='application/json', status=200):
        if not isinstance(body, bytes):
            body = json.dumps(body, allow_nan=False, separators=(',', ':')).encode()
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store' if mime == 'application/json' else 'no-cache')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlsplit(self.path)
        params = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path in ASSETS:
                file = ASSETS[url.path]
                mime = 'text/javascript' if file.suffix == '.js' else guess_type(file.name)[0]
                return self.respond(file.read_bytes(), mime + '; charset=utf-8')
            if url.path == '/mesh':
                return self.respond(geometry(), 'application/octet-stream')
            runs = catalog()
            if url.path == '/runs':
                return self.respond(runs)
            run = params.get('run')
            if run in runs:
                if url.path == '/metrics':
                    return self.respond(metrics(run))
                if url.path == '/replay' and runs[run]['ready']:
                    return self.respond(recorder(run).record(params['pose'], int(params['seed']), params['method']))
            self.send_error(404)
        except (ValueError, KeyError) as exc:
            self.respond({'error': str(exc)}, status=400)
        except ConnectionError:
            pass
        except Exception:
            log.exception('Cannot load %s', url.path)
            self.respond({'error': '数据加载失败，请查看服务日志。'}, status=500)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8871)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for file in ASSETS.values():
        if not file.is_file():
            parser.error(f'Missing {file}; run npm ci in the algorithm workspace')
    with ThreadingHTTPServer(('127.0.0.1', args.port), Dashboard) as server:
        log.info('BM50: http://127.0.0.1:%d', server.server_port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
