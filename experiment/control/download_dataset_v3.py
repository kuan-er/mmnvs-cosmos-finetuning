"""Resume existing verified ranges with bounded concurrency and CDN URL refresh."""
from pathlib import Path
import json
import sys
import threading
import time
import urllib.error
import urllib.request

WORK = Path('/inspire/hdd2/project/roboticsystem2/ky26063/mmnvs-workspace')
RUN = WORK/'experiments/data_261103_20261105'
PUBLIC = 'https://huggingface.co/datasets/SJTU-Ean/data_261103/resolve/d9f01b80d45edc3b47b74eb336892ba471c2d74a/dataset.7z'
original = urllib.request.urlopen
refresh_lock = threading.Lock()


def cdn_open(request, *args, **kwargs):
    if not isinstance(request, urllib.request.Request) or request.full_url != PUBLIC:
        return original(request, *args, **kwargs)
    private = RUN/'download-url.txt'
    direct = private.read_text().strip()
    for attempt in range(2):
        redirected = urllib.request.Request(direct, headers=dict(request.header_items()), method=request.get_method())
        try:
            return original(redirected, *args, **kwargs)
        except urllib.error.HTTPError as error:
            if error.code != 403 or attempt:
                raise
            with refresh_lock:
                latest = private.read_text().strip()
                if latest == direct:
                    with original(urllib.request.Request(PUBLIC+'?download=true', method='HEAD'), timeout=60) as response:
                        latest = response.geturl()
                    private.write_text(latest)
                    private.chmod(0o600)
                direct = latest
    raise RuntimeError('CDN refresh failed')


if __name__ == '__main__':
    urllib.request.urlopen = cdn_open
    sys.path.insert(0, str(WORK/'control'))
    from download_parallel import ranged
    item = json.loads((RUN/'dataset-source.json').read_text())
    status = ranged(item, 64)
    (RUN/'download-complete.json').write_text(json.dumps(status, indent=2)+'\n')
