#!/usr/bin/env python3
"""Generate one image with Gemini image generation on Google Cloud Vertex AI (Aptom fork).
Same command line as gen_image.py, so the styles' scripts and guides work unchanged with this tool.

  gen_image_gcp.py --check
      Are gcloud credentials and a project available? Exit 0 if so, 4 if not.
  gen_image_gcp.py "<prompt>" [--aspect 16:9] [--ref <image> ...] [--edit] [--out <dir>] [--name <base>] [--retries 6]
      Saves <out>/<name>_<date-time>.png and prints its path.

Auth: the gcloud CLI. Project: $GCP_IMAGE_PROJECT, else gcloud's default project. Location: $GCP_IMAGE_LOCATION (default global).
Model: $GCP_IMAGE_MODEL (default gemini-3-pro-image). Size: $GCP_IMAGE_SIZE (default 2K).
Data: the prompt and any --ref images go to Google Cloud Vertex AI (aiplatform.googleapis.com) and nowhere else.
Aspect: Gemini takes 1:1 2:3 3:2 3:4 4:3 4:5 5:4 9:16 16:9 21:9; another ratio is sent as the nearest one and the image is
center-cropped to the exact ratio (Pillow).
Exit codes: 0 ok · 2 no image · 4 setup problem.
"""
import argparse, base64, json, os, random, subprocess, sys, time, urllib.request, urllib.error, io, datetime

RATIOS = ['1:1', '2:3', '3:2', '3:4', '4:3', '4:5', '5:4', '9:16', '16:9', '21:9']


def gcloud(*a):
    try: return subprocess.check_output(['gcloud', *a], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError): return ''


def ratio(s):
    w, h = s.split(':'); return float(w) / float(h)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('prompt', nargs='?')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--aspect')
    ap.add_argument('--ref', action='append', default=[])
    ap.add_argument('--edit', action='store_true', help='edit the first --ref; the others are references')
    ap.add_argument('--out', default='.')
    ap.add_argument('--name', default='image')
    ap.add_argument('--retries', type=int, default=6)
    ap.add_argument('--reasoning', help='ignored (gen_image.py compatibility)')
    ap.add_argument('--timeout', type=int, default=300)
    a = ap.parse_args()

    project = os.environ.get('GCP_IMAGE_PROJECT') or gcloud('config', 'get-value', 'project')
    tok = gcloud('auth', 'print-access-token')
    if not tok or not project:
        print('✗ gcloud is not signed in or has no project. The user runs `gcloud auth login` and sets GCP_IMAGE_PROJECT.', file=sys.stderr); sys.exit(4)
    if a.check:
        print(f'✓ gcloud signed in; project {project}'); return
    if not a.prompt: ap.error('a prompt is needed')

    send = None
    if a.aspect:
        want = ratio(a.aspect)
        send = min(RATIOS, key=lambda r: abs(ratio(r) - want))
    loc = os.environ.get('GCP_IMAGE_LOCATION', 'global')
    model = os.environ.get('GCP_IMAGE_MODEL', 'gemini-3-pro-image')
    host = 'aiplatform.googleapis.com' if loc == 'global' else f'{loc}-aiplatform.googleapis.com'
    url = f'https://{host}/v1/projects/{project}/locations/{loc}/publishers/google/models/{model}:generateContent'
    parts = []
    for r in a.ref:
        mime = 'image/png' if r.lower().endswith('.png') else 'image/webp' if r.lower().endswith('.webp') else 'image/jpeg'
        parts.append({'inlineData': {'mimeType': mime, 'data': base64.b64encode(open(r, 'rb').read()).decode()}})
    text = a.prompt
    if a.edit and a.ref: text = 'Edit the first image as follows; keep everything else the same. ' + text
    elif a.ref: text += '\nThe attached image(s) are references for character/product appearance only, not composition.'
    parts.append({'text': text})
    cfg = {'responseModalities': ['IMAGE'], 'imageConfig': {'imageSize': os.environ.get('GCP_IMAGE_SIZE', '2K')}}
    if send: cfg['imageConfig']['aspectRatio'] = send
    body = json.dumps({'contents': [{'role': 'user', 'parts': parts}], 'generationConfig': cfg}).encode()

    img = None
    for attempt in range(a.retries):
        req = urllib.request.Request(url, body, {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + tok})
        try:
            with urllib.request.urlopen(req, timeout=a.timeout) as resp: data = json.load(resp)
            for c in data.get('candidates', []):
                for p in c.get('content', {}).get('parts', []):
                    i = p.get('inlineData') or p.get('inline_data')
                    if i and i.get('data'): img = base64.b64decode(i['data'])
            if img: break
            print('no image in response: ' + json.dumps(data)[:300], file=sys.stderr); break
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            code = getattr(e, 'code', None)
            if code not in (None, 429, 500, 502, 503, 504) or attempt == a.retries - 1:
                print(f'HTTP {code}: {(e.read().decode() if code else str(e))[:200]}', file=sys.stderr); break
            time.sleep(random.uniform(.5, 1.5) * min(160, 10 * 2 ** attempt))
    if not img: sys.exit(2)

    from PIL import Image
    im = Image.open(io.BytesIO(img)).convert('RGB')
    if a.aspect:
        want, (w, h) = ratio(a.aspect), im.size
        if abs(w / h - want) / want > 0.01:
            if w / h > want: nw = round(h * want); im = im.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
            else: nh = round(w / want); im = im.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.name}_{datetime.datetime.now():%Y%m%d-%H%M%S}.png")
    im.save(path); print(path)


if __name__ == '__main__':
    main()
