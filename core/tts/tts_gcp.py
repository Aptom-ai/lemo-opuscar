"""Google Cloud Text-to-Speech voice (Aptom fork): python core/tts/tts_gcp.py lines.json out_dir
lines.json = [{"id":..., "text":..., "voice":"en-IN-Chirp3-HD-Charon", "speed":1.0}, ...]   (same layout as tts.py)
  Defaults: voice=$GCP_TTS_VOICE or en-IN-Chirp3-HD-Charon; speed omitted = the voice's natural rate.
  "say" may replace "text" for the spoken form (as in tts_zh.py). Any language Google offers works: pick a voice for it.
Writes out_dir/<id>.wav (24 kHz mono, leading/trailing silence trimmed) and out_dir/dur.json, like tts.py.
Auth: the gcloud CLI (`gcloud auth login`). Project: $GCP_TTS_PROJECT, else gcloud's default project.
Data: each line's text goes to Google Cloud (texttospeech.googleapis.com) and nowhere else.
Cache: out_dir/.cache/<hash>.wav, keyed by voice, speed and text, so unchanged lines are not sent again.
"""
import sys, json, os, hashlib, base64, subprocess, urllib.request, urllib.error, io
if len(sys.argv) < 3 or sys.argv[1] in ('-h', '--help'):
    print(__doc__); sys.exit(0 if len(sys.argv) > 1 and sys.argv[1] in ('-h', '--help') else 2)
import numpy as np, soundfile as sf

SR = 24000
lines, out = json.load(open(sys.argv[1], encoding='utf-8')), sys.argv[2]
os.makedirs(os.path.join(out, '.cache'), exist_ok=True)


def gcloud(*a):
    try: return subprocess.check_output(['gcloud', *a], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError): return ''


tok = None
project = os.environ.get('GCP_TTS_PROJECT') or gcloud('config', 'get-value', 'project')


def synth(text, voice, speed):
    global tok
    tok = tok or gcloud('auth', 'print-access-token')
    if not tok: sys.exit('tts_gcp.py: no gcloud credentials. The user runs `gcloud auth login`.')
    cfg = {'audioEncoding': 'LINEAR16', 'sampleRateHertz': SR}
    if speed: cfg['speakingRate'] = speed
    body = {'input': {'text': text}, 'voice': {'languageCode': '-'.join(voice.split('-')[:2]), 'name': voice}, 'audioConfig': cfg}
    h = {'Authorization': 'Bearer ' + tok, 'Content-Type': 'application/json'}
    if project: h['x-goog-user-project'] = project
    req = urllib.request.Request('https://texttospeech.googleapis.com/v1/text:synthesize', json.dumps(body).encode(), h)
    try:
        with urllib.request.urlopen(req, timeout=120) as r: return base64.b64decode(json.load(r)['audioContent'])
    except urllib.error.HTTPError as e:
        sys.exit(f'tts_gcp.py: Google TTS answered {e.code}: {e.read().decode()[:300]}')


dur = {}
for L in lines:
    text = L.get('say') or L['text']
    voice = L.get('voice') or os.environ.get('GCP_TTS_VOICE', 'en-IN-Chirp3-HD-Charon')
    if '-' not in voice: voice = os.environ.get('GCP_TTS_VOICE', 'en-IN-Chirp3-HD-Charon')   # a Kokoro name (af_bella) → our default
    speed = L.get('speed')
    key = hashlib.sha1(f'{voice}|{speed}|{text}'.encode()).hexdigest()[:16]
    cache = os.path.join(out, '.cache', key + '.wav')
    if not os.path.exists(cache):
        open(cache, 'wb').write(synth(text, voice, speed))
    a, sr = sf.read(cache, dtype='float32')
    if a.ndim > 1: a = a.mean(axis=1)
    nz = np.flatnonzero(np.abs(a) > 0.01)
    if len(nz): a = a[max(0, nz[0] - int(.03 * sr)): nz[-1] + int(.08 * sr)]
    sf.write(os.path.join(out, f"{L['id']}.wav"), a, sr); dur[L['id']] = round(len(a) / sr, 3)
    print(f"{L['id']}: {dur[L['id']]}s  ({voice})")
json.dump(dur, open(os.path.join(out, 'dur.json'), 'w', encoding='utf-8'), indent=1)
