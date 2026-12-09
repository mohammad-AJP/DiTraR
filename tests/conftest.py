import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import s2.parser.names as names
import json
names._CACHE = json.loads((Path(__file__).parent / 'fixtures/name_lexicon.json').read_text())['names']
