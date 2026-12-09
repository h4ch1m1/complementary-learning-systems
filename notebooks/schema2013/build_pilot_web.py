"""Refresh the supplied tutorial's browser data without replacing its integrated UI.

Run from any directory: python notebooks/schema2013/build_pilot_web.py
The package's original standalone generator is preserved in the source archive.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    data = json.loads((HERE / 'mcclelland2013_web_data.json').read_text(encoding='utf-8'))
    target = ROOT / 'website/schema_tutorial_data.js'
    target.write_text('const MODEL_DATA = ' + json.dumps(data, ensure_ascii=False, separators=(',', ':')) + ';\n', encoding='utf-8')
    print(f'Updated {target.relative_to(ROOT).as_posix()}')


if __name__ == '__main__':
    main()
