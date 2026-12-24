import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from prepare_datasets import extract_archive, segmented_download, stream_download
from check_datasets import verify_pair


class MemoryResponse:
    def __init__(self, payload, start, end):
        self.payload = payload[start:end + 1]
        self.status_code = 206
        self.headers = {'Content-Range': f'bytes {start}-{end}/{len(payload)}',
                        'Content-Length': str(end - start + 1),
                        'Content-Type': 'application/zip'}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def raise_for_status(self):
        pass

    def iter_content(self, size):
        for index in range(0, len(self.payload), size):
            yield self.payload[index:index + size]


class MemorySession:
    payload = bytes(range(256)) * 32

    def __init__(self):
        self.cookies = {}

    def get(self, url, headers=None, **kwargs):
        value = headers['Range'].removeprefix('bytes=')
        start, end = map(int, value.split('-'))
        return MemoryResponse(self.payload, start, end)


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_segmented_download_preserves_prefix_and_resumes_chunks(self):
        partial = self.root / 'dataset.zip.part'
        partial.write_bytes(MemorySession.payload[:1000])
        chunks = partial.with_suffix('.chunks')
        chunks.mkdir()
        (chunks / '1000-2023').write_bytes(MemorySession.payload[1000:1500])
        with patch('requests.Session', MemorySession):
            segmented_download(MemorySession(), 'https://example.test/data', partial,
                               len(MemorySession.payload), workers=3, block_size=1024)
        self.assertEqual(partial.read_bytes(), MemorySession.payload)

    def test_segmented_download_resumes_interrupted_merge(self):
        partial = self.root / 'dataset.zip.part'
        partial.write_bytes(MemorySession.payload[:1800])
        chunks = partial.with_suffix('.chunks')
        chunks.mkdir()
        (chunks / 'ranges.json').write_text(json.dumps({'prefix': 1000, 'total': len(MemorySession.payload)}))
        (chunks / '1000-2023').write_bytes(MemorySession.payload[1000:2024])
        with patch('requests.Session', MemorySession):
            segmented_download(MemorySession(), 'https://example.test/data', partial,
                               len(MemorySession.payload), workers=3, block_size=1024)
        self.assertEqual(partial.read_bytes(), MemorySession.payload)

    def test_archive_traversal_is_rejected(self):
        archive = self.root / 'bad.zip'
        with ZipFile(archive, 'w') as file:
            file.writestr('../escape.txt', b'bad')
        with self.assertRaisesRegex(ValueError, 'Unsafe ZIP'):
            extract_archive(archive, self.root / 'output')
        self.assertFalse((self.root / 'escape.txt').exists())

    def test_archive_layout_and_hidden_metadata(self):
        archive = self.root / 'good.zip'
        with ZipFile(archive, 'w') as file:
            file.writestr('dataset/train/a.txt', b'content')
            file.writestr('__MACOSX/._a.txt', b'metadata')
        count = extract_archive(archive, self.root / 'output')
        self.assertEqual(count, 1)
        self.assertEqual((self.root / 'output/dataset/train/a.txt').read_bytes(), b'content')
        self.assertFalse((self.root / 'output/__MACOSX').exists())

    def test_png_integrity_check_after_exif_inspection(self):
        low, high = self.root / 'low.png', self.root / 'high.png'
        Image.new('RGB', (24, 16), (50, 80, 100)).save(low)
        Image.new('RGB', (24, 16), (70, 90, 120)).save(high)
        verify_pair(low, high, decode=True)


if __name__ == '__main__':
    unittest.main()
