#!/usr/bin/env python3
"""Download the exact RGB datasets used by HVI-CIDNet and validate archives.

No account credentials are used. OneDrive's public sharing password is from
Fediory/HVI-CIDNet's README. Interrupted transfers keep .part files for resume.
"""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from urllib.parse import parse_qs, urljoin, urlparse
from zipfile import ZipFile, is_zipfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / '.tools'))

SOURCES = {
    'lol_v1': {'kind': 'google', 'url': 'https://drive.google.com/file/d/1L-kqSQyrmMueBh_ziWoPFhfsAh50h20H/view',
               'id': '1L-kqSQyrmMueBh_ziWoPFhfsAh50h20H', 'filename': 'LOLv1.zip'},
    'lolv2': {'kind': 'google', 'url': 'https://drive.google.com/file/d/1Ou9EljYZW8o5dbDCf9R34FS8Pd8kEp2U/view',
              'id': '1Ou9EljYZW8o5dbDCf9R34FS8Pd8kEp2U', 'filename': 'LOLv2.zip'},
    'SID': {'kind': 'onedrive', 'url': 'https://1drv.ms/u/s!AoPRJmiD24UphAie9l0DuMN20PB7?e=Zc5DcA',
            'filename': 'Sony_total_dark.zip'},
    'SICE': {'kind': 'onedrive', 'url': 'https://1drv.ms/u/s!AoPRJmiD24UphAlaTIekdMLwLZnA?e=WxrfOa',
             'filename': 'SICE.zip'},
    'lol_blur': {'kind': 'onedrive', 'url': 'https://1drv.ms/u/s!AoPRJmiD24UphBTn9PsLC5hoD-k9?e=Jm0AOa',
                 'filename': 'LOL_blur.zip'},
    'fivek': {'kind': 'google', 'url': 'https://drive.google.com/file/d/11HEUmchFXyepI4v3dhjnDnmhW_DgwfRR/view',
              'id': '11HEUmchFXyepI4v3dhjnDnmhW_DgwfRR', 'filename': 'FiveK.zip'},
    'SICE_variants': {'kind': 'google', 'url': 'https://drive.google.com/file/d/1gii4AEyyPp_kagfa7TyugnNPvUhkX84x/view',
                       'id': '1gii4AEyyPp_kagfa7TyugnNPvUhkX84x', 'filename': 'SICE_variants.zip'},
}
for _name, _id in {
    'DICM': '0B_FjaR958nw_eHhvUUN6MzBCQXc',
    'LIME': '0B_FjaR958nw_QUpMeFlmYW5MUVE',
    'MEF': '0B_FjaR958nw_NmdONjU1eDJsVW8',
    'NPE': '0B_FjaR958nw_VC1ueFBVWXhkUTA',
    'VV': '0B_FjaR958nw_TXBGSDFfc3ZOODA',
}.items():
    SOURCES[_name] = {'kind': 'google', 'id': _id,
                      'url': 'https://drive.google.com/file/d/' + _id + '/view',
                      'filename': _name + '.zip'}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def onedrive_session(url):
    import requests
    from bs4 import BeautifulSoup
    session = requests.Session()
    response = session.get(url, timeout=60)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, 'html.parser')
    form = soup.find('form')
    if form and form.find('input', {'name': 'txtPassword'}):
        data = {field['name']: field.get('value', '') for field in form.find_all('input') if field.get('name')}
        data.update(txtPassword='yixu', __EVENTTARGET='btnSubmitPassword', __EVENTARGUMENT='')
        response = session.post(urljoin(response.url, form['action']), data=data, timeout=60)
        response.raise_for_status()
        if BeautifulSoup(response.text, 'html.parser').find('input', {'name': 'txtPassword'}):
            raise RuntimeError('OneDrive rejected the public sharing password')
    source_paths = parse_qs(urlparse(response.url).query).get('spopath')
    if not source_paths:
        raise RuntimeError('OneDrive did not return a downloadable file path')
    return session, source_paths[0]


def segmented_download(session, url, partial, total, workers=12, block_size=64 * 1024 * 1024):
    """Preserve a sequential prefix and independently resumable 64 MiB ranges."""
    import requests
    prefix = partial.stat().st_size if partial.exists() else 0
    if prefix > total:
        raise ValueError('Partial download is larger than the remote file')
    chunks = partial.with_suffix('.chunks')
    chunks.mkdir(exist_ok=True)
    metadata_path = chunks / 'ranges.json'
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata['total'] != total:
            raise ValueError('Remote file size changed since the partial download')
        prefix = metadata['prefix']
    else:
        metadata_path.write_text(json.dumps({'prefix': prefix, 'total': total}))
    ranges = [(start, min(start + block_size, total) - 1)
              for start in range(prefix, total, block_size)]
    def transfer(bounds):
        start, end = bounds
        chunk_path = chunks / f'{start}-{end}'
        expected = end - start + 1
        connection = requests.Session()
        connection.cookies.update(session.cookies)
        for attempt in range(5):
            offset = chunk_path.stat().st_size if chunk_path.exists() else 0
            if offset == expected:
                return chunk_path
            if offset > expected:
                raise IOError('Invalid partial range size')
            try:
                headers = {'Range': f'bytes={start + offset}-{end}'}
                with connection.get(url, headers=headers, stream=True, timeout=(30, 90)) as response:
                    response.raise_for_status()
                    expected_range = f'bytes {start + offset}-{end}/{total}'
                    if response.status_code != 206 or response.headers.get('Content-Range') != expected_range:
                        raise IOError('Server did not honor the requested range')
                    with chunk_path.open('ab') as file:
                        for block in response.iter_content(1024 * 1024):
                            file.write(block)
                if chunk_path.stat().st_size != expected:
                    raise IOError('Incomplete download range')
                return chunk_path
            except (IOError, requests.RequestException):
                if attempt == 4:
                    raise
        raise IOError('Range transfer failed')
    completed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(transfer, bounds): bounds for bounds in ranges}
        last_report = time.monotonic()
        for future in concurrent.futures.as_completed(futures):
            completed.append(future.result())
            if time.monotonic() - last_report > 20:
                received = prefix + sum((chunks / f'{start}-{end}').stat().st_size
                                        for start, end in ranges if (chunks / f'{start}-{end}').exists())
                print(f'{partial.stem}: {received / 2**30:.2f} / {total / 2**30:.2f} GiB', flush=True)
                last_report = time.monotonic()
    # Each range is appended atomically with respect to resume metadata: the
    # prefix is only extended after all ranges have arrived. An interrupted
    # merge can resume using the corresponding completed range's suffix.
    for start, end in ranges:
        chunk_path = chunks / f'{start}-{end}'
        current = partial.stat().st_size if partial.exists() else 0
        if current > end:
            continue
        if current < start:
            raise IOError('Missing download prefix')
        with partial.open('ab') as target, chunk_path.open('rb') as source:
            source.seek(current - start)
            shutil.copyfileobj(source, target, 4 * 1024 * 1024)
    if partial.stat().st_size != total:
        raise IOError('Incorrect assembled archive size')
    # Completed chunks can be removed after the archive has been checked and
    # renamed by stream_download; retain them on all failure paths.
    return chunks


def stream_download(session, url, destination):
    destination = Path(destination)
    if destination.exists():
        if is_zipfile(destination):
            return
        # Retain an error page for diagnosis, never treat it as an archive.
        destination.rename(destination.with_suffix(destination.suffix + '.error.html'))
    partial = destination.with_suffix(destination.suffix + '.part')
    chunks = None
    # OneDrive supports byte ranges, which avoid a single slow connection on
    # multi-gigabyte archives. Google Drive is kept on the sequential path.
    if 'onedrive.live.com' in urlparse(url).netloc:
        with session.get(url, headers={'Range': 'bytes=0-0'}, stream=True, timeout=(30, 90)) as probe:
            probe.raise_for_status()
            if probe.status_code == 206:
                total = int(probe.headers['Content-Range'].split('/')[-1])
                if total > 256 * 1024 * 1024:
                    chunks = segmented_download(session, url, partial, total)
                    if not is_zipfile(partial):
                        raise RuntimeError(f'Not a valid ZIP archive: {partial}')
                    partial.replace(destination)
                    shutil.rmtree(chunks)
                    return
    for attempt in range(4):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {'Range': f'bytes={offset}-'} if offset else {}
        try:
            with session.get(url, headers=headers, stream=True, timeout=(30, 90)) as response:
                response.raise_for_status()
                content_type = response.headers.get('Content-Type', '').lower()
                if 'text/' in content_type:
                    message = response.content[:10000].decode('utf-8', errors='replace')
                    raise RuntimeError('Server returned an HTML page instead of data: ' + message[:180])
                if offset and response.status_code != 206:
                    offset = 0
                if response.status_code == 206:
                    start = response.headers.get('Content-Range', '').split('bytes ')[-1].split('-')[0]
                    if start != str(offset):
                        raise RuntimeError('Server returned an unexpected byte range')
                length = int(response.headers.get('Content-Length', 0))
                expected = offset + length if length else None
                last_report = time.monotonic()
                with partial.open('ab' if offset else 'wb') as file:
                    for chunk in response.iter_content(4 * 1024 * 1024):
                        if not chunk:
                            continue
                        file.write(chunk)
                        offset += len(chunk)
                        if time.monotonic() - last_report > 20:
                            print(f'{destination.name}: {offset / 2**30:.2f} GiB'
                                  + (f' / {expected / 2**30:.2f} GiB' if expected else ''), flush=True)
                            last_report = time.monotonic()
                if expected and partial.stat().st_size != expected:
                    raise IOError('Incomplete download')
            if not is_zipfile(partial):
                raise RuntimeError(f'Not a valid ZIP archive: {partial}')
            partial.replace(destination)
            return
        except (IOError, __import__('requests').RequestException) as error:
            if attempt == 3:
                raise
            print(f'Retrying {destination.name}: {error}', flush=True)


def extract_archive(archive, root, mapper=None):
    """Stream each member to a temporary file; zipfile checks its CRC."""
    root = Path(root).resolve()
    count = 0
    with ZipFile(archive) as zip_file:
        for member in zip_file.infolist():
            relative = Path(member.filename.replace('\\', '/'))
            if relative.is_absolute() or '..' in relative.parts or (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f'Unsafe ZIP member: {member.filename}')
            if member.is_dir() or any(p.startswith('.') or p == '__MACOSX' for p in relative.parts):
                continue
            if mapper:
                relative = mapper(relative)
                if relative is None:
                    continue
            destination = root / relative
            if root not in destination.resolve().parents:
                raise ValueError(f'ZIP member escapes destination: {relative}')
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.is_file() and destination.stat().st_size == member.file_size:
                count += 1
                continue
            temporary = destination.with_suffix(destination.suffix + '.extracting')
            with zip_file.open(member) as source, temporary.open('wb') as target:
                shutil.copyfileobj(source, target, 1024 * 1024)
            temporary.replace(destination)
            count += 1
    return count


def lolv1_mapper(path):
    mapping = {'Train': 'our485', 'Test': 'eval15', 'input': 'low', 'target': 'high'}
    if path.parts[0] == 'LOLv1':
        return Path('LOLdataset', *(mapping.get(part, part) for part in path.parts[1:]))
    if path.parts[0] == 'LOLdataset':
        return path
    if path.parts[0] in ('our485', 'eval15'):
        return Path('LOLdataset') / path
    return None


def prepare(name, source, root, extract=True):
    archive_dir = root / '_archives'
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive = archive_dir / source['filename']
    if source['kind'] == 'local':
        archive = Path(source['url'])
    elif not archive.exists() or not is_zipfile(archive):
        import requests
        if source['kind'] == 'onedrive':
            session, source_path = onedrive_session(source['url'])
            site_path = '/'.join(source_path.split('/')[:3])
            url = 'https://onedrive.live.com' + site_path + '/_layouts/15/download.aspx'
            request = requests.Request('GET', url, params={'SourceUrl': source_path}).prepare()
            stream_download(session, request.url, archive)
        else:
            stream_download(requests.Session(),
                            'https://drive.usercontent.google.com/download?id=' + source['id'] + '&export=download&confirm=t', archive)
    record = {'dataset': name, 'source': source['url'], 'archive': str(archive),
              'bytes': archive.stat().st_size, 'sha256': sha256(archive)}
    if extract:
        mapper = lolv1_mapper if name == 'lol_v1' else None
        if name in ('DICM', 'LIME', 'MEF', 'NPE', 'VV'):
            def mapper(path):
                # BIMEF distributes images as data/<dataset>/... .
                if path.parts[0] == 'data':
                    path = Path(*path.parts[1:])
                return path if path.parts[0] == name else None
        record['files'] = extract_archive(archive, root, mapper)
        record['status'] = 'extracted'
    else:
        record['status'] = 'downloaded'
    print(json.dumps(record, ensure_ascii=False), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=list(SOURCES),
                        default=[name for name in SOURCES if name != 'SICE_variants'])
    parser.add_argument('--root', type=Path, default=PROJECT / 'datasets')
    parser.add_argument('--local_archives', type=Path, help='Import existing LOLv1.zip and LOLv2.zip')
    parser.add_argument('--download_only', action='store_true')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    sources = dict(SOURCES)
    if args.local_archives:
        for name, filename in [('lol_v1', 'LOLv1.zip'), ('lolv2', 'LOLv2.zip')]:
            sources[name] = {'kind': 'local', 'url': str(args.local_archives / filename), 'filename': filename}
    args.root.mkdir(parents=True, exist_ok=True)
    status_path = args.root / 'download_status.json'
    records = json.loads(status_path.read_text()) if status_path.exists() else {}
    def task(name):
        try:
            if name not in sources:
                raise ValueError('Specify --local_archives for local LOL archives')
            return name, prepare(name, sources[name], args.root, not args.download_only)
        except Exception as error:
            return name, {'dataset': name, 'status': 'failed', 'error': str(error), 'source': sources.get(name, {}).get('url')}
    failed = False
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(task, name) for name in args.datasets]
        for future in concurrent.futures.as_completed(futures):
            name, record = future.result()
            records = json.loads(status_path.read_text()) if status_path.exists() else records
            records[name] = record
            failed = failed or record['status'] == 'failed'
            status_path.write_text(json.dumps(records, ensure_ascii=False, indent=2))
            if record['status'] == 'failed':
                print(json.dumps(record, ensure_ascii=False), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
