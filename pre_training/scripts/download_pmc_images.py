#!/usr/bin/env python3
"""Stream PMC article images from the official AWS Open Data bucket."""

import argparse
import gzip
import json
import os
import random
import re
import threading
import time
import uuid
import zlib
from collections import Counter, OrderedDict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from urllib.parse import quote
from xml.etree import ElementTree

import requests
from requests.adapters import HTTPAdapter
try:
    from tqdm import tqdm
except ImportError:
    class tqdm:
        def __init__(self, iterable=None, **kwargs): self.iterable = iterable
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def __iter__(self): return iter(self.iterable or ())
        def update(self, *_args): pass

DEFAULT_INPUT_FILE = "medconcept_23m.jsonl"
DEFAULT_OUTPUT_DIR = "downloaded_images"
BASE_URL = "https://pmc-oa-opendata.s3.amazonaws.com"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".gif", ".tif", ".tiff")
RETRY_STATUS = {429, 500, 502, 503, 504}
LOCK_STRIPES = 1024


def normalize_license(value):
    if value is None:
        return ""
    code = re.sub(r"\s+", " ", str(value).strip().upper())
    code = code.replace("_", " ").replace("-", " ")
    return "CC0" if code == "CC 0" else code


def license_allowed(value, mode="all", allowlist=None):
    code = normalize_license(value)
    if allowlist is not None:
        return code in {normalize_license(item) for item in allowlist}
    if mode == "all":
        return True
    if mode == "permissive":
        return code in {"CC0", "CC BY"}
    if mode == "commercial":
        return code in {"CC0", "CC BY", "CC BY SA", "CC BY ND"}
    raise ValueError(f"unknown license mode: {mode}")


def _clean_path(value):
    normalized = str(value).replace("\\", "/")
    return re.sub(r"/+", "/", normalized).lstrip("/")


def parse_image_path(value):
    """Return ``(dir1, dir2, pmcid, filename)`` for a valid path."""
    parts = _clean_path(value).split("/")
    if len(parts) < 4 or any(not part for part in parts[:4]):
        return None
    if not parts[2].upper().startswith("PMC"):
        return None
    return parts[0], parts[1], parts[2].upper(), "/".join(parts[3:])


def parse_row(row):
    if not isinstance(row, dict):
        return None
    if row.get("image") is not None:
        parsed = parse_image_path(row["image"])
        if parsed is None:
            return None
        dir1, dir2, pmcid, filename = parsed
        return {
            "kind": "medconcept",
            "pmcid": pmcid,
            "target": filename,
            "relative": "/".join((dir1, dir2, pmcid, filename)),
            "caption": row.get("caption", ""),
            "row": row,
        }
    raw_pmc = row.get("pmc")
    target = row.get("href") or row.get("graphic_ref")
    if raw_pmc is None or target is None:
        return None
    pmcid = str(raw_pmc).strip().upper()
    if not pmcid.startswith("PMC"):
        pmcid = f"PMC{pmcid}"
    target = _clean_path(target).split("/")[-1]
    if not target:
        return None
    return {
        "kind": "pmc9k",
        "pmcid": pmcid,
        "target": target,
        "relative": f"{pmcid}/{target}",
        "caption": row.get("caption", ""),
        "row": row,
    }


class Downloader:
    def __init__(self, workers, timeout, retries, args):
        self.workers = workers
        self.timeout = (10.0, timeout)
        self.retries = retries
        self.args = args
        self.local = threading.local()
        self.cache = OrderedDict()
        self.cache_lock = threading.Lock()
        self.pmc_locks = [threading.Lock() for _ in range(LOCK_STRIPES)]

    def session(self):
        if not hasattr(self.local, "session"):
            session = requests.Session()
            size = self.workers * 2
            session.mount(
                "https", HTTPAdapter(pool_connections=size, pool_maxsize=size)
            )
            session.headers.update(
                {"User-Agent": "ConceptCLIP-PMC-AWS-Downloader/1.0 (research)"}
            )
            self.local.session = session
        return self.local.session

    def request(self, url, **kwargs):
        for attempt in range(self.retries + 1):
            try:
                response = self.session().get(url, timeout=self.timeout, **kwargs)
                if response.status_code in RETRY_STATUS and attempt < self.retries:
                    response.close()
                    time.sleep((2**attempt) * 0.25 + random.random() * 0.2)
                    continue
                return response
            except requests.RequestException:
                if attempt >= self.retries:
                    raise
                time.sleep((2**attempt) * 0.25 + random.random() * 0.2)
        raise RuntimeError("request retry loop ended unexpectedly")

    @staticmethod
    def _media_names(meta):
        names = []
        for item in meta.get("media_urls", []) or []:
            value = item.get("name") if isinstance(item, dict) else item
            if value is not None:
                names.append(str(value).split("?", 1)[0].rstrip("/").split("/")[-1])
        return names

    @staticmethod
    def _matching(names, target):
        target = str(target).split("?", 1)[0].split("/")[-1]
        matches = [name for name in names if name == target]
        matches += [name for name in names if name.startswith(f"{target}.")]
        if not matches:
            return None
        images = [name for name in matches if name.lower().endswith(IMAGE_EXTENSIONS)]
        return sorted(
            images or matches,
            key=lambda name: (0 if name.lower().endswith(IMAGE_EXTENSIONS) else 1, name),
        )[0]

    def _get_json(self, url):
        response = self.request(url)
        if response.status_code == 404:
            response.close()
            return None
        response.raise_for_status()
        data = response.json()
        response.close()
        return data

    def _version_prefixes(self, pmcid):
        url = f"{BASE_URL}/?list-type=2&prefix={quote(pmcid + '.')}&delimiter=/"
        response = self.request(url)
        if response.status_code == 404:
            response.close()
            return []
        response.raise_for_status()
        root = ElementTree.fromstring(response.content)
        response.close()
        prefixes = []
        for node in root.iter():
            if not node.tag.endswith("CommonPrefixes"):
                continue
            for child in node:
                if child.tag.endswith("Prefix") and child.text:
                    prefixes.append(child.text.strip().rstrip("/"))

        def version_key(prefix):
            tail = prefix.rsplit(".", 1)[-1]
            return int(tail) if tail.isdigit() else 0

        return sorted(set(prefixes), key=version_key)

    def _lock_for(self, pmcid):
        index = zlib.crc32(pmcid.encode("utf-8")) % len(self.pmc_locks)
        return self.pmc_locks[index]

    def resolve(self, pmcid, target):
        with self._lock_for(pmcid):
            with self.cache_lock:
                cached = self.cache.get(pmcid)
                if cached is not None:
                    self.cache.move_to_end(pmcid)
                    return self._choose(cached, target)
            versions = []
            first_prefix = f"{pmcid}.1"
            first = self._get_json(f"{BASE_URL}/{first_prefix}/{first_prefix}.json")
            if first is not None:
                versions.append((first_prefix, first))
            if self._choose(versions, target) is None:
                for prefix in self._version_prefixes(pmcid):
                    if prefix == first_prefix:
                        continue
                    meta = self._get_json(f"{BASE_URL}/{prefix}/{prefix}.json")
                    if meta is not None:
                        versions.append((prefix, meta))
            with self.cache_lock:
                self.cache[pmcid] = versions
                self.cache.move_to_end(pmcid)
                while len(self.cache) > 50000:
                    self.cache.popitem(last=False)
            return self._choose(versions, target)

    def _choose(self, versions, target):
        candidates = []
        for prefix, meta in versions:
            name = self._matching(self._media_names(meta), target)
            if name:
                candidates.append(
                    (meta.get("is_pmc_openaccess") is True, prefix, name, meta)
                )
        if not candidates:
            return None
        _, prefix, name, meta = sorted(
            candidates, key=lambda item: (item[0], item[1]), reverse=True
        )[0]
        return {
            "url": f"{BASE_URL}/{prefix}/{quote(name)}",
            "filename": name,
            "prefix": prefix,
            "meta": meta,
        }

    def direct_version_fallback(self, pmcid, target):
        name = str(target).split("/", 1)[-1]
        first_prefix = f"{pmcid}.1"
        response = self.request(
            f"{BASE_URL}/{first_prefix}/{quote(name)}", stream=True
        )
        if response.status_code == 200:
            return response, first_prefix, name
        status = response.status_code
        response.close()
        if status != 404:
            raise requests.HTTPError(f"unexpected status {status}")
        for prefix in self._version_prefixes(pmcid):
            if prefix == first_prefix:
                continue
            response = self.request(
                f"{BASE_URL}/{prefix}/{quote(name)}", stream=True
            )
            if response.status_code == 200:
                return response, prefix, name
            status = response.status_code
            response.close()
            if status != 404:
                raise requests.HTTPError(f"unexpected status {status}")
        return None

    @staticmethod
    def _metadata_allowed(meta, args):
        if args.oa_only and meta.get("is_pmc_openaccess") is not True:
            return "skipped_non_oa"
        if args.exclude_retracted and meta.get("is_retracted") is True:
            return "skipped_retracted"
        if not license_allowed(
            meta.get("license_code"), args.license_mode, args.license_allowlist
        ):
            return "skipped_license"
        return None

    def download(self, parsed):
        pmcid = parsed["pmcid"]
        target = parsed["target"]
        relative = parsed["relative"]
        destination = Path(self.args.output) / Path(relative)
        if (
            parsed["kind"] == "medconcept"
            and destination.exists()
            and destination.stat().st_size > 0
            and not self.args.overwrite
        ):
            return {
                "status": "skipped_exists",
                "parsed": parsed,
                "relative": relative,
                "local_path": str(destination),
                "bytes": destination.stat().st_size,
            }

        meta = None
        prefix = None
        s3_url = None
        filename = target
        response = None
        if parsed["kind"] == "medconcept" and self.args.skip_metadata:
            direct = self.direct_version_fallback(pmcid, target)
            if direct is None:
                return {"status": "not_found", "parsed": parsed}
            response, prefix, filename = direct
            s3_url = f"{BASE_URL}/{prefix}/{quote(filename)}"
        else:
            resolved = self.resolve(pmcid, target)
            if resolved is None:
                return {"status": "not_found", "parsed": parsed}
            meta = resolved["meta"]
            filename = resolved["filename"]
            prefix = resolved["prefix"]
            s3_url = resolved["url"]
            blocked = self._metadata_allowed(meta, self.args)
            if blocked:
                return {
                    "status": blocked,
                    "parsed": parsed,
                    "meta": meta,
                    "relative": relative if parsed["kind"] == "medconcept" else f"{pmcid}/{filename}",
                    "local_path": str(Path(self.args.output) / relative),
                    "version": prefix,
                    "s3_url": s3_url,
                }
            if parsed["kind"] == "pmc9k":
                relative = f"{pmcid}/{filename}"
                destination = Path(self.args.output) / Path(relative)
            if (
                destination.exists()
                and destination.stat().st_size > 0
                and not self.args.overwrite
            ):
                return {
                    "status": "skipped_exists",
                    "parsed": parsed,
                    "meta": meta,
                    "relative": relative,
                    "filename": filename,
                    "local_path": str(destination),
                    "bytes": destination.stat().st_size,
                    "version": prefix,
                    "s3_url": s3_url,
                }
            response = self.request(s3_url, stream=True)
            if response.status_code == 404:
                response.close()
                return {"status": "not_found", "parsed": parsed, "meta": meta}
            response.raise_for_status()

        destination = Path(self.args.output) / Path(relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if (
            destination.exists()
            and destination.stat().st_size > 0
            and not self.args.overwrite
        ):
            response.close()
            return {
                "status": "skipped_exists",
                "parsed": parsed,
                "meta": meta,
                "relative": relative,
                "local_path": str(destination),
                "bytes": destination.stat().st_size,
                "version": prefix,
                "s3_url": s3_url,
            }
        temp = destination.with_name(
            f"{destination.name}.part.{threading.get_ident()}.{uuid.uuid4().hex[:8]}"
        )
        byte_count = 0
        try:
            with temp.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
                        byte_count += len(chunk)
            response.close()
            os.replace(temp, destination)
        except Exception:
            response.close()
            try:
                temp.unlink()
            except FileNotFoundError:
                pass
            raise
        return {
            "status": "downloaded",
            "parsed": parsed,
            "meta": meta,
            "relative": relative,
            "filename": filename,
            "local_path": str(destination),
            "bytes": byte_count,
            "version": prefix,
            "s3_url": s3_url,
        }


def iter_rows(path):
    opener = gzip.open if str(path).lower().endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                yield None


def _manifest_entry(result):
    parsed = result.get("parsed") or {}
    meta = result.get("meta") or {}
    relative = result.get("relative") or parsed.get("relative")
    return {
        "image": relative,
        "local_path": result.get("local_path"),
        "pmcid": parsed.get("pmcid"),
        "version": result.get("version") or meta.get("version"),
        "s3_url": result.get("s3_url"),
        "doi": meta.get("doi"),
        "pmid": meta.get("pmid"),
        "citation": meta.get("citation"),
        "license_code": meta.get("license_code"),
        "is_pmc_openaccess": meta.get("is_pmc_openaccess"),
        "is_manuscript": meta.get("is_manuscript"),
        "is_retracted": meta.get("is_retracted"),
        "bytes": result.get("bytes"),
        "status": result.get("status"),
        "error": result.get("error"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Stream PMC images from PMC Cloud Service on AWS Open Data."
    )
    parser.add_argument("--input", "-i", default=DEFAULT_INPUT_FILE)
    parser.add_argument("--output", "-o", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--license-mode", choices=("all", "commercial", "permissive"), default="all"
    )
    parser.add_argument("--license-allowlist", default=None)
    parser.add_argument("--oa-only", dest="oa_only", action="store_true", default=True)
    parser.add_argument("--include-non-oa", dest="oa_only", action="store_false")
    parser.add_argument(
        "--exclude-retracted", dest="exclude_retracted", action="store_true", default=True
    )
    parser.add_argument(
        "--include-retracted", dest="exclude_retracted", action="store_false"
    )
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--emit-eval-jsonl", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-metadata", action="store_true")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args(argv)
    args.limit = args.limit if args.limit is not None else (10 if args.debug else None)
    args.license_allowlist = (
        [item for item in args.license_allowlist.split(",") if item.strip()]
        if args.license_allowlist
        else None
    )
    args.manifest = args.manifest or str(Path(args.output) / "download_manifest.jsonl")
    if not os.path.exists(args.input):
        parser.error(f"input file not found: {args.input}")
    os.makedirs(args.output, exist_ok=True)
    print(
        "PMC Cloud Service on AWS Open Data (s3://pmc-oa-opendata); article licenses "
        "are mixed, and OA articles may contain third-party copyrighted figures "
        "requiring separate permission. Provenance manifest: " + args.manifest,
        flush=True,
    )
    if args.skip_metadata:
        print("WARNING: --skip-metadata bypasses metadata filters.", flush=True)
    downloader = Downloader(max(1, args.workers), args.timeout, args.retries, args)
    counts = Counter()
    licenses = Counter()
    in_flight = {}
    submitted = 0
    eval_handle = (
        open(args.emit_eval_jsonl, "a", encoding="utf-8")
        if args.emit_eval_jsonl
        else None
    )

    def record(result, handle):
        entry = _manifest_entry(result)
        counts[entry["status"]] += 1
        if entry["license_code"] is not None:
            licenses[str(entry["license_code"])] += 1
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        handle.flush()
        if eval_handle and entry["status"] in {"downloaded", "skipped_exists"}:
            eval_handle.write(
                json.dumps(
                    {
                        "image": entry["image"],
                        "caption": (result.get("parsed") or {}).get("caption", ""),
                        "pmcid": entry["pmcid"],
                        "license_code": entry["license_code"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            eval_handle.flush()

    def collect(done, progress, manifest):
        for future in done:
            parsed = in_flight.pop(future)
            try:
                result = future.result()
            except Exception as exc:
                result = {"status": "error", "parsed": parsed, "error": str(exc)}
            record(result, manifest)
            progress.update(1)

    try:
        with open(args.manifest, "a", encoding="utf-8") as manifest:
            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                with tqdm(desc="PMC images", unit="row") as progress:
                    for row in iter_rows(args.input):
                        if args.limit is not None and submitted >= args.limit:
                            break
                        parsed = parse_row(row) if row is not None else None
                        if parsed is None:
                            record({"status": "invalid_row", "parsed": {}}, manifest)
                            progress.update(1)
                            submitted += 1
                            continue
                        while len(in_flight) >= max(1, args.workers) * 8:
                            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                            collect(done, progress, manifest)
                        future = pool.submit(downloader.download, parsed)
                        in_flight[future] = parsed
                        submitted += 1
                    while in_flight:
                        done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                        collect(done, progress, manifest)
    finally:
        if eval_handle:
            eval_handle.close()
    ordered = (
        "downloaded", "skipped_exists", "skipped_license", "skipped_non_oa",
        "skipped_retracted", "not_found", "invalid_row", "error"
    )
    print("Summary: " + ", ".join(f"{key}={counts[key]}" for key in ordered))
    print("license_code counts: " + ", ".join(
        f"{key}={value}" for key, value in licenses.most_common()
    ))


if __name__ == "__main__":
    main()
