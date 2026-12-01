"""Explicit input acquisition for the personal WSL machine (the only networked step).

Downloads (or accepts manually placed copies of) the official STL-10 binary
tarball and the DINO ViT-S/16 backbone weights, checks integrity, extracts
only the expected members with path-safety checks, and logs sources and
digests in ``data/manifests/assets.json``. No Git, no cloud APIs, no
credentials: plain HTTPS GET requests to the publishers' direct URLs.
"""
from __future__ import annotations

import logging
import os
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from mo433.ioutil import atomic_write_json, file_digest, now_iso, read_json, read_json_or_none
from mo433.paths import resolve_inside

LOG = logging.getLogger("mo433")
ASSETS_CONFIG = "configs/assets.json"


class AssetError(RuntimeError):
    pass


def _download(url: str, dest: Path, timeout: float = 60.0) -> None:
    """Resumable download into ``dest`` (written as ``dest.part`` then renamed)."""
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "mo433-asset-fetch/1.0"})
    if have:
        req.add_header("Range", "bytes=%d-" % have)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        if have and status != 206:
            have = 0  # server ignored the range request: restart
        total = resp.headers.get("Content-Length")
        total = int(total) + have if total is not None else None
        mode = "ab" if have else "wb"
        done, last = have, time.time()
        with open(part, mode) as f:
            while True:
                block = resp.read(1 << 20)
                if not block:
                    break
                f.write(block)
                done += len(block)
                if time.time() - last > 10:
                    last = time.time()
                    LOG.info("  %s: %.1f MB%s", dest.name, done / 1e6, (" of %.1f MB" % (total / 1e6)) if total else "")
    if total is not None and part.stat().st_size != total:
        raise AssetError("incomplete download of %s (%d of %d bytes); rerun to resume" % (url, part.stat().st_size, total))
    os.replace(str(part), str(dest))


def _fetch(urls: List[str], dest: Path, allow_download: bool) -> str:
    if dest.exists():
        return "manually placed or previously downloaded"
    if not allow_download:
        raise AssetError("%s not found and downloads are disabled; place the file there manually" % dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in urls:
        try:
            LOG.info("downloading %s", url)
            _download(url, dest)
            return url
        except Exception as exc:  # try the next official mirror
            errors.append("%s: %s" % (url, exc))
            LOG.warning("download failed: %s", errors[-1])
    raise AssetError("could not download %s:\n  %s\nPlace the file manually at %s" % (dest.name, "\n  ".join(errors), dest))


def _safe_extract(tar_path: Path, members: List[str], out_dir: Path) -> None:
    out_dir = out_dir.resolve()
    with tarfile.open(str(tar_path), "r:gz") as tf:
        by_name = {m.name: m for m in tf.getmembers()}
        for name in members:
            m = by_name.get(name)
            if m is None:
                raise AssetError("tarball lacks expected member %s" % name)
            if not m.isfile() or m.issym() or m.islnk() or name.startswith("/") or ".." in Path(name).parts:
                raise AssetError("unsafe tar member %s" % name)
            target = (out_dir / name).resolve()
            if out_dir not in target.parents:
                raise AssetError("tar member escapes the data directory: %s" % name)
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(m)
            tmp = target.with_name(target.name + ".part")
            with open(tmp, "wb") as f:
                shutil.copyfileobj(src, f, 1 << 20)
            os.replace(str(tmp), str(target))


def fetch_assets(cfg: Dict[str, Any], only: Optional[str] = None, allow_download: bool = True,
                 keep_tarball: bool = True) -> Dict[str, Any]:
    from mo433.data import stl10

    acfg = read_json(resolve_inside(ASSETS_CONFIG, must_exist=True))
    downloads = resolve_inside(cfg["paths"]["downloads_dir"])
    stl_dir = resolve_inside(cfg["paths"]["stl10_dir"])
    weights = resolve_inside(cfg["paths"]["teacher_weights"])
    manifest_path = resolve_inside(cfg["paths"]["asset_manifest"])
    manifest = read_json_or_none(manifest_path) or {}
    if only in (None, "stl10"):
        s = acfg["stl10"]
        check_md5 = bool(cfg["data"].get("verify_reference_md5", True))
        have_bins = all((stl_dir / n).exists() for n in stl10.REFERENCE_MD5)
        rec: Dict[str, Any] = {"checked": now_iso(), "source_description": s["source"], "reference_md5_enforced": check_md5}
        if not have_bins:
            tar_path = downloads / s["filename"]
            rec["origin"] = _fetch(s["urls"], tar_path, allow_download)
            LOG.info("verifying %s", tar_path.name)
            md5 = file_digest(tar_path, "md5")
            rec["tarball_md5"] = md5
            rec["tarball_sha256"] = file_digest(tar_path, "sha256")
            if md5 != s["tarball_md5"]:
                if check_md5:
                    raise AssetError("STL-10 tarball MD5 %s != reference %s; delete %s and fetch again. If you verified "
                                     "the file another way, set data.verify_reference_md5=false in configs/study.json"
                                     % (md5, s["tarball_md5"], tar_path))
                LOG.warning("STL-10 tarball MD5 differs from the reference; continuing because "
                            "data.verify_reference_md5=false (structural checks still apply)")
            _safe_extract(tar_path, s["members"], stl_dir.parent)
            if not keep_tarball:
                tar_path.unlink()
        else:
            rec["origin"] = "binary files already present in %s" % stl_dir
        report = stl10.verify_files(stl_dir, stl10.OFFICIAL_COUNTS, check_md5, True)
        rec["files"] = {k: {"sha256": v.get("sha256"), "md5": v.get("md5"), "md5_match": v.get("md5_match"),
                            "bytes": v.get("bytes")} for k, v in report["files"].items()}
        rec["ok"] = report["ok"]
        rec["problems"] = report["problems"]
        manifest["stl10"] = rec
        if not report["ok"]:
            atomic_write_json(manifest_path, manifest)
            raise AssetError("STL-10 verification failed: %s" % report["problems"])
    if only in (None, "teacher"):
        t = acfg["teacher"]
        placed = downloads / t["filename"]
        rec = {"checked": now_iso(), "source_description": t["source"]}
        if not weights.exists() and placed.exists():
            weights.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(placed), str(weights))
            rec["origin"] = "manually placed in %s" % downloads
        else:
            rec["origin"] = _fetch(t["urls"], weights, allow_download)
        sha = file_digest(weights, "sha256")
        rec["sha256"] = sha
        rec["bytes"] = weights.stat().st_size
        pinned = t.get("sha256") or cfg["teacher"].get("expected_sha256")
        previous = (manifest.get("teacher") or {}).get("sha256")
        if pinned and pinned.lower() != sha:
            raise AssetError("teacher SHA-256 %s != pinned %s" % (sha, pinned))
        if previous and previous != sha:
            raise AssetError("teacher file changed since first acquisition (%s != %s)" % (sha, previous))
        rec["pinned_sha256"] = pinned
        rec["note"] = "no publisher checksum is available; the first verified SHA-256 is recorded and enforced afterwards"
        manifest["teacher"] = rec
    manifest["updated"] = now_iso()
    atomic_write_json(manifest_path, manifest)
    return manifest
