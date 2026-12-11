"""Download the official PDFs listed in the post-hoc retrieval protocol."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .benchmark import ROOT, digest, read_json, write_json
from .run import provenance


def fetch(output, group, url):
    name = group["issuer"].lower() + "-" + Path(urlsplit(url).path).name
    limit = 20 * 1024 * 1024
    with urlopen(Request(url, headers={"User-Agent": "DocuMind-Benchmark/1.0"}), timeout=35) as response:
        raw = response.read(limit + 1)
        final_url = response.geturl()
    if len(raw) > limit or not raw.startswith(b"%PDF-"):
        raise ValueError(f"Expected a PDF of at most {limit} bytes from {url}.")
    with (output / name).open("xb") as stream:
        stream.write(raw)
    return {"file": name, "issuer": group["issuer"], "catalog": group["catalog"], "url": url,
            "download_url": final_url, "sha256": sha256(raw).hexdigest(), "bytes": len(raw)}


def download(output):
    sources = ROOT / "phase5/public-sources.json"
    output.mkdir(parents=True)
    targets = [(group, url) for group in read_json(sources)["groups"] for url in group["urls"]]
    files = []
    errors = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for (group, url), job in zip(targets, [pool.submit(fetch, output, group, url) for group, url in targets], strict=True):
            try:
                row = job.result()
            except (OSError, ValueError) as error:
                errors.append({"url": url, "issuer": group["issuer"], "error": str(error)})
            else:
                files.append(row)
                print(row["file"], flush=True)
    write_json(output / "download-receipt.json", {**provenance(), "source_list_sha256": digest(sources),
                                                 "files": files, "errors": errors})
    if errors:
        raise ValueError(f"{len(errors)} PDF downloads failed. See the download receipt.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    download(parser.parse_args().output)
