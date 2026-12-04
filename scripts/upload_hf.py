"""Upload ONE file to a private Hugging Face dataset repository (the upload command of scripts/self_terminate.sh):
  python scripts/upload_hf.py FILE [--repo USER/NAME] [--path-in-repo P]
  LACTTA_UPLOAD_CMD='python scripts/upload_hf.py "$RESULTS_ZIP"'      (with HF_TOKEN and LACTTA_HF_REPO in the environment)
The repository is --repo or LACTTA_HF_REPO; it is created as PRIVATE if it does not exist (an existing one is not changed).
The token is read from the standard HF_TOKEN variable (a token with write access); it is never printed, written to disk
or put into a URL. Path in the repository: <hostname>/<file name> unless --path-in-repo is given (several machines can
upload files of the same name). 3 attempts; exit code 0 only after a successful upload; prints the hf:// path.
The upload always goes to https://huggingface.co (LACTTA_HF_UPLOAD_ENDPOINT to change it), NOT to HF_ENDPOINT: a download
mirror such as hf-mirror.com is read-only and must never receive the token. From a machine in mainland China
huggingface.co may be unreachable, so the upload may fail there (copy the results by hand then)."""
import argparse
import os
import socket
import sys
import time


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("file")
    ap.add_argument("--repo", default=os.environ.get("LACTTA_HF_REPO"))
    ap.add_argument("--path-in-repo", default=None)
    a = ap.parse_args(argv)
    token = os.environ.get("HF_TOKEN")
    if not a.repo: print("upload_hf: no repository (--repo or LACTTA_HF_REPO)"); return 2
    if not token: print("upload_hf: HF_TOKEN is not set"); return 2
    if not os.path.isfile(a.file): print(f"upload_hf: no file {a.file}"); return 2
    path = a.path_in_repo or f"{socket.gethostname()}/{os.path.basename(a.file)}"
    from huggingface_hub import HfApi
    api = HfApi(endpoint=os.environ.get("LACTTA_HF_UPLOAD_ENDPOINT", "https://huggingface.co"), token=token)
    for i in range(3):
        try:
            api.create_repo(a.repo, repo_type="dataset", private=True, exist_ok=True)
            api.upload_file(path_or_fileobj=a.file, path_in_repo=path, repo_id=a.repo, repo_type="dataset")
            print(f"uploaded {a.file} ({os.path.getsize(a.file)} bytes) -> hf://datasets/{a.repo}/{path}", flush=True); return 0
        except Exception as e:
            print(f"upload_hf: attempt {i + 1} failed: {type(e).__name__}: {e}".replace(token, "<HF_TOKEN>"), flush=True)
            if i < 2: time.sleep(float(os.environ.get("LACTTA_HF_PAUSE_S", 20)))
    return 1


if __name__ == "__main__":
    sys.exit(main())
