# /// script
# dependencies = [
#   "python-dotenv",
#   "beautifulsoup4",
#   "markdown",
#   "duckdb",
#   "numpy",
#   "python-dateutil",
#   "docstring-parser",
#   "httpx",
#   "pydantic",
# ]
# ///

import base64
import csv
import glob
import json
import logging
import os
import re
import sqlite3
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

import dotenv
import duckdb
import ffmpeg
import markdown
import numpy as np
import pytesseract
import requests
import speech_recognition as sr
from bs4 import BeautifulSoup
from dateutil.parser import parse
from PIL import Image

from config import chat_api_key, chat_base_url, chat_model, setup_litellm_env

dotenv.load_dotenv()
RUNNING_IN_CODESPACES = "CODESPACES" in os.environ
RUNNING_IN_DOCKER = os.path.exists("/.dockerenv")
logging.basicConfig(level=logging.INFO)


DEFAULT_DATA_DIR = "/data"


def data_root() -> str:
    """Return the directory every tool is confined to.

    Reads DATA_DIR each call rather than at import, so a test or a caller can
    repoint it with monkeypatch.setenv without reloading the module.

    Returns:
        Absolute path of the data root, symlinks resolved. Default /data.
    """
    return os.path.realpath(os.environ.get("DATA_DIR") or DEFAULT_DATA_DIR)


def enforce_data_directory(path: str) -> str:
    """Ensure the given path resolves to a location inside the data root.

    Args:
        path: Path to check. Need not exist; the missing tail resolves lexically.

    Returns:
        The resolved absolute path, with symlinks and '..' segments collapsed.

    Raises:
        ValueError: If the resolved path is not the data root or a descendant.
    """
    allowed_root = data_root()
    abs_path = os.path.realpath(path)
    # why: the original check was abs_path.startswith(allowed_root), a string
    # prefix test that accepts any sibling whose name merely begins with the
    # root -- /data-backup/x and /database/x both passed. commonpath compares
    # whole path components, so only real descendants pass. realpath (not
    # abspath) also resolves symlinks, closing a link out of the root.
    if abs_path != allowed_root and os.path.commonpath([abs_path, allowed_root]) != allowed_root:
        raise ValueError(
            f"Access denied: {abs_path} is outside the allowed directory {allowed_root}"
        )
    return abs_path


def ensure_local_path(path: str) -> str:
    """Map a task-supplied path onto the data root and enforce the boundary.

    The agent is prompted to work in /data, so '/data/x.txt' is the usual
    input. That literal prefix is rewritten onto whatever data_root() is, which
    lets the same tool code run in Docker (root really is /data) and under test
    (root is a temporary directory). A relative path is taken as root-relative.

    Args:
        path: Absolute '/data/...' path, or a path relative to the data root.

    Returns:
        The resolved absolute path inside the data root.

    Raises:
        ValueError: If the path escapes the data root.
    """
    # why: the original resolved relative paths against os.getcwd() and then
    # required the result to be under /data. Outside Docker those two branches
    # contradicted each other and every tool raised Access denied, so nothing
    # ran locally or under test.
    root = data_root()
    p = os.path.normpath(path)
    if p == DEFAULT_DATA_DIR:
        p = root
    elif p.startswith(DEFAULT_DATA_DIR + os.sep):
        p = os.path.join(root, p[len(DEFAULT_DATA_DIR) + 1 :])
    elif not os.path.isabs(p):
        p = os.path.join(root, p)
    return enforce_data_directory(p)


def _ensure_parent(path: str) -> str:
    """Create the parent directory of path if it is missing.

    Args:
        path: A file path inside the data root.

    Returns:
        The same path, unchanged.
    """
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    return path


def format_file_with_prettier(file_path: str, prettier_version: str):
    """Format file with Prettier; create sample markdown if missing."""
    input_file_path = ensure_local_path(file_path)
    if not os.path.exists(input_file_path):
        d = os.path.dirname(input_file_path)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(input_file_path, "w", encoding="utf-8") as f:
            f.write("# Sample Markdown\nThis is a sample markdown file.")
    # why: shell=True with a list argv passes only the first element to the
    # shell on POSIX and makes the rest $0, $1... so prettier never saw the
    # file and the step silently did nothing.
    result = subprocess.run(
        ["npx", "--yes", f"prettier@{prettier_version}", "--write", input_file_path],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        logging.error("Prettier failed: %s", result.stderr)
        raise RuntimeError(f"Prettier failed with exit code {result.returncode}")


def query_gpt(user_input: str, task: str):
    setup_litellm_env()
    base = chat_base_url().rstrip("/")
    key = chat_api_key()
    model = chat_model()
    resp = requests.post(
        f"{base}/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": "JUST SO WHAT IS ASKED\n"
                    "YOUR output is part of a program, using tool functions" + task,
                },
                {"role": "user", "content": user_input},
            ],
        },
    )
    resp.raise_for_status()
    return resp.json()


def extract_text_with_tesseract(image_path: str, lang: Optional[str] = None) -> str:
    """Extract text from the image using Tesseract OCR. lang: e.g. eng (optional)."""
    try:
        img = Image.open(image_path)
        kwargs: dict = {}
        if lang:
            kwargs["lang"] = lang
        out = pytesseract.image_to_string(img, **kwargs).strip()
        if not out:
            logging.warning("OCR returned no text for %s", image_path)
        return out
    except Exception as e:
        logging.error("OCR extraction failed: %s", e)
        return ""


def _image_format_from_path(path: str) -> str:
    """Infer image format from path; fallback to png."""
    suf = path.rsplit(".", 1)[-1].lower() if "." in path else ""
    allowed = {"png", "jpg", "jpeg", "gif", "webp", "bmp"}
    return suf if suf in allowed else "png"


def query_gpt_image(image_path: str, task: str):
    """Run OCR, encode image, send OCR text + image to the LLM. Uses config (OpenAI/OpenRouter)."""
    setup_litellm_env()
    base = chat_base_url().rstrip("/")
    key = chat_api_key()
    model = chat_model()
    image_format = _image_format_from_path(image_path)
    ocr_text = extract_text_with_tesseract(image_path)
    with open(image_path, "rb") as f:
        base64_image = base64.b64encode(f.read()).decode("utf-8")
    messages = [
        {
            "role": "system",
            "content": (
                "Extract the required input exactly as shown. "
                "Return only the final result without additional commentary."
            ),
        },
        {
            "role": "user",
            "content": f"{task}. Here is the OCR extracted text from the image: {ocr_text}",
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Additionally, please refer to the image:"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/{image_format};base64,{base64_image}"},
                },
            ],
        },
    ]
    resp = requests.post(
        f"{base}/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"model": model, "messages": messages},
    )
    resp.raise_for_status()
    return resp.json()


def query_database(db_file: str, output_file: str, query: str, query_params: Tuple):
    """Run a SQL query on SQLite and write the single result to output_file."""
    db_file_path = ensure_local_path(db_file)
    output_file_path = _ensure_parent(ensure_local_path(output_file))
    conn = sqlite3.connect(db_file_path)
    cursor = conn.cursor()
    try:
        cursor.execute(query, query_params)
        result = cursor.fetchone()
        output_data = result[0] if result else "No results found."
        with open(output_file_path, "w", encoding="utf-8") as f:
            f.write(str(output_data))
    except sqlite3.Error as e:
        logging.error("query_database failed: %s", e)
        raise
    finally:
        conn.close()


def extract_specific_text_using_llm(
    input_file: str,
    output_file: str,
    task: str,
    max_chars: Optional[int] = None,
):
    """Extract text from input_file per task via an LLM and write it to output_file.

    max_chars truncates the input when set.
    """
    input_file_path = ensure_local_path(input_file)
    output_file_path = _ensure_parent(ensure_local_path(output_file))
    with open(input_file_path, "r", encoding="utf-8") as f:
        text_info = f.read()
    if max_chars is not None and len(text_info) > max_chars:
        text_info = text_info[:max_chars] + "\n[... truncated ...]"
        logging.info("extract_specific_text_using_llm: truncated input to %d chars", max_chars)
    for attempt in range(2):
        try:
            resp = query_gpt(text_info, task)
            content = resp["choices"][0]["message"]["content"]
            with open(output_file_path, "w", encoding="utf-8") as f:
                f.write(content)
            return
        except requests.exceptions.RequestException as e:
            if attempt == 0:
                logging.warning(
                    "extract_specific_text_using_llm: attempt 1 failed, retrying: %s", e
                )
                time.sleep(1)
            else:
                logging.error("extract_specific_text_using_llm failed: %s", e)
                raise RuntimeError("Extract failed after retry.") from e


def get_embeddings(texts: List[str]):
    setup_litellm_env()
    base = chat_base_url().rstrip("/")
    key = chat_api_key()
    emb_model = "text-embedding-3-small"
    resp = requests.post(
        f"{base}/embeddings",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"model": emb_model, "input": texts},
    )
    resp.raise_for_status()
    return np.array([e["embedding"] for e in resp.json()["data"]])


def get_similar_text_using_embeddings(input_file: str, output_file: str, no_of_similar_texts: int):
    """Find the most similar line pairs by embedding similarity.

    Writes up to no_of_similar_texts distinct lines to output_file.
    """
    input_file_path = ensure_local_path(input_file)
    output_file_path = _ensure_parent(ensure_local_path(output_file))
    with open(input_file_path, "r", encoding="utf-8") as f:
        documents = [line.strip() for line in f.readlines()]
    if not documents:
        with open(output_file_path, "w", encoding="utf-8") as f:
            pass
        return
    line_embeddings = get_embeddings(documents)
    sim = np.dot(line_embeddings, line_embeddings.T)
    np.fill_diagonal(sim, -1)
    n = len(documents)
    triu_i, triu_j = np.triu_indices(n, k=1)
    vals = sim[triu_i, triu_j]
    order = np.argsort(-vals)
    seen: set[int] = set()
    lines_out: List[str] = []
    for idx in order:
        if len(lines_out) >= no_of_similar_texts:
            break
        i, j = int(triu_i[idx]), int(triu_j[idx])
        for k in (i, j):
            if k not in seen:
                seen.add(k)
                lines_out.append(documents[k])
                if len(lines_out) >= no_of_similar_texts:
                    break
    with open(output_file_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines_out))


def extract_text_from_image(
    image_path: str,
    output_file: str,
    task: str,
    strip_spaces: bool = False,
    ocr_only: bool = False,
):
    """Extract text from an image with OCR and an LLM.

    task describes what to extract. strip_spaces removes spaces from the
    result. ocr_only skips the LLM and writes the raw OCR text.
    """
    image_path_secure = ensure_local_path(image_path)
    output_file_path = _ensure_parent(ensure_local_path(output_file))
    if ocr_only:
        content = extract_text_with_tesseract(image_path_secure)
    else:
        resp = query_gpt_image(image_path_secure, task)
        content = resp["choices"][0]["message"]["content"]
    if strip_spaces:
        content = content.replace(" ", "")
    with open(output_file_path, "w", encoding="utf-8") as f:
        f.write(content)


def extract_specific_content_and_create_index(
    input_file: str, output_file: str, extension: str, content_marker: str
):
    """Index files by extension; extract first content_marker line per file; write JSON index."""
    input_file_path = ensure_local_path(input_file)
    output_file_path = _ensure_parent(ensure_local_path(output_file))
    pattern = os.path.join(input_file_path, "**", f"*{extension}")
    extension_files = glob.glob(pattern, recursive=True)
    index: Dict[str, str] = {}
    for fp in extension_files:
        title = None
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith(content_marker):
                    # why: lstrip() strips a character SET, so lstrip("## ")
                    # also ate leading '#' and spaces belonging to the title.
                    title = line[len(content_marker) :].strip()
                    break
        index[os.path.relpath(fp, input_file_path)] = title or ""
    with open(output_file_path, "w", encoding="utf-8") as jf:
        json.dump(index, jf, indent=2, sort_keys=True)


def process_and_write_logfiles(
    input_file: str, output_file: str, num_logs: int = 10, num_of_lines: int = 1
):
    """Process num_logs most recent log files; write num_of_lines from each to output_file."""
    input_file_path = ensure_local_path(input_file)
    output_file_path = _ensure_parent(ensure_local_path(output_file))
    log_files = glob.glob(os.path.join(input_file_path, "*.log"))
    log_files.sort(key=os.path.getmtime, reverse=True)
    recent = log_files[:num_logs]
    with open(output_file_path, "w", encoding="utf-8") as out:
        for lf in recent:
            with open(lf, "r", encoding="utf-8") as inf:
                for _ in range(num_of_lines):
                    line = inf.readline()
                    if not line:
                        break
                    out.write(line)


def sort_json_by_keys(input_file: str, output_file: str, keys: list):
    """Sort JSON array by keys; write to output_file."""
    input_file_path = ensure_local_path(input_file)
    output_file_path = _ensure_parent(ensure_local_path(output_file))
    with open(input_file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    with open(output_file_path, "w", encoding="utf-8") as f:
        json.dump(sorted(data, key=lambda x: tuple(x[k] for k in keys)), f)


def count_occurrences(
    input_file: str,
    output_file: str,
    date_component: Optional[str] = None,
    target_value: Optional[int] = None,
    custom_pattern: Optional[str] = None,
):
    """Count date components or regex matches in a file and write the count.

    Args:
        input_file: File to scan, one candidate per line.
        output_file: Where the count is written.
        date_component: One of weekday, month, year, leap_year.
        target_value: Required for weekday, month and year. weekday follows
            datetime.weekday(): Monday=0 through Sunday=6. month is 1-12.
        custom_pattern: Regular expression; a line matching it is counted and
            no date parsing is attempted for that line.

    Raises:
        ValueError: If neither custom_pattern nor date_component is given, or
            if a component needing target_value is given without one.
    """
    if not custom_pattern and not date_component:
        raise ValueError("Provide either custom_pattern or date_component.")
    if date_component in ("weekday", "month", "year") and target_value is None:
        raise ValueError("target_value required for weekday/month/year.")
    input_file_path = ensure_local_path(input_file)
    output_file_path = _ensure_parent(ensure_local_path(output_file))
    count = 0
    with open(input_file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if custom_pattern and re.search(custom_pattern, line):
                count += 1
                continue
            try:
                pd = parse(line)
            except (ValueError, OverflowError):
                logging.debug("Skipping invalid date: %s", line[:80])
                continue
            if date_component == "weekday" and pd.weekday() == target_value:
                count += 1
            elif date_component == "month" and pd.month == target_value:
                count += 1
            elif date_component == "year" and pd.year == target_value:
                count += 1
            elif date_component == "leap_year" and (
                pd.year % 4 == 0 and (pd.year % 100 != 0 or pd.year % 400 == 0)
            ):
                count += 1
    with open(output_file_path, "w", encoding="utf-8") as f:
        f.write(str(count))


def install_and_run_script(package: str, args: list, *, script_url: str):
    """Install a package, download a script and run it with uv.

    Use only when the task says download or gives an https URL. The script is
    downloaded into the data root and run with that as the working directory.
    """
    if package == "uvicorn":
        subprocess.run(["pip", "install", "uv"], check=True)
    else:
        subprocess.run(["pip", "install", package], check=True)
    # why: curl -O writes to the process working directory, which is outside
    # the data root, so this tool escaped the sandbox every time it ran.
    root = data_root()
    os.makedirs(root, exist_ok=True)
    script_name = script_url.rstrip("/").split("/")[-1]
    script_path = enforce_data_directory(os.path.join(root, script_name))
    subprocess.run(["curl", "-fsSL", "-o", script_path, script_url], check=True)
    cmd = ["uv", "run", script_path] + ([str(a) for a in args] if args else [])
    subprocess.run(cmd, check=True, cwd=root)


def fetch_data_from_api_and_save(
    url: str, output_file: str, generated_prompt: str, params: Optional[Dict[str, Any]] = None
):
    """GET URL and save JSON to output_file; if GET fails and params has headers/data, try POST."""
    out_path = _ensure_parent(ensure_local_path(output_file))
    err: Optional[Exception] = None
    try:
        r = requests.get(url)
        r.raise_for_status()
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(r.json(), f, indent=4)
        return
    except requests.exceptions.RequestException as e:
        err = e
        logging.warning("GET %s failed: %s", url, e)
    if params and "headers" in params and "data" in params:
        try:
            r = requests.post(url, headers=params["headers"], json=params["data"])
            r.raise_for_status()
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(r.json(), f, indent=4)
            return
        except requests.exceptions.RequestException as e:
            err = e
            logging.warning("POST %s failed: %s", url, e)
    raise RuntimeError(f"Fetch failed: {err}") from err


def clone_git_repo_and_commit(repo_url: str, output_dir: str, commit_message: str):
    """Clone repo to output_dir, add all, commit with message."""
    out_path = _ensure_parent(ensure_local_path(output_dir))
    if os.path.isdir(out_path) and os.listdir(out_path):
        raise ValueError(f"Refusing to clone into non-empty directory: {out_path}")
    subprocess.run(["git", "clone", repo_url, out_path], check=True)
    subprocess.run(["git", "add", "-A"], cwd=out_path, check=True)
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=out_path,
        check=True,
        capture_output=True,
        text=True,
    )
    if not status.stdout.strip():
        logging.info("clone_git_repo_and_commit: nothing to commit in %s", out_path)
        return
    # why: a fresh clone in a container has no user.email, so commit exits 128.
    # Set it on this invocation only rather than touching global config.
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=llm-automation-agent",
            "-c",
            "user.email=llm-automation-agent@localhost",
            "commit",
            "-m",
            commit_message,
        ],
        cwd=out_path,
        check=True,
    )


def run_sql_query_on_database(
    database_file: str, query: str, output_file: str, is_sqlite: bool = True
):
    """Run SQL on SQLite or DuckDB; write rows to output_file."""
    db_path = ensure_local_path(database_file)
    out_path = _ensure_parent(ensure_local_path(output_file))
    conn = None
    try:
        conn = sqlite3.connect(db_path) if is_sqlite else duckdb.connect(db_path)
        cur = conn.cursor()
        cur.execute(query)
        rows = cur.fetchall()
        with open(out_path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(str(row) + "\n")
    except (sqlite3.Error, duckdb.Error) as e:
        logging.error("run_sql_query_on_database failed: %s", e)
        raise
    finally:
        if conn is not None:
            conn.close()


def scrape_webpage(url: str, output_file: str):
    """Fetch URL, parse HTML, write prettified HTML to output_file."""
    r = requests.get(url)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    out_path = _ensure_parent(ensure_local_path(output_file))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(soup.prettify())


def compress_image(input_file: str, output_file: str, quality: int = 50):
    """Save image at input_file to output_file with given quality (1-95)."""
    inp = ensure_local_path(input_file)
    out = _ensure_parent(ensure_local_path(output_file))
    img = Image.open(inp)
    fmt = (os.path.splitext(out)[1].lstrip(".") or "png").lower()
    if fmt in ("jpg", "jpeg"):
        # why: Pillow raises OSError saving an RGBA or P image as JPEG, which
        # has no alpha channel. Flatten onto white first.
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGBA")
            bg = Image.new("RGB", img.size, (255, 255, 255))
            bg.paste(img, mask=img.split()[-1])
            img = bg
        img.save(out, quality=quality, optimize=True)
    else:
        # why: quality is meaningless for PNG and other lossless formats;
        # passing it is harmless but optimize is what actually shrinks them.
        img.save(out, optimize=True)


def transcribe_audio(
    input_file: str,
    output_file: str,
    language: str = "en-US",
):
    """Transcribe MP3 or WAV audio to text and write it to output_file.

    Uses Google Speech Recognition. language is a tag such as en-US, or None
    to let the service choose.
    """
    inp = ensure_local_path(input_file)
    out = _ensure_parent(ensure_local_path(output_file))
    # why: the scratch file must land inside whatever the data root is, not a
    # hardcoded /data, or the tool breaks wherever the root has been repointed.
    root = data_root()
    os.makedirs(root, exist_ok=True)
    temp_wav = os.path.join(root, "temp_transcribe.wav")
    rec = sr.Recognizer()
    try:
        try:
            with sr.AudioFile(inp) as src:
                audio = rec.record(src)
        except Exception:
            ffmpeg.input(inp).output(
                temp_wav, format="wav", acodec="pcm_s16le", ac=1, ar="16000"
            ).overwrite_output().run(capture_stdout=True, capture_stderr=True)
            with sr.AudioFile(temp_wav) as src:
                audio = rec.record(src)
        kwargs: dict = {}
        if language:
            kwargs["language"] = language
        try:
            text = rec.recognize_google(audio, **kwargs)
        except sr.UnknownValueError as e:
            logging.error("Transcription failed (no speech or unclear): %s", e)
            raise RuntimeError("Transcription failed: audio unclear or no speech detected.") from e
        except sr.RequestError as e:
            logging.error("Transcription failed (API error): %s", e)
            raise RuntimeError("Transcription failed: Google Speech API error.") from e
        d = os.path.dirname(out)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(_ensure_parent(out), "w", encoding="utf-8") as f:
            f.write(text)
    finally:
        if os.path.exists(temp_wav):
            try:
                os.remove(temp_wav)
            except OSError:
                pass


def convert_markdown_to_html(input_file: str, output_file: str):
    """Convert Markdown to HTML (extra, codehilite, toc); write to output_file."""
    inp = ensure_local_path(input_file)
    out = _ensure_parent(ensure_local_path(output_file))
    with open(inp, "r", encoding="utf-8") as f:
        md = f.read()
    html = markdown.markdown(
        md,
        extensions=["extra", "codehilite", "toc"],
        extension_configs={
            "codehilite": {"linenums": False, "guess_lang": False},
            "toc": {"permalink": True},
        },
    )
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)


def filter_csv(input_file: str, column: str, value: str, output_file: str):
    """Filter CSV by column=value; write matching rows as JSON to output_file."""
    inp = ensure_local_path(input_file)
    out = _ensure_parent(ensure_local_path(output_file))
    results = []
    with open(inp, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if column in row and row[column] == value:
                results.append(row)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


def download_file(url: str, output_path: str) -> str:
    """Download URL to output_path."""
    r = requests.get(url)
    r.raise_for_status()
    out = _ensure_parent(ensure_local_path(output_path))
    with open(out, "wb") as f:
        f.write(r.content)
    return out
