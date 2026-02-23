from fastapi import FastAPI, Request
from fastapi import UploadFile, File, Form
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from typing import List
from pypdf import PdfReader
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from io import BytesIO
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Literal, Optional
from openai import OpenAI
from dotenv import load_dotenv
import os
import json
import base64
import asyncio
import subprocess
import shutil
from tempfile import TemporaryDirectory, NamedTemporaryFile
from pathlib import Path
import re

try:
    from docx import Document
except ImportError:
    Document = None

# 录音格式：支持 Whisper / 通义千问 转写并带时间戳
AUDIO_EXTENSIONS = (".mp3", ".wav", ".m4a", ".webm", ".ogg", ".flac", ".mp4", ".mpeg", ".mpga")
WHISPER_MAX_BYTES = 20 * 1024 * 1024
CHUNK_DURATION_MS = 9 * 60 * 1000  # Whisper 分块 9 分钟
TONGYI_ASR_CHUNK_MS = 3 * 60 * 1000  # 通义短音频 3 分钟一块（约 10MB 限制）
DASHSCOPE_ASR_URL = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
DASHSCOPE_FILES_URL = "https://dashscope.aliyuncs.com/api/v1/files"
DASHSCOPE_ASR_TRANSCRIPTION_URL = "https://dashscope.aliyuncs.com/api/v1/services/audio/asr/transcription"
DASHSCOPE_TASKS_URL = "https://dashscope.aliyuncs.com/api/v1/tasks"

load_dotenv()
# 可选：DASHSCOPE_ASR_MODEL=fun-asr 时使用 Fun-ASR（需公网 URL，先上传文件取 URL）；不设或非 fun-asr 时用千问3-ASR-Flash
DASHSCOPE_ASR_MODEL = (os.getenv("DASHSCOPE_ASR_MODEL", "") or "").strip().lower()

# 主模型（组会纪要、发言人识别等）：可用 OpenRouter 走 GPT-4o
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
)

# 模型选择：在 .env 中设置 OPENAI_MODEL 可覆盖默认值。推荐见 模型推荐.md
MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-4o")

# 录音转写专用：OpenRouter 不支持 Whisper。若主模型用 OpenRouter（OPENAI_API_KEY），此处填 OpenAI 的 Key 专用于转写；不填则转写也用主 client（或通义）
WHISPER_API_KEY = os.getenv("OPENAI_WHISPER_API_KEY", "").strip()
WHISPER_BASE_URL = os.getenv("OPENAI_WHISPER_BASE_URL", "https://api.openai.com/v1").strip()

def _get_whisper_client():
    if WHISPER_API_KEY:
        return OpenAI(api_key=WHISPER_API_KEY, base_url=WHISPER_BASE_URL or "https://api.openai.com/v1")
    return client

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).parent / "static"

@app.get("/")
async def serve_index():
    return FileResponse(str(STATIC_DIR / "index.html"))

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class MeetingInfo(BaseModel):
    time: str
    topic: str
    roles: List[str]


class GenerateRecordRequest(BaseModel):
    meetingInfo: MeetingInfo
    transcript: str
    pptSummary: Optional[str] = ""
    papersSummary: Optional[str] = ""


@app.post("/generate-record")
def extract_pdf_text(file: UploadFile) -> str:
    try:
        reader = PdfReader(BytesIO(file.file.read()))
        texts = []
        for i, page in enumerate(reader.pages):
            txt = page.extract_text() or ""
            if txt.strip():
                texts.append(f"[PDF 第{i+1}页]\n{txt}")
        return "\n\n".join(texts)
    except Exception as e:
        return f"[PDF 解析失败: {str(e)}]"

def extract_ppt_text(file: UploadFile) -> str:
    try:
        prs = Presentation(BytesIO(file.file.read()))
        texts = []
        for i, slide in enumerate(prs.slides):
            slide_text = []
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    slide_text.append(shape.text)
            if slide_text:
                texts.append(f"[PPT 第{i+1}页]\n" + "\n".join(slide_text))
        return "\n\n".join(texts)
    except Exception as e:
        return f"[PPT 解析失败: {str(e)}]"


def extract_docx_text(file: UploadFile) -> str:
    if Document is None:
        return "[Word 解析失败: 未安装 python-docx]"
    try:
        file_bytes = BytesIO(file.file.read())
        doc = Document(file_bytes)
        texts = []
        for para in doc.paragraphs:
            if para.text.strip():
                texts.append(para.text)
        return "\n".join(texts)
    except Exception as e:
        return f"[Word 解析失败: {str(e)}]"


def extract_pdf_text_bytes(content: bytes) -> str:
    try:
        reader = PdfReader(BytesIO(content))
        texts = []
        for i, page in enumerate(reader.pages):
            txt = page.extract_text() or ""
            if txt.strip():
                texts.append(f"[PDF 第{i+1}页]\n{txt}")
        return "\n\n".join(texts)
    except Exception as e:
        return f"[PDF 解析失败: {str(e)}]"


def extract_pdf_pages_with_images(content: bytes) -> list:
    """按页提取 PDF：每页返回 { page, text, image }，image 为 base64 数据 URL。无 PyMuPDF 时仅返回 text。"""
    try:
        import fitz  # type: ignore  # PyMuPDF
    except ImportError:
        try:
            reader = PdfReader(BytesIO(content))
            return [
                {"page": i + 1, "text": (p.extract_text() or "").strip(), "image": None}
                for i, p in enumerate(reader.pages)
            ]
        except Exception:
            return []
    try:
        doc = fitz.open(stream=content, filetype="pdf")  # type: ignore
        pages = []
        for i in range(len(doc)):
            page = doc[i]
            text = (page.get_text() or "").strip()
            pix = page.get_pixmap(dpi=144)
            png_bytes = pix.tobytes("png")
            b64 = base64.b64encode(png_bytes).decode("ascii")
            pages.append({
                "page": i + 1,
                "text": text,
                "image": f"data:image/png;base64,{b64}",
            })
        doc.close()
        return pages
    except Exception:
        try:
            reader = PdfReader(BytesIO(content))
            return [
                {"page": i + 1, "text": (p.extract_text() or "").strip(), "image": None}
                for i, p in enumerate(reader.pages)
            ]
        except Exception:
            return []


def extract_docx_text_bytes(content: bytes) -> str:
    if Document is None:
        return "[Word 解析失败: 未安装 python-docx]"
    try:
        doc = Document(BytesIO(content))
        texts = []
        for para in doc.paragraphs:
            if para.text.strip():
                texts.append(para.text)
        return "\n".join(texts)
    except Exception as e:
        return f"[Word 解析失败: {str(e)}]"


def _format_timestamp(seconds: float) -> str:
    """将秒数转为 [HH:MM:SS] 或 [MM:SS] 格式。"""
    if seconds is None or seconds < 0:
        return "[00:00]"
    s = int(seconds)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"[{h:02d}:{m:02d}:{s:02d}]"
    return f"[{m:02d}:{s:02d}]"


def _transcribe_chunk_tongyi(wav_base64: str, filename: str, start_sec: float, duration_sec: float) -> tuple:
    """用通义千问 千问3-ASR-Flash 转写一段短音频（base64），返回 (text, segment_dict)。"""
    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        return "", None
    data_uri = f"data:audio/wav;base64,{wav_base64}"
    payload = {
        "model": "qwen3-asr-flash",
        "input": {
            "messages": [
                {"role": "system", "content": [{"text": ""}]},
                {"role": "user", "content": [{"audio": data_uri}]},
            ]
        },
        "parameters": {"asr_options": {"enable_itn": False}},
    }
    import urllib.request
    req = urllib.request.Request(
        DASHSCOPE_ASR_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode())
    except Exception as e:
        return "", None
    try:
        choices = (data.get("output") or {}).get("choices") or []
        if not choices:
            return "", None
        content = (choices[0].get("message") or {}).get("content") or []
        text = ""
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                text = (text + " " + item["text"]).strip()
        if not text:
            return "", None
        label = _format_timestamp(start_sec)
        end_sec = start_sec + duration_sec
        return text, {
            "start": start_sec,
            "end": end_sec,
            "text": text,
            "source_name": filename,
            "timestamp_label": label,
            "speaker": "",
        }
    except Exception:
        return "", None


def _upload_dashscope_file(content: bytes, filename: str) -> Optional[str]:
    """上传音频到 DashScope 文件服务，返回可公网访问的 file URL；失败返回 None。"""
    import urllib.request
    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        return None
    ext = (Path(filename).suffix or "").lower() or ".mp3"
    mime = "audio/mpeg" if ext in (".mp3", ".mpga", ".mpeg") else "audio/wav" if ext == ".wav" else "audio/mp4" if ext == ".m4a" else "application/octet-stream"
    safe_name = Path(filename).name or "audio" + ext
    boundary = "----WebKitFormBoundary" + os.urandom(16).hex()
    body = (
        b"--" + boundary.encode() + b"\r\n"
        b'Content-Disposition: form-data; name="file"; filename="' + safe_name.encode("utf-8") + b'"\r\n'
        b"Content-Type: " + mime.encode() + b"\r\n\r\n"
        + content + b"\r\n"
        b"--" + boundary.encode() + b"\r\n"
        b'Content-Disposition: form-data; name="purpose"\r\n\r\n'
        b"file-extract\r\n"
        b"--" + boundary.encode() + b"--\r\n"
    )
    req = urllib.request.Request(
        DASHSCOPE_FILES_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "multipart/form-data; boundary=" + boundary,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode())
    except Exception:
        return None
    file_id = None
    for key in ("uploaded_files", "data"):
        arr = data.get(key)
        if isinstance(arr, list) and arr and isinstance(arr[0], dict):
            file_id = arr[0].get("file_id") or arr[0].get("id")
            break
    if not file_id:
        file_id = data.get("file_id") or (data.get("data") or {}).get("file_id")
    if not file_id:
        return None
    get_req = urllib.request.Request(
        f"{DASHSCOPE_FILES_URL}/{file_id}",
        headers={"Authorization": f"Bearer {api_key}"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(get_req, timeout=30) as resp:
            info = json.loads(resp.read().decode())
    except Exception:
        return None
    return (info.get("data") or info.get("output") or info).get("url")


def _transcribe_with_fun_asr(content: bytes, filename: str) -> tuple:
    """
    使用通义 Fun-ASR 转写：上传文件取 URL → 提交异步任务 → 轮询 → 解析 transcription_url。
    返回 (timestamped_text, segments_list)，失败返回 ("", [])。
    """
    import urllib.request
    import time
    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        return "", []
    file_url = _upload_dashscope_file(content, filename)
    if not file_url:
        return "", []
    payload = {"model": "fun-asr", "input": {"file_urls": [file_url]}}
    req = urllib.request.Request(
        DASHSCOPE_ASR_TRANSCRIPTION_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "X-DashScope-Async": "enable",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            out = json.loads(resp.read().decode())
    except Exception:
        return "", []
    task_id = (out.get("output") or out).get("task_id") or out.get("task_id")
    if not task_id:
        return "", []
    for _ in range(300):
        try:
            treq = urllib.request.Request(
                f"{DASHSCOPE_TASKS_URL}/{task_id}",
                headers={"Authorization": f"Bearer {api_key}"},
                method="GET",
            )
            with urllib.request.urlopen(treq, timeout=30) as resp:
                task = json.loads(resp.read().decode())
        except Exception:
            time.sleep(2)
            continue
        status = (task.get("output") or task).get("task_status") or task.get("task_status")
        if status == "SUCCEEDED":
            break
        if status == "FAILED":
            return "", []
        time.sleep(2)
    else:
        return "", []
    results = (task.get("output") or task).get("results") or []
    segments_out = []
    all_lines = []
    for r in results:
        trans_url = r.get("transcription_url")
        if not trans_url:
            continue
        try:
            with urllib.request.urlopen(urllib.request.Request(trans_url), timeout=60) as resp:
                trans = json.loads(resp.read().decode())
        except Exception:
            continue
        transcripts = trans.get("transcripts") or trans.get("transcription") or []
        if isinstance(transcripts, dict):
            transcripts = transcripts.get("sentences") or []
        for t in transcripts:
            sents = t.get("sentences") if isinstance(t, dict) else []
            if not sents and isinstance(t, dict) and "text" in t:
                sents = [t]
            for s in sents:
                if not isinstance(s, dict):
                    continue
                begin_ms = s.get("begin_time", 0) or 0
                end_ms = s.get("end_time", 0) or 0
                text = (s.get("text") or "").strip()
                if not text:
                    continue
                start_sec = begin_ms / 1000.0
                end_sec = end_ms / 1000.0
                label = _format_timestamp(start_sec)
                speaker = ""
                if s.get("speaker_id") is not None:
                    speaker = f"说话人{s.get('speaker_id')}"
                seg = {
                    "start": start_sec,
                    "end": end_sec,
                    "text": text,
                    "source_name": filename,
                    "timestamp_label": label,
                    "speaker": speaker,
                }
                segments_out.append(seg)
                all_lines.append(f"{label} {text}")
    if not segments_out:
        return "", []
    return "\n".join(all_lines), segments_out


def _transcribe_one_file(file_path: str, filename: str, time_offset: float = 0.0) -> tuple:
    """转写单个音频文件，返回 (lines, segments)，segments 带 time_offset。"""
    segments_out = []
    lines = []
    with open(file_path, "rb") as f:
        result = _get_whisper_client().audio.transcriptions.create(
            model="whisper-1",
            file=f,
            response_format="verbose_json",
            timestamp_granularities=["segment"],
        )
    segments = getattr(result, "segments", None) or []
    for seg in segments:
        start = (getattr(seg, "start", 0) or 0) + time_offset
        end = (getattr(seg, "end", 0) or 0) + time_offset
        text = (getattr(seg, "text", None) or "").strip()
        if not text:
            continue
        label = _format_timestamp(start)
        lines.append(f"{label} {text}")
        segments_out.append({
            "start": start,
            "end": end,
            "text": text,
            "source_name": filename,
            "timestamp_label": label,
            "speaker": "",
        })
    return lines, segments_out


def _transcribe_with_tongyi(content: bytes, filename: str) -> tuple:
    """
    优先使用通义千问（千问3-ASR-Flash）转写，支持长音频分块。无 DASHSCOPE_API_KEY 或失败时返回 ("", [])。
    """
    if not content or not os.getenv("DASHSCOPE_API_KEY", "").strip():
        return "", []
    try:
        from pydub import AudioSegment
    except ImportError:
        return "", []
    ext = (Path(filename).suffix or ".mp3").lower()
    if ext not in (".mp3", ".wav", ".m4a", ".webm", ".ogg", ".flac", ".mp4", ".mpeg", ".mpga"):
        ext = ".mp3"
    with NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(content)
        tmp.flush()
        full_path = tmp.name
    try:
        audio = AudioSegment.from_file(full_path, format=ext.lstrip("."))
        total_ms = len(audio)
        segments_out = []
        all_lines = []
        offset_sec = 0.0
        for start_ms in range(0, total_ms, TONGYI_ASR_CHUNK_MS):
            chunk = audio[start_ms : start_ms + TONGYI_ASR_CHUNK_MS]
            chunk = chunk.set_frame_rate(16000).set_channels(1)
            chunk_path = full_path + f".tq{start_ms}.wav"
            chunk.export(chunk_path, format="wav")
            try:
                with open(chunk_path, "rb") as f:
                    wav_b64 = base64.b64encode(f.read()).decode("ascii")
                duration_sec = len(chunk) / 1000.0
                text, seg = _transcribe_chunk_tongyi(wav_b64, filename, offset_sec, duration_sec)
                if seg:
                    segments_out.append(seg)
                    all_lines.append(seg["timestamp_label"] + " " + text)
                offset_sec += duration_sec
            finally:
                try:
                    os.unlink(chunk_path)
                except Exception:
                    pass
        if not segments_out:
            return "", []
        return "\n".join(all_lines), segments_out
    except Exception:
        return "", []
    finally:
        try:
            os.unlink(full_path)
        except Exception:
            pass


def transcribe_audio_with_timestamps(content: bytes, filename: str) -> tuple:
    """
    优先尝试通义转写（DASHSCOPE_ASR_MODEL=fun-asr 时用 Fun-ASR，否则千问3-ASR-Flash），否则使用 OpenAI Whisper；大文件自动分块。
    返回 (timestamped_text, segments_list)。
    segments_list 每项: { "start", "end", "text", "source_name", "timestamp_label", "speaker" }。
    """
    if not content or len(content) == 0:
        return "", []
    if DASHSCOPE_ASR_MODEL == "fun-asr" and os.getenv("DASHSCOPE_API_KEY", "").strip():
        ts_text, segs = _transcribe_with_fun_asr(content, filename)
        if ts_text and segs:
            return ts_text, segs
    ts_text, segs = _transcribe_with_tongyi(content, filename)
    if ts_text and segs:
        return ts_text, segs
    ext = (Path(filename).suffix or ".mp3").lower()
    if ext not in (".mp3", ".wav", ".m4a", ".webm", ".ogg", ".flac", ".mp4", ".mpeg", ".mpga"):
        ext = ".mp3"
    segments_out = []
    all_lines = []
    try:
        if len(content) > WHISPER_MAX_BYTES:
            try:
                from pydub import AudioSegment
            except ImportError:
                return f"[录音转写失败: {filename} - 文件超过 25MB，请压缩或分段后重试（需安装 pydub 以支持大文件分块）]", [{"start": 0, "end": 0, "text": "文件过大，未转写", "source_name": filename, "timestamp_label": "[--]", "speaker": ""}]
            with NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                tmp.write(content)
                tmp.flush()
                full_path = tmp.name
            try:
                audio = AudioSegment.from_file(full_path, format=ext.lstrip("."))
                total_ms = len(audio)
                offset_sec = 0.0
                for start_ms in range(0, total_ms, CHUNK_DURATION_MS):
                    chunk = audio[start_ms : start_ms + CHUNK_DURATION_MS]
                    chunk_path = full_path + f".chunk{start_ms}.wav"
                    chunk.export(chunk_path, format="wav")
                    try:
                        lines, segs = _transcribe_one_file(chunk_path, filename, offset_sec)
                        all_lines.extend(lines)
                        segments_out.extend(segs)
                        if segs:
                            offset_sec = segs[-1]["end"]
                    finally:
                        try:
                            os.unlink(chunk_path)
                        except Exception:
                            pass
            finally:
                try:
                    os.unlink(full_path)
                except Exception:
                    pass
            return "\n".join(all_lines), segments_out
        with NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(content)
            tmp.flush()
            tmp_path = tmp.name
        try:
            lines, segments_out = _transcribe_one_file(tmp_path, filename, 0.0)
            return "\n".join(lines), segments_out
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
    except Exception as e:
        err_msg = str(e)
        if "25" in err_msg or "size" in err_msg.lower() or "large" in err_msg.lower():
            err_msg = "音频文件超过 25MB 或过长，请压缩或分段后重试"
        return f"[录音转写失败: {filename} - {err_msg}]", [{"start": 0, "end": 0, "text": err_msg, "source_name": filename, "timestamp_label": "[--]", "speaker": ""}]


def extract_reporter_names_from_transcript(transcript: str, candidate_hint: list = None) -> list:
    """从转写中识别汇报人姓名（不含导师/老师）。可从「汇报人」「主讲人」「下面由XXX汇报」「XXX同学」等称呼中识别。candidate_hint 为从文件名等得到的候选，用于对齐。"""
    if not (transcript or "").strip() or len(transcript.strip()) < 30:
        return list(candidate_hint or [])
    try:
        hint_str = ""
        if candidate_hint and len(candidate_hint) > 0:
            hint_str = "已知候选汇报人（如来自 PPT 文件名）：" + "、".join(candidate_hint) + "。请与转写中的称呼对齐，输出上述姓名或转写中出现的全名。\n"
        prompt = (
            "从以下会议转写中列出所有**学生汇报人**的姓名（导师/老师/教授不算）。\n"
            "可从「汇报人」「主讲人」「下面由XXX汇报」「请XXX介绍」「XXX同学」「XXX汇报」等表述中识别；同一人只出现一次，按首次出现顺序输出。\n"
            + hint_str +
            "只输出一个 JSON 对象，格式：{\"names\": [\"姓名1\", \"姓名2\", ...]}。若无汇报人则 {\"names\": []}。\n\n"
            "转写（前 8000 字）：\n" + (transcript[:8000] or "")
        )
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        raw = json.loads(resp.choices[0].message.content)
        names = raw.get("names") or raw.get("reporters") or []
        if isinstance(names, list) and len(names) > 0:
            return [str(n).strip() for n in names if str(n).strip() and len(str(n).strip()) <= 20]
        return list(candidate_hint or [])
    except Exception:
        return list(candidate_hint or [])


def _extract_reporter_from_ppt_text(display_name: str, text: str) -> str:
    """从单份 PPT 正文中提取汇报人/主讲人姓名；若无则用文件名 stem。"""
    if not text or not isinstance(text, str):
        return (Path(display_name).stem or "").strip()
    head = text[:2500]
    m = re.search(r"汇报人[：:\s]*([^\s,，。\n、]+)|主讲人[：:\s]*([^\s,，。\n、]+)", head)
    if m:
        name = (m.group(1) or m.group(2) or "").strip()
        if name and 1 <= len(name) <= 20 and not any(x in name for x in ["导师", "老师", "教授"]):
            return name
    return (Path(display_name).stem or "").strip()


def split_transcript_into_segments_with_llm(transcript_full: str, candidate_reporters: list = None) -> list:
    """
    当转写为一大段、无时间戳/发言人时，用 LLM 切分为「发言人 + 内容」的片段，并估算时间。
    candidate_reporters：从上传 PPT 文件名推断的汇报人名单，用于更准确区分发言人。
    返回与 transcript_segments 相同结构：[{ start, end, text, speaker, timestamp_label, source_name }]。
    """
    if not (transcript_full or "").strip():
        return []
    text = transcript_full.strip()
    if len(text) < 20:
        return [{"start": 0, "end": 1, "text": text, "speaker": "—", "timestamp_label": "[00:00]", "source_name": "语音转写"}]
    try:
        reporter_hint = ""
        if candidate_reporters and len(candidate_reporters) > 0:
            reporter_hint = (
                "用户上传了 " + str(len(candidate_reporters)) + " 个 PPT，文件名为人名，汇报人大概率包括："
                + "、".join(candidate_reporters) + "。请按「发言人轮次」切分时，speaker 优先使用上述姓名（或转写中出现的对应称呼如「某同学」），与之一一对应。\n"
            )
        prompt = (
            "以下是一段组会/会议的完整语音转写（可能是一整段未分段的文字）。\n"
            "请按「发言人轮次」切分成多段，每段只含一位发言人的连续发言。\n"
            + reporter_hint +
            "常见发言人：导师/老师/教授（开场、点评、总结）；学生汇报人使用上述名单中的姓名或转写中的称呼。\n"
            "只输出一个 JSON 对象，包含键 segments，值为数组，每项形如 {\"speaker\":\"李老师\",\"text\":\"该段发言内容\"}。\n"
            "例：{\"segments\":[{\"speaker\":\"李老师\",\"text\":\"大家好，今天先由张同学汇报。\"},{\"speaker\":\"张同学\",\"text\":\"我汇报的是...\"}]}\n"
            "speaker 用中文，前后一致；text 为原文该段，不要改写、不要省略。\n\n"
            "转写原文：\n" + text[:12000]
        )
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        raw = json.loads(resp.choices[0].message.content)
        items = raw.get("segments") or raw.get("items") or raw.get("parts")
        if not isinstance(items, list):
            items = raw if isinstance(raw, list) else []
        out = []
        t_sec = 0.0
        for it in items:
            if not isinstance(it, dict):
                continue
            seg_text = (it.get("text") or "").strip()
            if not seg_text:
                continue
            speaker = (it.get("speaker") or "").strip() or "—"
            dur = max(1.0, len(seg_text) / 12.0)
            end_sec = t_sec + dur
            out.append({
                "start": round(t_sec, 2),
                "end": round(end_sec, 2),
                "text": seg_text,
                "speaker": speaker,
                "timestamp_label": _format_timestamp(t_sec),
                "source_name": "语音转写",
            })
            t_sec = end_sec
        return out
    except Exception:
        return []


def assign_speakers_to_segments(segments: list, transcript_full: str, candidate_reporters: list = None) -> list:
    """用 LLM 为每条转写片段标注发言人；candidate_reporters 为从 PPT 文件名推断的汇报人名单，用于更准确区分发言人个数与姓名。"""
    if not segments or len(segments) == 0:
        return segments
    valid = [s for s in segments if isinstance(s, dict) and (s.get("text") or "").strip() and "[--]" not in str(s.get("timestamp_label", ""))]
    if not valid:
        return segments
    try:
        lines = [f"{i+1}. [{s.get('timestamp_label','')}] {s.get('text','')}" for i, s in enumerate(valid)]
        reporter_hint = ""
        if candidate_reporters and len(candidate_reporters) > 0:
            reporter_hint = (
                "用户上传了 " + str(len(candidate_reporters)) + " 个 PPT，文件名为人名，汇报人应为："
                + "、".join(candidate_reporters) + "。为每行标注发言人时，学生汇报请优先使用上述姓名（与转写中的称呼对应），导师/老师/教授用于开场与点评。发言人个数应与上述名单一致，不要合并或漏人。\n"
            )
        prompt = (
            "以下是一段组会录音的按时间顺序转写，每行格式为：序号. [时间戳] 内容。\n"
            + reporter_hint +
            "请为每一行推断发言人。通常：开场/总结/点评为导师或老师（李老师、导师、老师）；汇报与回答使用上述名单中的学生姓名或转写中的称呼。每人名称前后一致。若无法判断可标「未知」。\n"
            "只输出一个 JSON 对象，包含键 speakers，值为字符串数组，长度与行数一致。例：{\"speakers\":[\"李老师\",\"张同学\",\"李老师\"]}。\n\n"
            "转写内容：\n" + "\n".join(lines[:80])
        )
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        content = resp.choices[0].message.content
        data = json.loads(content)
        speakers = data.get("speakers")
        if isinstance(speakers, list) and len(speakers) >= len(valid):
            for i, seg in enumerate(valid):
                seg["speaker"] = str(speakers[i]).strip() or "未知"
        elif isinstance(data, list) and len(data) >= len(valid):
            for i, seg in enumerate(valid):
                seg["speaker"] = str(data[i]).strip() if i < len(data) else "未知"
    except Exception:
        pass
    return segments


def extract_ppt_content_bytes(content: bytes):
    try:
        prs = Presentation(BytesIO(content))
        texts = []
        slides_meta = []
        for i, slide in enumerate(prs.slides):
            slide_text = []
            images = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text:
                    slide_text.append(shape.text)
                if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                    img = shape.image
                    ext = (img.ext or "png").lower()
                    mime = "image/png"
                    if ext in ["jpg", "jpeg"]:
                        mime = "image/jpeg"
                    b64 = base64.b64encode(img.blob).decode("ascii")
                    images.append(f"data:{mime};base64,{b64}")
            if slide_text:
                texts.append(f"[PPT 第{i+1}页]\n" + "\n".join(slide_text))
            slides_meta.append(
                {
                    "page": i + 1,
                    "images": images,
                }
            )
        return "\n\n".join(texts), slides_meta
    except Exception as e:
        return f"[PPT 解析失败: {str(e)}]", []


def _find_soffice():
    """查找本机 soffice 可执行文件，优先 PATH，再常见路径（Windows / macOS / Linux）。"""
    exe = shutil.which("soffice") or shutil.which("libreoffice")
    if exe:
        return exe

    candidates = []

    # Windows 常见安装路径
    import sys
    if sys.platform == "win32":
        win_candidates = [
            r"C:\Program Files\LibreOffice\program\soffice.exe",
            r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
        ]
        # 兼容中文/英文系统的 Program Files 环境变量
        for env_var in ("PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432"):
            pf = os.environ.get(env_var)
            if pf:
                win_candidates.append(os.path.join(pf, "LibreOffice", "program", "soffice.exe"))
        candidates.extend(win_candidates)

    # macOS 常见路径
    candidates += [
        "/Applications/LibreOffice.app/Contents/MacOS/soffice",
        "/usr/local/bin/soffice",
        "/opt/homebrew/bin/soffice",
    ]
    # macOS 模糊匹配（版本号不固定时）
    applications = Path("/Applications")
    if applications.exists():
        for app in applications.glob("LibreOffice*.app"):
            p = app / "Contents/MacOS/soffice"
            if p.exists():
                candidates.insert(0, str(p))

    for p in candidates:
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def _run_libreoffice_convert(ppt_path: Path, outdir: Path) -> bool:
    """使用 LibreOffice 将 PPT 转为 PDF，成功返回 True。"""
    ppt_abs = ppt_path.resolve()
    outdir_abs = outdir.resolve()
    base = ["--headless", "--convert-to", "pdf", str(ppt_abs), "--outdir", str(outdir_abs)]
    env = os.environ.copy()
    env.setdefault("HOME", str(outdir_abs))
    env["SAL_USE_VCLPLUGIN"] = "gen"
    candidates = []
    soffice_exe = _find_soffice()
    if soffice_exe:
        candidates.append([soffice_exe] + base)
    candidates.extend([
        ["libreoffice"] + base,
        ["soffice"] + base,
    ])
    for cmd in candidates:
        try:
            subprocess.run(
                cmd,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=120,
                env=env,
                cwd=str(outdir_abs),
            )
            return True
        except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
            continue
    return False


def render_ppt_to_page_images(content: bytes):
    try:
        import fitz  # type: ignore
    except ImportError:
        return []

    # Windows 下 soffice/fitz 偶发短暂占用临时 PDF；Python 3.9 不支持 ignore_cleanup_errors，故省略
    with TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        ppt_path = tmpdir_path / "slides.pptx"
        pdf_path = tmpdir_path / "slides.pdf"
        ppt_path.write_bytes(content)

        if not _run_libreoffice_convert(ppt_path, tmpdir_path):
            return []

        if not pdf_path.exists():
            candidates = list(tmpdir_path.glob("*.pdf"))
            if not candidates:
                return []
            pdf_path = candidates[0]

        doc = None
        try:
            doc = fitz.open(pdf_path)  # type: ignore
        except Exception:
            return []

        images = []
        try:
            for page_index in range(len(doc)):
                page = doc[page_index]
                pix = page.get_pixmap(dpi=144)
                png_bytes = pix.tobytes("png")
                b64 = base64.b64encode(png_bytes).decode("ascii")
                images.append(f"data:image/png;base64,{b64}")
        finally:
            # Windows 下若不及时 close，临时目录清理会出现 WinError 32（文件占用）
            try:
                if doc is not None:
                    doc.close()
            except Exception:
                pass

        return images

@app.post("/process-meeting")
async def process_meeting(request: Request):
    form = await request.form()
    time = form.get("time") or ""
    if not time:
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=400, content={"detail": "缺少 time"})
    topic = form.get("topic") or ""
    roles = form.get("roles") or "[]"
    reporters_form = form.get("reporters") or "[]"
    transcript = form.get("transcript") or ""
    meeting_type = (form.get("meeting_type") or "").strip()
    discipline = (form.get("discipline") or "").strip()
    files_list = form.getlist("files") or []
    files_list = [x for x in files_list if getattr(x, "filename", None)]
    try:
        roles_list = json.loads(roles)
    except Exception:
        roles_list = [r.strip() for r in roles.split(",") if r.strip()]
    user_reporters = []
    try:
        user_reporters = json.loads(reporters_form)
        if not isinstance(user_reporters, list):
            user_reporters = [r.strip() for r in str(reporters_form).split(",") if r.strip()]
        else:
            user_reporters = [str(r).strip() for r in user_reporters if r]
    except Exception:
        user_reporters = [r.strip() for r in str(reporters_form).split(",") if r.strip()]

    ppt_texts = []
    ppt_files_with_text = []  # [(display_name, text)] 用于从 PPT 正文提取汇报人/主讲人
    ppt_slides = []
    pdf_texts = []
    papers_pages = []  # PDF 按页：{ page, text, image, source_name }
    transcript_extra_parts = []
    transcript_original_parts = []
    transcript_segments = []  # 录音转写带时间戳：{ start, end, text, source_name, timestamp_label }
    source_file_names = []  # 溯源资料：本次上传的所有文件名，用于纪要「溯源资料」展示
    ppt_reporter_names = []  # 从 PPT 文件名推断的汇报人名单（如 4 个 PPT 为人名则大概率 4 位学生汇报）

    file_list = list(files_list) if files_list else []
    for f in file_list:
        display_name = getattr(f, "filename") or ""
        name = display_name.lower()
        try:
            if asyncio.iscoroutinefunction(getattr(f, "read", None)):
                content = await f.read()
            else:
                content = getattr(f, "file", None)
                content = content.read() if content else b""
        except Exception:
            content = b""
        if not isinstance(content, bytes):
            content = b""
        if name.endswith((".ppt", ".pptx")):
            source_file_names.append(display_name)
            stem = (Path(display_name).stem or "").strip()
            if stem and stem not in ppt_reporter_names:
                ppt_reporter_names.append(stem)
            text, slides_meta = extract_ppt_content_bytes(content)
            ppt_texts.append(text)
            ppt_files_with_text.append((display_name, text))
            page_images = render_ppt_to_page_images(content)
            if page_images:
                slides_meta = [
                    {"page": idx + 1, "images": [img], "source_name": display_name}
                    for idx, img in enumerate(page_images)
                ]
            else:
                for s in slides_meta:
                    s["source_name"] = display_name
            ppt_slides.extend(slides_meta)
        elif name.endswith(".pdf"):
            source_file_names.append(display_name)
            pdf_texts.append(extract_pdf_text_bytes(content))
            pdf_pages = extract_pdf_pages_with_images(content)
            for p in pdf_pages:
                p["page"] = len(papers_pages) + 1
                p["source_name"] = display_name
                papers_pages.append(p)
        elif name.endswith((".doc", ".docx")):
            source_file_names.append(display_name)
            docx_text = extract_docx_text_bytes(content)
            if any(kw in name for kw in ("转写", "语音", "转文字", "会议记录", "纪要", "实录", "记录")):
                if "原文" in name:
                    transcript_original_parts.append(docx_text)
                else:
                    transcript_extra_parts.append(docx_text)
            else:
                pdf_texts.append(docx_text)
                papers_pages.append({
                    "page": len(papers_pages) + 1,
                    "text": docx_text,
                    "image": None,
                    "source_name": display_name,
                })
        elif any(name.endswith(ext) for ext in AUDIO_EXTENSIONS):
            # 不支持音频上传与转写，仅支持粘贴转写全文或 Word 转写文件
            pass
        else:
            pass

    transcript_full = transcript.strip()
    if transcript_extra_parts:
        transcript_full = (transcript_full + "\n\n" + "\n\n".join(transcript_extra_parts)).strip()

    transcript_original = ""
    if transcript_original_parts:
        transcript_original = "\n\n".join(transcript_original_parts).strip()
    if not transcript_original and transcript_full:
        transcript_original = transcript_full

    ppt_combined = "\n\n".join(ppt_texts) if ppt_texts else ""
    pdf_combined = "\n\n".join(pdf_texts) if pdf_texts else ""

    # ── 多源汇报人识别：文件名、PPT 正文（汇报人/主讲人）、转写中的称呼 ──
    def _norm(s: str) -> str:
        return "".join((s or "").strip().lower().split())

    ppt_content_names = []
    for dname, ptext in ppt_files_with_text:
        n = _extract_reporter_from_ppt_text(dname, ptext)
        if n:
            ppt_content_names.append(n)
    transcript_reporter_names = extract_reporter_names_from_transcript(transcript_full, candidate_hint=ppt_reporter_names)

    seen = set()
    all_candidate_reporters = []
    for name in ppt_reporter_names:
        k = _norm(name)
        if k and k not in seen:
            seen.add(k)
            all_candidate_reporters.append(name)
    for name in ppt_content_names:
        k = _norm(name)
        if k and k not in seen:
            seen.add(k)
            all_candidate_reporters.append(name)
    for name in transcript_reporter_names:
        k = _norm(name)
        if k and k not in seen:
            seen.add(k)
            all_candidate_reporters.append(name)
    if not all_candidate_reporters:
        all_candidate_reporters = ppt_reporter_names
    if user_reporters:
        all_candidate_reporters = user_reporters

    # ── System Prompt ──────────────────────────────────────────────────────
    # 修改提示词请直接编辑下方。会议类型仅作参考，要点以本场会议实际讨论为准。
    # ──────────────────────────────────────────────────────────────────────

    MEETING_TYPE_GUIDES = {
        "人文社科": (
            "  1. \"核心论点\"：本次汇报的主要学术观点与论证脉络\n"
            "  2. \"论文结构与逻辑问题\"：写作结构、逻辑漏洞或老师指出的问题\n"
            "  3. \"文献综述要点\"：重要文献的讨论、引用建议与研究空白\n"
            "  4. \"修改意见与写作计划\"：明确的修改方向与下一步写作任务\n"
        ),
        "实验工科": (
            "  1. \"实验目的与方法\"：实验设计、研究问题与方法选择\n"
            "  2. \"数据与图表结果\"：关键实验数据、图表解读与主要结论\n"
            "  3. \"异常问题与原因分析\"：失败、异常结果及原因分析\n"
            "  4. \"下周实验安排\"：后续实验计划与参数调整\n"
        ),
        "理论数理": (
            "  1. \"研究思路与问题定义\"：核心研究问题与整体思路\n"
            "  2. \"公式/模型/算法要点\"：关键数学推导、模型结构或算法设计\n"
            "  3. \"当前难点\"：尚未解决的理论障碍或推导瓶颈\n"
            "  4. \"下一步推导方向\"：老师建议的后续理论探索方向\n"
        ),
        "通用组会": (
            "  1. \"本周完成情况\"：本周已完成的任务与进展\n"
            "  2. \"遇到的问题\"：本周遇到的困难、阻碍与未解决事项\n"
            "  3. \"老师意见与反馈\"：导师在会上给出的具体评价与建议\n"
            "  4. \"下周计划\"：下周的明确任务目标与时间节点\n"
        ),
    }

    user_meeting_type = (meeting_type or "").strip()
    user_discipline = (discipline or "").strip()

    role_instruction = ""
    if user_meeting_type and user_meeting_type in MEETING_TYPE_GUIDES:
        guide_text = MEETING_TYPE_GUIDES[user_meeting_type]
        role_instruction = (
            "\n（用户已选会议类型为「" + user_meeting_type + "」，请在「会议类型标签」中体现，并用该领域术语撰写。"
            "该类型常见要点仅作参考，不必按下列点逐条展开，以本场实际讨论为准：\n" + guide_text + "）\n"
        )
    if user_discipline:
        role_instruction = role_instruction + "\n（用户已填学科「" + user_discipline + "」，请在纪要中体现该学科视角。）\n"

    ppt_reporter_instruction = ""
    if all_candidate_reporters:
        names_str = "、".join(all_candidate_reporters)
        if user_reporters:
            ppt_reporter_instruction = (
                "\n（用户指定了汇报人名单，共 " + str(len(all_candidate_reporters)) + " 位：" + names_str
                + "。请在「二、核心讨论要点」中按此名单用【" + names_str + "】作为小标题，每人一段，共 " + str(len(all_candidate_reporters)) + " 段，不可遗漏。）\n"
            )
        else:
            ppt_reporter_instruction = (
                "\n（已从文件名、PPT 正文「汇报人/主讲人」、转写称呼中识别出汇报人共 " + str(len(all_candidate_reporters)) + " 位："
                + names_str + "。请在「二、核心讨论要点」中用【" + names_str + "】作为小标题，每人一段。）\n"
            )

    system_prompt = (
        "# 角色\n"
        "你是专业、严谨、高效的科研组会纪要助手。\n\n"

        "# 任务\n"
        "根据用户提供的语音转写文本，生成一份正式、清晰、可直接用于课题组存档的组会会议记录。\n"
        "输出格式严格按照下面结构，只输出正文，不要多余解释、不要JSON、不要代码块。\n\n"

        "# 输出结构（必须严格遵守）\n"
        "## 一、组会基础信息\n"
        "- 会议类型标签：\n"
        "- 会议主题：\n"
        "- 时间：\n"
        "- 参与人：\n\n"

        "## 二、核心讨论要点\n"
        "- 如果能区分汇报人：用【汇报人姓名】作为小标题，下面分点列出要点。\n"
        "- 如果无法区分：直接分点列出。\n"
        "每一条要点后面，必须附上【溯源】，引用语音转写里最关键的原句。\n\n"

        "## 三、导师反馈与行动项\n"
        "- 先写导师反馈，每条带【溯源】。\n"
        "- 再写行动项，分三类：\n"
        "  🔴 必须完成（有明确要求/截止）\n"
        "  🟡 建议优化\n"
        "  🟢 探索方向\n"
        "每条行动项标注【依据】，引用导师原话。\n\n"

        "## 四、总结\n"
        "一段通顺、正式、高度概括的总结。\n\n"

        "# 规则\n"
        "1. 绝对忠实原文，不编造、不脑补、不夸张。\n"
        "2. 溯源必须精准，直接引用语音转写中的句子。\n"
        "3. 语言正式、学术、简洁，信息密度高。\n"
        "4. 格式干净，可直接复制粘贴到 Word。\n"
        "5. 不要JSON、不要字段、不要特殊格式，只输出可读的会议记录。\n\n"
        + role_instruction
        + ppt_reporter_instruction
    )

    user_content = {
        "meeting_info": {
            "time": time,
            "topic": topic,
            "roles": roles_list,
        },
        "user_meeting_type": user_meeting_type or None,
        "user_discipline": user_discipline or None,
        "transcript": transcript_full,
        "ppt_text": ppt_combined,
        "papers_text": pdf_combined,
    }
    if all_candidate_reporters:
        user_content["identified_reporters"] = all_candidate_reporters

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(user_content, ensure_ascii=False)},
    ]

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
    )

    raw_content = (response.choices[0].message.content or "").strip()
    data = {
        "content": raw_content,
        "model_used": MODEL_NAME,
        "source_file_names": source_file_names,
    }
    data["raw_sources"] = {
        "transcript": transcript_full,
        "transcript_original": transcript_original,
        "ppt_text": ppt_combined,
        "papers_text": pdf_combined,
        "ppt_slides": ppt_slides,
        "papers_pages": papers_pages,
        "transcript_segments": transcript_segments,
    }
    return data
