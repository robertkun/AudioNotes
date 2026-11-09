import asyncio
import base64
import json
import os
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
import wave
from pathlib import Path
from time import perf_counter

from loguru import logger


DEFAULT_ASR_MODEL = "FunAudioLLM/Fun-ASR-Nano-2512"
FUN_ASR_NANO_MODEL_MARKERS = ("fun-asr-nano", "fun-asr-mlt-nano")
DEFAULT_ASR_API_BASE_URL = (
    "https://cn-beijing.maas.qianwenaiapi.com/api/v1/services/aigc/multimodal-generation/generation"
)
DEFAULT_ASR_API_MODEL = "qwen-audio-3.1-asr-flash"
DEFAULT_ASR_API_LANGUAGE = "Chinese"
ASR_CHUNK_SECONDS = 270
_ASR_KEY_PLACEHOLDERS = {"", "local", "sk-your-key-here", "sk-your-deepseek-key"}


def _get_speaker_diarization_enabled() -> bool:
    raw_value = os.getenv("ASR_ENABLE_SPEAKER_DIARIZATION", "false").strip().lower()
    if raw_value in {"1", "true", "yes", "on"}:
        return True
    if raw_value not in {"0", "false", "no", "off", ""}:
        # 配置拼写错误时采用低资源默认值，并记录原值帮助定位说话人标签未生效的原因。
        logger.warning(
            "funasr :: invalid speaker diarization setting, value: {}, fallback: false",
            raw_value,
        )
    return False


class NoSpeechDetectedError(RuntimeError):
    """音频可以正常解码，但 ASR 没有识别到有效文本。"""


def _asr_api_key() -> str:
    for name in ("ASR_API_KEY", "DASHSCOPE_API_KEY"):
        value = os.getenv(name, "").strip()
        if value.lower() not in _ASR_KEY_PLACEHOLDERS:
            return value
    return ""


def _asr_language_hints(language: str) -> list[str]:
    mapped = {
        "chinese": "zh",
        "zh": "zh",
        "zh-cn": "zh",
        "english": "en",
        "en": "en",
    }.get(language.strip().lower())
    return [mapped] if mapped else []


def _asr_api_enabled() -> bool:
    # 默认走千问线上 ASR；设 ASR_BACKEND=funasr 可回退本地 FunASR。
    backend = os.getenv("ASR_BACKEND", "api").strip().lower()
    if backend in {"funasr", "local"}:
        return False
    return bool(os.getenv("ASR_API_BASE_URL", DEFAULT_ASR_API_BASE_URL).strip())


class FunASR:
    def __init__(self):
        self.__model = None
        self.__hotwords = ""
        self.__uses_fun_asr_nano = False
        self.__transcribe_lock = asyncio.Lock()
        self.__api_mode = _asr_api_enabled()

    def __init_model(self):
        if self.__api_mode:
            return
        if self.__model:
            return

        from funasr import AutoModel

        model_name = os.getenv("ASR_MODEL", DEFAULT_ASR_MODEL).strip()
        if not model_name:
            model_name = DEFAULT_ASR_MODEL
        device = os.getenv("ASR_DEVICE", "").strip()
        self.__hotwords = os.getenv("ASR_HOTWORDS", "").strip()
        self.__uses_fun_asr_nano = any(
            marker in model_name.lower() for marker in FUN_ASR_NANO_MODEL_MARKERS
        )
        speaker_diarization_enabled = _get_speaker_diarization_enabled()

        # 设备留空时沿用 FunASR 的自动选择逻辑，便于同一份配置运行在 CPU、CUDA 等环境。
        # 只有用户显式设置 ASR_DEVICE 时才传给模型，避免默认值改变现有部署的硬件行为。
        model_options = {
            "model": model_name,
            "vad_model": "fsmn-vad",
            # Fun-ASR-Nano 官方示例将 VAD 单段限制为 30 秒，避免长语音片段让注意力计算
            # 占用过多内存；该限制对 Paraformer 同样安全，也更适合本项目的长录音场景。
            "vad_kwargs": {"max_single_segment_time": 30000},
            "log_level": "error",
            # hub 表示模型仓库，ms 为 ModelScope，hf 为 Hugging Face。
            "hub": "ms",
        }
        # Web 主流程只消费纯文本，默认加载 cam++ 不会改善文字准确率，却会增加模型下载、
        # 内存和推理耗时。需要 SRT 说话人标签的部署可以显式开启，功能仍保持可用。
        if speaker_diarization_enabled:
            model_options["spk_model"] = "cam++"
        if not self.__uses_fun_asr_nano:
            # Fun-ASR Nano 官方推理流程本身直接输出可读文本，无需再加载 1GB 级 ct-punc。
            # 额外标点模型会让默认组合在 8GB Docker Desktop 中加载时被 OOM 杀死；
            # Paraformer 等传统模型仍依赖独立标点恢复，因此只为经典配置保留。
            model_options["punc_model"] = "ct-punc"
        if device:
            model_options["device"] = device

        logger.info(
            "funasr :: init model, model: {}, inference_profile: {}, device: {}, "
            "hotword_enabled: {}, speaker_diarization_enabled: {}",
            model_name,
            "fun-asr-nano" if self.__uses_fun_asr_nano else "classic",
            device or "auto",
            bool(self.__hotwords),
            speaker_diarization_enabled,
        )
        self.__model = AutoModel(**model_options)
        logger.info("funasr :: init model complete, model: {}", model_name)

    def __prepare_wav(self, audio_file: str) -> tuple[str, bool]:
        """Return (wav_path, is_temp). Convert non-wav media via ffmpeg when needed."""
        path = Path(audio_file)
        suffix = path.suffix.lower()
        if suffix == ".wav":
            return str(path), False
        ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
        if not Path(ffmpeg).is_file():
            # 接口也可能直接接受原文件；保留原路径交给远端。
            return str(path), False
        tmp = tempfile.NamedTemporaryFile(prefix="audionotes_asr_", suffix=".wav", delete=False)
        tmp_path = tmp.name
        tmp.close()
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            tmp_path,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
        if proc.returncode != 0 or not Path(tmp_path).is_file() or Path(tmp_path).stat().st_size <= 0:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise RuntimeError("ffmpeg 提取音频失败，无法调用 ASR 接口")
        return tmp_path, True

    def __transcribe_wav_chunk(self, wav_path: str, url: str, model: str, api_key: str, language: str) -> str:
        data_uri = "data:audio/wav;base64," + base64.b64encode(Path(wav_path).read_bytes()).decode("ascii")
        parameters = {"format": "wav", "sample_rate": "16000"}
        hints = _asr_language_hints(language)
        if hints:
            parameters["language_hints"] = hints
        payload = {
            "model": model,
            "input": {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_audio", "input_audio": {"data": data_uri}},
                        ],
                    }
                ]
            },
            "parameters": parameters,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "X-DashScope-SSE": "disable",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[-300:]
            except Exception:  # noqa: BLE001
                pass
            raise RuntimeError(f"ASR 接口错误 HTTP {exc.code}: {detail or exc.reason}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"无法连接 ASR 接口 {url}: {exc}") from exc
        if not isinstance(body, dict):
            raise RuntimeError("ASR 返回了无法解析的内容")
        if body.get("code"):
            message = str(body.get("message") or body.get("code"))
            raise RuntimeError(f"ASR 接口错误: {message[:300]}")
        output = body.get("output")
        if not isinstance(output, dict):
            return ""
        text = str(output.get("text") or "").strip()
        if text:
            return text
        sentence = output.get("sentence")
        if isinstance(sentence, dict):
            return str(sentence.get("text") or "").strip()
        return ""

    def __split_wav_chunks(self, wav_path: str) -> tuple[list[str], list[str]]:
        """Return (chunk_paths, temp_paths_to_delete)."""
        with wave.open(wav_path, "rb") as handle:
            rate = handle.getframerate() or 16000
            duration = handle.getnframes() / rate
        if duration <= ASR_CHUNK_SECONDS:
            return [wav_path], []
        out_dir = tempfile.mkdtemp(prefix="audionotes_asr_chunks_")
        pattern = str(Path(out_dir) / "chunk_%03d.wav")
        ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            wav_path,
            "-f",
            "segment",
            "-segment_time",
            str(ASR_CHUNK_SECONDS),
            "-c",
            "copy",
            pattern,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
        chunks = [
            str(path)
            for path in sorted(Path(out_dir).glob("chunk_*.wav"))
            if path.stat().st_size > 44
        ]
        if proc.returncode != 0 or not chunks:
            shutil.rmtree(out_dir, ignore_errors=True)
            raise RuntimeError("切分音频失败，无法调用 ASR 接口")
        return chunks, [out_dir]

    def __transcribe_via_api(self, audio_file: str, output_type: str = "txt") -> str:
        if output_type == "srt":
            raise RuntimeError("当前 ASR API 模式不支持 SRT 输出")
        url = os.getenv("ASR_API_BASE_URL", DEFAULT_ASR_API_BASE_URL).rstrip("/")
        model = os.getenv("ASR_API_MODEL", DEFAULT_ASR_API_MODEL).strip() or DEFAULT_ASR_API_MODEL
        api_key = _asr_api_key()
        if not api_key:
            raise RuntimeError(
                "未配置千问 ASR API Key。把 Key 写到 scripts/audionotes.env 的 ASR_API_KEY 后重试。"
            )
        language = (
            os.getenv("ASR_API_LANGUAGE", DEFAULT_ASR_API_LANGUAGE).strip()
            or DEFAULT_ASR_API_LANGUAGE
        )
        upload_path, is_temp = self.__prepare_wav(audio_file)
        started_at = perf_counter()
        logger.info("asr_api :: start transcribe, model: {}, url: {}", model, url)
        chunk_dir = ""
        try:
            chunks, extra_temps = self.__split_wav_chunks(upload_path)
            if extra_temps:
                chunk_dir = extra_temps[0]
            parts = []
            for chunk in chunks:
                text = self.__transcribe_wav_chunk(chunk, url, model, api_key, language)
                if text:
                    parts.append(text)
            transcript = "\n".join(parts).strip()
            if not transcript:
                raise NoSpeechDetectedError("音频中未检测到有效语音")
            logger.info(
                "asr_api :: complete transcribe, text_length: {}, elapsed_seconds: {:.2f}",
                len(transcript),
                perf_counter() - started_at,
            )
            return transcript
        finally:
            if chunk_dir:
                shutil.rmtree(chunk_dir, ignore_errors=True)
            if is_temp:
                try:
                    os.unlink(upload_path)
                except OSError:
                    pass

    def __convert_time_to_srt_format(self, time_in_milliseconds):
        hours = time_in_milliseconds // 3600000
        time_in_milliseconds %= 3600000
        minutes = time_in_milliseconds // 60000
        time_in_milliseconds %= 60000
        seconds = time_in_milliseconds // 1000
        time_in_milliseconds %= 1000

        return f"{hours:02}:{minutes:02}:{seconds:02},{time_in_milliseconds:03}"

    def __text_to_srt(
        self,
        idx,
        speaker_id,
        msg,
        start_milliseconds,
        end_milliseconds,
    ) -> str:
        start_time = self.__convert_time_to_srt_format(start_milliseconds)
        end_time = self.__convert_time_to_srt_format(end_milliseconds)
        speaker_prefix = f"[说话人 {speaker_id}] " if speaker_id is not None else ""

        # SRT 每个字幕块使用从 1 开始的编号、时间范围和正文，块末保留一个换行。
        # 说话人信息直接放入正文，可被常见播放器正常显示，也方便后续生成会议笔记。
        return f"{idx}\n{start_time} --> {end_time}\n{speaker_prefix}{msg}\n"

    def transcribe(self, audio_file: str, output_type: str = "txt"):
        self.__api_mode = _asr_api_enabled()
        if self.__api_mode:
            return self.__transcribe_via_api(audio_file, output_type=output_type)

        self.__init_model()
        started_at = perf_counter()
        file_extension = os.path.splitext(audio_file)[1].lower() or "unknown"
        # 上传路径可能包含用户文件名或会话标识。日志只保留格式、结果长度和耗时，
        # 这些信息足以定位解码失败、异常慢文件和空识别，同时避免泄露文件身份。
        logger.info(
            "funasr :: start transcribe, file_extension: {}, output_type: {}",
            file_extension,
            output_type,
        )

        generate_options = {"input": audio_file}
        if self.__uses_fun_asr_nano:
            # LLM-ASR 模型按文件批处理并需要独立 cache；它的热词接口接收字符串列表。
            # 与传统模型分开组装参数，可保留用户通过 ASR_MODEL 回退 Paraformer 的兼容性。
            #
            # Nano 底层使用语言模型生成文本。显式关闭采样与 MLT 官方示例保持一致，可避免依赖
            # 默认值变化后引入额外随机性；未指定语言时仍保留模型自动识别多语言的现有行为。
            generate_options.update(
                {
                    "cache": {},
                    "batch_size": 1,
                    "llm_kwargs": {"do_sample": False},
                }
            )
            if self.__hotwords:
                generate_options["hotwords"] = self.__hotwords.split()
        else:
            generate_options["batch_size_s"] = 300
            # 传统 FunASR 模型使用单个 hotword 字符串，不能直接复用 Nano 的列表参数。
            if self.__hotwords:
                generate_options["hotword"] = self.__hotwords
        res = self.__model.generate(**generate_options)
        if (
            not res
            or not isinstance(res[0], dict)
            or not isinstance(res[0].get("text"), str)
        ):
            # 不记录模型原始响应，其中可能包含转写片段；类型和数量足以判断模型适配问题。
            logger.error(
                "funasr :: invalid model response, response_type: {}, response_count: {}",
                type(res).__name__,
                len(res) if hasattr(res, "__len__") else "unknown",
            )
            raise RuntimeError("ASR 模型返回格式异常")

        text = res[0]["text"].strip()
        if not text:
            logger.warning(
                "funasr :: no speech detected, file_extension: {}, elapsed_seconds: {:.2f}",
                file_extension,
                perf_counter() - started_at,
            )
            raise NoSpeechDetectedError("音频中未检测到有效语音")
        logger.info(
            "funasr :: complete transcribe, file_extension: {}, text_length: {}, "
            "elapsed_seconds: {:.2f}",
            file_extension,
            len(text),
            perf_counter() - started_at,
        )
        if output_type == "srt":
            sentences = res[0].get("sentence_info")
            if not isinstance(sentences, list):
                # Fun-ASR MLT Nano 当前不提供生成 SRT 所需的时间戳。这里在服务边界返回明确错误，
                # 避免缺少 sentence_info 时泄漏无上下文的 KeyError，便于调用方提示用户改用 TXT。
                logger.error(
                    "funasr :: cannot generate subtitles, output_type: {}, "
                    "reason: sentence timestamps unavailable",
                    output_type,
                )
                raise RuntimeError("当前 ASR 模型不支持 SRT 输出")
            subtitles = []

            for idx, sentence in enumerate(sentences, start=1):
                sub = self.__text_to_srt(
                    idx,
                    sentence.get("spk"),
                    sentence["text"],
                    sentence["start"],
                    sentence["end"],
                )
                subtitles.append(sub)

            return "\n".join(subtitles)
        return text

    async def transcribe_async(self, audio_file: str, output_type: str = "txt"):
        # FunASR 的模型加载和 generate() 都是同步的 CPU/GPU 密集型操作。如果直接在 Chainlit
        # 回调中执行，会阻塞 asyncio 事件循环，使页面流式消息、心跳和其他用户请求全部停顿。
        # asyncio.to_thread() 将同步推理移到工作线程，同时保持现有 transcribe() 接口可复用。
        #
        # 当前服务复用同一个模型实例。模型首次加载和推理过程不保证线程安全，因此使用异步锁
        # 串行化推理任务；这适合单模型本地部署，可避免并发加载模型或同时占满显存导致进程崩溃。
        async with self.__transcribe_lock:
            return await asyncio.to_thread(self.transcribe, audio_file, output_type)


funasr = FunASR()
