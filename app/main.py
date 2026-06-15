import os
import asyncio
import shutil
import tempfile
import logging

logger = logging.getLogger("uvicorn")
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import torch

# Import các module tự viết
from app.utils import check_ffmpeg, convert_to_wav
from app.transcriber import transcriber_manager, StreamingTranscriber
from app.downloader import download_audio
from app.llm_refiner import llm_refiner
from app.youtube_caption_fetcher import extract_youtube_video_id, fetch_youtube_caption
from pydantic import BaseModel

app = FastAPI(
    title="AI Audio/Video Transcription API",
    description="Backend API sử dụng FastAPI và Faster-Whisper để chuyển đổi giọng nói thành văn bản sử dụng GPU",
    version="1.0.0"
)

# Cấu hình CORS (Cho phép React Frontend truy cập API)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Cho phép tất cả các nguồn (có thể đổi thành localhost:5173 khi chạy chính thức)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],)

@app.on_event("startup")
async def startup_event():
    logger.info("Eagerly loading Whisper models 'base' and 'medium' at startup...")
    try:
        await asyncio.to_thread(transcriber_manager.get_model, "base")
        await asyncio.to_thread(transcriber_manager.get_model, "medium")
        logger.info("Whisper models 'base' and 'medium' loaded successfully at startup!")
    except Exception as e:
        logger.warning(f"Failed to load default Whisper models at startup: {e}")


def cleanup_file(path: str):
    """Xóa file tạm sau khi xử lý xong."""
    if path and os.path.exists(path):
        try:
            os.remove(path)
            print(f"Cleaned up temp file: {path}")
        except Exception as e:
            print(f"Error cleaning up file {path}: {e}")

@app.get("/api/health")
async def health_check():
    """Kiểm tra sức khỏe hệ thống (Trạng thái GPU, FFmpeg, RAM)."""
    ffmpeg_ok = check_ffmpeg()
    cuda_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "None"
    
    # Lấy thông tin bộ nhớ GPU thực tế từ Driver
    gpu_memory = {}
    if cuda_ok:
        try:
            free_mem_bytes, total_mem_bytes = torch.cuda.mem_get_info(0)
            total_mem = total_mem_bytes / (1024 ** 2)  # MB
            free_mem = free_mem_bytes / (1024 ** 2)    # MB
            allocated_mem = total_mem - free_mem
            gpu_memory = {
                "total_mb": round(total_mem, 2),
                "allocated_mb": round(allocated_mem, 2),
                "free_mb": round(free_mem, 2)
            }
        except Exception as e:
            gpu_memory = {"error": str(e)}
            
    return {
        "status": "ok",
        "ffmpeg": "Available" if ffmpeg_ok else "Not Available (Error)",
        "cuda": {
            "available": cuda_ok,
            "gpu_name": gpu_name,
            "memory": gpu_memory
        },
        "loaded_models": list(transcriber_manager.models.keys()),
        "llm_configured": llm_refiner.is_configured(),
        "llm_provider": llm_refiner.provider if llm_refiner.is_configured() else None
    }

@app.post("/api/transcribe")
async def transcribe_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    model: str = Form("base"),
    language: str = Form(None)
):
    """
    Endpoint tải lên file và nhận phụ đề transcript kèm mốc thời gian.
    Hỗ trợ mọi định dạng âm thanh/video (MP3, MP4, WAV, M4A, MKV...).
    """
    # 1. Kiểm tra trạng thái FFmpeg trước khi chạy
    if not check_ffmpeg():
        raise HTTPException(
            status_code=500, 
            detail="FFmpeg is not configured or not found on the server. Please check the setup guide."
        )

    # 2. Lưu file upload vào thư mục tạm thời
    suffix = os.path.splitext(file.filename)[1] or ".tmp"
    input_fd, input_path = tempfile.mkstemp(suffix=suffix)
    os.close(input_fd)

    try:
        with open(input_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        print(f"Saved uploaded file to temporary path: {input_path}")
    except Exception as e:
        cleanup_file(input_path)
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded file: {str(e)}")

    # Khởi tạo các biến chứa đường dẫn file để cleanup sau
    wav_path = None

    try:
        # 3. Chuyển đổi định dạng file sang WAV 16kHz mono bằng FFmpeg
        print("Converting input file to standard 16kHz mono WAV...")
        try:
            wav_path = convert_to_wav(input_path)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Audio processing error (FFmpeg): {str(e)}")

        # 4. Thực hiện nhận diện giọng nói
        # Tự động chọn mô hình chất lượng cao 'medium' cho file upload để đảm bảo độ chính xác
        target_model = "medium"
        print(f"Starting transcription using model '{target_model}'...")
        # Nếu người dùng gửi string rỗng cho language, đổi thành None để tự động nhận diện
        lang_code = language if language and language.strip() != "" else None
        
        result = transcriber_manager.transcribe(
            audio_path=wav_path,
            model_size=target_model,
            language=lang_code
        )
        
        # Thực hiện lọc ngữ cảnh bằng LLM nếu được cấu hình
        if llm_refiner.is_configured() and result.get("segments"):
            print("Running LLM post-processing for batch segments...")
            refined_segs = await llm_refiner.refine_segments_batch(
                segments=result["segments"]
            )
            result["segments"] = refined_segs
        
        result["filename"] = file.filename
        return result

    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription error: {str(e)}")
    finally:
        # Đảm bảo dọn dẹp tất cả các file tạm sau khi đã gửi phản hồi hoặc xảy ra lỗi
        background_tasks.add_task(cleanup_file, input_path)
        if wav_path:
            background_tasks.add_task(cleanup_file, wav_path)

class TranscribeURLRequest(BaseModel):
    url: str
    model: str = "base"
    language: str = None

@app.post("/api/transcribe-url")
async def transcribe_url(
    request: TranscribeURLRequest,
    background_tasks: BackgroundTasks
):
    """
    Endpoint nhận URL (YouTube, TikTok, Direct media link, Google Drive...)
    Tải luồng âm thanh về, chuyển đổi sang WAV 16kHz và chạy Whisper AI.
    Tích hợp Fast-path lấy trực tiếp phụ đề YouTube nếu khả dụng.
    """
    # 1. Kiểm tra trạng thái FFmpeg trước khi chạy
    if not check_ffmpeg():
        raise HTTPException(
            status_code=500, 
            detail="FFmpeg is not configured or not found on the server. Please check the setup guide."
        )

    url = request.url
    model = request.model
    language = request.language

    # 2. Fast-path: Thử cào phụ đề trực tiếp từ YouTube
    video_id = extract_youtube_video_id(url)
    if video_id:
        print(f"Detected YouTube URL. Trying fast-path caption retrieval for video ID: {video_id}...")
        # Lấy phụ đề chạy bất đồng bộ trong Thread Pool để tránh blocking
        segments = await asyncio.to_thread(fetch_youtube_caption, video_id)
        if segments:
            print("Successfully retrieved captions from YouTube! Running LLM refinement if configured...")
            result = {
                "language": language or "auto",
                "duration": segments[-1]["end"] if segments else 0.0,
                "segments": segments,
                "filename": f"youtube_{video_id}"
            }
            
            # Thực hiện lọc ngữ cảnh bằng LLM nếu được cấu hình
            if llm_refiner.is_configured() and result.get("segments"):
                print("Running LLM post-processing for fast-path YouTube segments...")
                refined_segs = await llm_refiner.refine_segments_batch(
                    segments=result["segments"]
                )
                result["segments"] = refined_segs
                
            return result
            
        print("Fast-path captions not available or failed. Falling back to slow-path download & Whisper STT...")

    # Luồng Slow-path truyền thống:
    # 3. Tải âm thanh từ URL
    downloaded_path = None
    try:
        print(f"Starting download from URL: {url}")
        downloaded_path = download_audio(url)
        print(f"Downloaded audio to temporary path: {downloaded_path}")
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to download audio from the provided URL. Error: {str(e)}"
        )

    wav_path = None
    try:
        # 4. Chuyển đổi file tải về sang chuẩn WAV 16kHz
        print("Converting downloaded audio to WAV 16kHz...")
        wav_path = convert_to_wav(downloaded_path)
        
        # 5. Thực hiện nhận diện giọng nói
        # Tự động chọn mô hình chất lượng cao 'medium' cho URL transcription để đảm bảo độ chính xác
        target_model = "medium"
        print(f"Starting transcription using model '{target_model}'...")
        # Nếu người dùng gửi string rỗng cho language, đổi thành None để tự động nhận diện
        lang_code = language if language and language.strip() != "" else None
        
        result = transcriber_manager.transcribe(
            audio_path=wav_path,
            model_size=target_model,
            language=lang_code
        )
        
        # Thực hiện lọc ngữ cảnh bằng LLM nếu được cấu hình
        if llm_refiner.is_configured() and result.get("segments"):
            print("Running LLM post-processing for URL batch segments...")
            refined_segs = await llm_refiner.refine_segments_batch(
                segments=result["segments"]
            )
            result["segments"] = refined_segs
        
        # Trả về kèm thông tin tên file (trích xuất từ url hoặc tiêu đề)
        import urllib.parse
        parsed = urllib.parse.urlparse(url)
        filename = os.path.basename(parsed.path) or "video_from_url"
        result["filename"] = filename
        return result

    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription error: {str(e)}")
    finally:
        # Đăng ký dọn dẹp các file tạm ở background sau khi đã trả phản hồi
        if downloaded_path:
            background_tasks.add_task(cleanup_file, downloaded_path)
        if wav_path:
            background_tasks.add_task(cleanup_file, wav_path)


async def background_refine(websocket: WebSocket, segment_id: int, raw_text: str, history: list):
    """
    Tác vụ chạy ngầm gửi câu lên LLM Refiner bất đồng bộ để tránh chặn WebSocket event loop.
    Đồng thời áp dụng bộ lọc thông minh (Selective Refinement) để tiết kiệm tài nguyên.
    """
    try:
        # 1. Bộ lọc thông minh: Bỏ qua nếu câu quá ngắn (<= 4 từ)
        words = raw_text.strip().split()
        if len(words) <= 4:
            return

        # 2. Tinh chỉnh qua LLM Refiner
        refined_text = await llm_refiner.refine_text(
            text=raw_text,
            context_history=history
        )

        # 3. Gửi cập nhật về client nếu câu dịch được cải thiện/thay đổi
        if refined_text and refined_text.strip() != raw_text.strip():
            await websocket.send_json({
                "type": "refined_update",
                "segment_id": segment_id,
                "text": refined_text
            })
            
            # Cập nhật lịch sử hội thoại của transcriber
            try:
                for idx, text in enumerate(history):
                    if text == raw_text:
                        history[idx] = refined_text
                        break
            except Exception:
                pass
    except Exception as e:
        logger.error(f"Error in background live refinement: {e}")


@app.websocket("/api/stream-transcribe")
async def websocket_endpoint(websocket: WebSocket):
    """
    Endpoint nhận dữ liệu âm thanh trực tiếp từ client qua WebSocket và
    trả về phụ đề nhận dạng trong thời gian thực.
    """
    await websocket.accept()
    
    # Đọc cấu hình từ query parameters
    params = websocket.query_params
    # Luôn cố định sử dụng mô hình tối ưu cho thời gian thực 'base' cho live transcription
    model_size = "base"
    language = params.get("language", None)
    if not language or language == "auto" or language.strip() == "":
        language = None
        
    refine_enabled = llm_refiner.is_configured()
        
    logger.info(f"WebSocket client connected: model={model_size}, language={language}, refine={refine_enabled}")
    transcriber = StreamingTranscriber(model_size=model_size, language=language)
    
    import time
    last_transcribe_time = 0.0
    transcribe_interval = 0.5  # Chạy nhận dạng tối đa 2 lần mỗi giây
    
    try:
        while True:
            # Nhận gói tin từ WebSocket
            data = await websocket.receive()
            
            if "bytes" in data:
                audio_bytes = data["bytes"]
                transcriber.append_audio(audio_bytes)
                
                # Thực hiện nhận diện định kỳ trên buffer hiện tại và gửi kết quả về
                current_time = time.time()
                if current_time - last_transcribe_time >= transcribe_interval:
                    try:
                        result = await asyncio.to_thread(transcriber.transcribe_current)
                        
                        # Nếu chốt câu, thực hiện cập nhật lịch sử và gửi kết quả thô về ngay lập tức
                        if result.get("segments"):
                            raw_texts = [seg["text"] for seg in result["segments"]]
                            
                            if result.get("is_final"):
                                for text in raw_texts:
                                    transcriber.transcript_history.append(text)
                                    
                                # Giới hạn lịch sử
                                if len(transcriber.transcript_history) > 5:
                                    transcriber.transcript_history = transcriber.transcript_history[-5:]
                                    
                                # Tạo task chạy ngầm tinh chỉnh nếu được cấu hình
                                if refine_enabled:
                                    for seg in result["segments"]:
                                        asyncio.create_task(
                                            background_refine(
                                                websocket=websocket,
                                                segment_id=seg["id"],
                                                raw_text=seg["text"],
                                                history=transcriber.transcript_history
                                            )
                                        )
                                
                        await websocket.send_json(result)
                        last_transcribe_time = time.time()
                    except Exception as e:
                        import traceback
                        logger.error("Error during streaming transcription:")
                        traceback.print_exc()
                        await websocket.send_json({"error": str(e)})
                    
            elif "text" in data:
                # Cho phép nhận diện các gói điều khiển JSON (ví dụ đóng luồng)
                import json
                try:
                    msg = json.loads(data["text"])
                    if msg.get("type") == "close":
                        logger.info("Client requested to close stream. Flushing remaining buffer...")
                        final_result = await asyncio.to_thread(transcriber.flush)
                        
                        # Tinh chỉnh câu cuối trước khi trả về nếu được bật
                        if refine_enabled and final_result.get("segments"):
                            for seg in final_result["segments"]:
                                refined_text = await llm_refiner.refine_text(
                                    text=seg["text"],
                                    context_history=transcriber.transcript_history
                                )
                                seg["text"] = refined_text
                                
                        await websocket.send_json(final_result)
                        break
                except Exception as e:
                    logger.error(f"Error processing text message or flushing: {e}")
                    break
                    
    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected normally")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
    finally:
        logger.info("WebSocket connection closed, cleaning up streaming buffer")
