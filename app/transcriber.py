import os
import torch
import gc

class TranscriptionManager:
    def __init__(self):
        self.model = None
        self.current_model_size = None

    def get_model(self, model_size: str = "base"):
        """
        Lấy mô hình Whisper từ bộ nhớ cache hoặc load mới từ disk.
        Tự động dọn dẹp VRAM khi chuyển đổi giữa các kích thước mô hình (Tiny -> Small...).
        """
        if self.model is not None and self.current_model_size == model_size:
            return self.model

        # Giải phóng bộ nhớ GPU trước khi tải mô hình mới
        if self.model is not None:
            print(f"Unloading previous model '{self.current_model_size}' to free VRAM...")
            del self.model
            self.model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Xác định thiết bị chạy (GPU CUDA hoặc CPU)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Thiết lập kiểu dữ liệu tính toán (float16 tối ưu cho GPU Nvidia, int8 cho CPU)
        compute_type = "float16" if device == "cuda" else "int8"
        
        # Load mô hình Faster-Whisper
        print(f"Loading Whisper model '{model_size}' on '{device}' (Compute type: {compute_type})...")
        from faster_whisper import WhisperModel
        
        # Khởi tạo mô hình
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        self.current_model_size = model_size
        
        return self.model

    def transcribe(self, audio_path: str, model_size: str = "base", language: str = None) -> dict:
        """
        Thực hiện nhận diện giọng nói và chuyển đổi sang văn bản.
        """
        model = self.get_model(model_size)
        
        # Cấu hình tối ưu hóa cho tiếng Việt hoặc cấu hình mặc định
        initial_prompt = None
        current_beam_size = 5
        no_repeat_ngram_size = 0
        
        if language == "vi":
            initial_prompt = "Chào mọi người, đây là cuộc họp trực tuyến nói tiếng Việt chính xác, đầy đủ dấu, ngôn từ tự nhiên, không viết tắt, không dịch sai chính tả."
            current_beam_size = 7
            no_repeat_ngram_size = 3
        
        # Thực hiện nhận diện
        # beam_size=5 là cấu hình cân bằng, beam_size=7 cho tiếng Việt
        # Nếu language=None, mô hình sẽ tự động nhận diện ngôn ngữ
        segments, info = model.transcribe(
            audio_path,
            beam_size=current_beam_size,
            language=language,
            initial_prompt=initial_prompt,
            no_repeat_ngram_size=no_repeat_ngram_size,
            vad_filter=True
        )
        
        segments_list = []
        for segment in segments:
            segments_list.append({
                "id": segment.id,
                "start": round(segment.start, 2),
                "end": round(segment.end, 2),
                "text": segment.text.strip(),
                "confidence": round(segment.avg_logprob, 4)
            })
            
        return {
            "language": info.language,
            "language_probability": round(info.language_probability, 4),
            "duration": round(info.duration, 2),
            "segments": segments_list
        }

# Khởi tạo một thực thể duy nhất dùng chung cho toàn server (Singleton pattern)
transcriber_manager = TranscriptionManager()


import numpy as np

class StreamingTranscriber:
    def __init__(self, model_size: str = "base", language: str = None):
        self.model_size = model_size
        self.language = language
        self.audio_buffer = np.zeros(0, dtype=np.float32)
        self.sample_rate = 16000
        self.time_offset = 0.0

    def append_audio(self, chunk_bytes: bytes):
        """Chuyển đổi 16-bit PCM bytes sang float32 và ghép vào buffer."""
        if not chunk_bytes or len(chunk_bytes) == 0:
            return
        # Chuyển đổi từ raw bytes (PCM 16-bit) sang float32 trong khoảng [-1.0, 1.0]
        new_samples = np.frombuffer(chunk_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        self.audio_buffer = np.concatenate([self.audio_buffer, new_samples])

    def get_duration(self) -> float:
        return len(self.audio_buffer) / self.sample_rate

    def transcribe_current(self) -> dict:
        """Thực hiện nhận diện trên buffer hiện tại và quyết định có chốt câu hay không."""
        duration = self.get_duration()
        if duration < 0.5:
            return {"segments": [], "is_final": False}
            
        model = transcriber_manager.get_model(self.model_size)
        
        # Cấu hình tối ưu hóa cho tiếng Việt hoặc cấu hình mặc định cho luồng live
        initial_prompt = None
        current_beam_size = 3
        no_repeat_ngram_size = 0
        
        if self.language == "vi":
            initial_prompt = "Chào mọi người, đây là cuộc họp trực tuyến nói tiếng Việt chính xác, đầy đủ dấu, ngôn từ tự nhiên, không viết tắt, không dịch sai chính tả."
            current_beam_size = 7
            no_repeat_ngram_size = 3
            
        # Nhận diện giọng nói từ mảng float32 trực tiếp
        segments, info = model.transcribe(
            self.audio_buffer,
            beam_size=current_beam_size,
            language=self.language,
            initial_prompt=initial_prompt,
            no_repeat_ngram_size=no_repeat_ngram_size,
            vad_filter=True
        )
        
        segments_list = list(segments)
        res_segments = []
        for s in segments_list:
            res_segments.append({
                "start": round(self.time_offset + s.start, 2),
                "end": round(self.time_offset + s.end, 2),
                "text": s.text.strip()
            })
            
        should_commit = False
        if len(segments_list) > 0:
            last_end = segments_list[-1].end
            silence_at_end = duration - last_end
            # Nếu im lặng quá 1.5 giây hoặc buffer quá 15 giây, thực hiện chốt (commit)
            if silence_at_end > 1.5 or duration > 15.0:
                should_commit = True
        elif duration > 5.0:
            # Im lặng kéo dài và không nhận diện được chữ nào, dọn buffer để tránh lag
            should_commit = True
            
        if should_commit:
            if len(segments_list) > 0:
                last_end = segments_list[-1].end
                # Dịch chuyển time_offset theo thời gian kết thúc của segment cuối cùng
                self.time_offset += last_end
                # Giữ lại phần audio dư thừa chưa được nhận dạng ở cuối buffer
                keep_samples = len(self.audio_buffer) - int(last_end * self.sample_rate)
                if keep_samples > 0:
                    self.audio_buffer = self.audio_buffer[-keep_samples:]
                else:
                    self.audio_buffer = np.zeros(0, dtype=np.float32)
            else:
                self.time_offset += duration
                self.audio_buffer = np.zeros(0, dtype=np.float32)
                
            return {"segments": res_segments, "is_final": True}
            
        return {"segments": res_segments, "is_final": False}

    def flush(self) -> dict:
        """Buộc nhận dạng và trả về toàn bộ phần âm thanh còn sót lại trong buffer khi đóng kết nối."""
        duration = self.get_duration()
        if duration < 0.1:
            return {"segments": [], "is_final": True}
            
        model = transcriber_manager.get_model(self.model_size)
        
        # Cấu hình tối ưu hóa cho tiếng Việt hoặc cấu hình mặc định
        initial_prompt = None
        current_beam_size = 3
        no_repeat_ngram_size = 0
        
        if self.language == "vi":
            initial_prompt = "Chào mọi người, đây là cuộc họp trực tuyến nói tiếng Việt chính xác, đầy đủ dấu, ngôn từ tự nhiên, không viết tắt, không dịch sai chính tả."
            current_beam_size = 7
            no_repeat_ngram_size = 3
            
        segments, info = model.transcribe(
            self.audio_buffer,
            beam_size=current_beam_size,
            language=self.language,
            initial_prompt=initial_prompt,
            no_repeat_ngram_size=no_repeat_ngram_size,
            vad_filter=True
        )
        
        res_segments = []
        for s in list(segments):
            res_segments.append({
                "start": round(self.time_offset + s.start, 2),
                "end": round(self.time_offset + s.end, 2),
                "text": s.text.strip()
            })
            
        self.audio_buffer = np.zeros(0, dtype=np.float32)
        return {"segments": res_segments, "is_final": True}


