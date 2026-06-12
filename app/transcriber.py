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
        
        # Thực hiện nhận diện
        # beam_size=5 là cấu hình cân bằng giữa độ chính xác và tốc độ
        # Nếu language=None, mô hình sẽ tự động nhận diện ngôn ngữ
        segments, info = model.transcribe(
            audio_path,
            beam_size=5,
            language=language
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
