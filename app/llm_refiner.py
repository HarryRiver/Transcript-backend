import os
import httpx
import logging
import re
import random
import asyncio

logger = logging.getLogger("uvicorn")

def load_dotenv(env_path: str = ".env"):
    """
    Hàm đọc thủ công tệp .env để tránh cài đặt thư mục phụ thuộc python-dotenv
    """
    # Tìm tệp .env từ thư mục hiện tại hoặc thư mục cha của dự án
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    actual_path = os.path.join(base_dir, env_path)
    
    if os.path.exists(actual_path):
        try:
            with open(actual_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if "=" in line:
                        key, val = line.split("=", 1)
                        key = key.strip()
                        val = val.strip()
                        if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                            val = val[1:-1]
                        os.environ[key] = val
        except Exception as e:
            logger.warning(f"Failed to load custom .env file: {e}")

# Load môi trường ngay khi import module
load_dotenv()

class LLMRefiner:
    def __init__(self):
        # Đọc cấu hình từ biến môi trường
        self.api_key = os.getenv("GEMINI_API_KEY")
        self.openai_key = os.getenv("OPENAI_API_KEY")
        
        # Quyết định Provider dựa trên cấu hình (mặc định ưu tiên gemini nếu có key)
        default_provider = "gemini" if self.api_key else "openai" if self.openai_key else "ollama"
        self.provider = os.getenv("LLM_PROVIDER", default_provider)
        
        # Chọn model mặc định tương ứng
        default_model = "gemini-2.5-flash"
        if self.provider == "openai":
            default_model = "gpt-4o-mini"
        elif self.provider == "ollama":
            default_model = "qwen2.5:7b"
            
        self.model = os.getenv("LLM_MODEL", default_model)
        self.ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")

    def is_configured(self) -> bool:
        """
        Kiểm tra xem hệ thống đã được cấu hình khóa API hoặc Provider hợp lệ chưa.
        """
        if self.provider == "gemini" and self.api_key and self.api_key.strip():
            return True
        if self.provider == "openai" and self.openai_key and self.openai_key.strip():
            return True
        if self.provider == "ollama":
            return True
        return False

    async def _post_with_retry(self, client: httpx.AsyncClient, url: str, headers: dict, json_body: dict, provider: str, max_attempts: int = 4) -> httpx.Response:
        """
        Thực hiện gửi yêu cầu POST với cơ chế Exponential Backoff và Jitter (Full Jitter)
        để tránh làm quá tải hệ thống AI khi gặp lỗi Rate Limit (429) hoặc lỗi tạm thời (5xx).
        """
        base_backoff = 1.0  # Thời gian chờ cơ bản (giây)
        max_backoff = 10.0  # Thời gian chờ tối đa (giây)
        
        for attempt in range(max_attempts):
            try:
                resp = await client.post(url, headers=headers, json=json_body)
                if resp.status_code == 200:
                    return resp
                
                # Retry khi gặp Rate Limit (429) hoặc Server Error (5xx)
                if resp.status_code in (429, 500, 502, 503, 504):
                    logger.warning(
                        f"LLM Provider {provider} returned status {resp.status_code} on attempt {attempt + 1}/{max_attempts}. "
                        "Retrying..."
                    )
                else:
                    # Các lỗi client khác (400, 401, 403...) không retry
                    return resp
            except (httpx.ConnectError, httpx.TimeoutException) as e:
                logger.warning(
                    f"Network error on LLM Provider {provider} (attempt {attempt + 1}/{max_attempts}): {e}. "
                    "Retrying..."
                )
            
            if attempt == max_attempts - 1:
                break
                
            # Full Jitter formula: sleep = random.uniform(0, min(max_backoff, base_backoff * (2 ** attempt)))
            sleep_time = random.uniform(0, min(max_backoff, base_backoff * (2 ** attempt)))
            logger.info(f"Sleeping for {sleep_time:.2f} seconds before retrying...")
            await asyncio.sleep(sleep_time)
            
        return None

    async def refine_text(self, text: str, context_history: list = None) -> str:
        """
        Tinh chỉnh một câu hội thoại thô từ Whisper cho luồng Live Stream.
        """
        if not text or not text.strip():
            return text
            
        if not self.is_configured():
            return text

        system_instruction = (
            "Bạn là một trợ lý AI biên tập và tinh chỉnh phụ đề tiếng Việt chuyên nghiệp, chuyên sửa lỗi nhận dạng Speech-to-Text (STT).\n"
            "Hội thoại đầu vào thường là cuộc trò chuyện trong môi trường công sở, kỹ thuật, công nghệ hoặc đời sống hàng ngày của người Việt, nơi thường xuyên sử dụng từ mượn tiếng Anh hoặc thuật ngữ chuyên ngành (code-switching).\n\n"
            "Nhiệm vụ của bạn:\n"
            "Hãy chuyển hóa văn bản thô từ hệ thống STT (có thể bị sai chính tả tiếng Việt, ghi âm sai từ tiếng Anh hoặc phiên âm méo mó) thành câu văn trôi chảy, đúng chính tả, đúng ngữ cảnh.\n\n"
            "Các quy tắc bắt buộc:\n"
            "1. TỰ ĐỘNG CHUẨN HÓA THUẬT NGỮ (Không cần bảng thuật ngữ bên ngoài):\n"
            "   Dựa vào ngữ cảnh để sửa các lỗi phiên âm, phát âm thô sang tiếng Anh chuyên ngành hoặc từ mượn phổ biến đúng chính tả:\n"
            "   - Nhóm công việc/họp hành: 'đét lai' -> 'deadline', 'tát'/'task'/'tác' -> 'task', 'kpi' -> 'KPI', 'mít tinh'/'mit tin' -> 'meeting', 'ri pọt'/'rì pọt' -> 'report', 'phít bách'/'phít bét' -> 'feedback', 'lai'/'xờ lai' -> 'slide', 'pre sen tấy sơn' -> 'presentation', 'team' -> 'team', 'ma na giơ' -> 'manager', 'ô tê' -> 'OT', 'sếp' -> 'sếp'...\n"
            "   - Nhóm công nghệ/lập trình: 'bắc'/'bấc' -> 'bug', 'đi bắc'/'đi bấc' -> 'debug', 'đi ploi'/'đờ ploi' -> 'deploy', 'sơ vơ'/'sẹc vơ' -> 'server', 'đa ta bây'/'đây ta bây' -> 'database', 'ây bi ai'/'a bi ai' -> 'API', 'cốt'/'code' -> 'code', 'phờ ron en' -> 'frontend', 'bách en' -> 'backend', 'tét'/'tét tơ' -> 'test'/'tester', 'xì tay giang'/'stếch giang'/'stây ginh' -> 'staging', 'pờ rồ dắc sơn'/'prô dắc' -> 'production', 'ghít' -> 'git', 'cơm mít'/'cơ mít' -> 'commit', 'pút' -> 'push', 'pun' -> 'pull', 'cờ lon' -> 'clone'...\n"
            "   - Nhóm từ mượn/giao tiếp: 'áp'/'app' -> 'app', 'chát' -> 'chat', 'con'/'call' -> 'call', 'vi de o' -> 'video', 'linh' -> 'link', 'goép sài'/'oép sai' -> 'website', 'i meo' -> 'email', 'chát bốc' -> 'chatbot', 'phai' -> 'file', 'pho đơ' -> 'folder', 'đao loát' -> 'download', 'úp loát' -> 'upload'...\n"
            "2. SỬA LỖI CHÍNH TẢ TIẾNG VIỆT & NGỮ CẢNH: Sửa các từ nói ngọng, thiếu dấu, viết sai chính tả tiếng Việt để phù hợp với các câu trước và sau.\n"
            "3. LÀM SẠCH VĂN BẢN: Loại bỏ các từ đệm vô nghĩa lặp lại nhiều lần (à, ừm, thì, là, mà, kiểu như) nhưng KHÔNG thay đổi cấu trúc nội dung chính.\n"
            "4. DẤU CÂU & VIẾT HOA: Thêm dấu câu hợp lý (phẩy, chấm, hỏi) để câu văn rõ nghĩa và viết hoa đúng tên riêng, chữ đầu câu.\n"
            "5. TUYỆT ĐỐI KHÔNG tự sáng tạo ý tưởng mới, không thêm thắt thông tin nằm ngoài bản gốc. Giữ đúng giọng điệu và ý nghĩa của người nói.\n\n"
            "Chỉ trả về DUY NHẤT đoạn văn bản đã được tinh chỉnh, không giải thích hay thêm bất kỳ ghi chú nào khác."
        )

        prompt = ""
        if context_history:
            history_str = " | ".join(context_history)
            prompt += f"Ngữ cảnh các câu nói trước: {history_str}\n\n"
            
        prompt += f"Văn bản thô từ STT: {text}\n\nVăn bản tinh chỉnh:"

        try:
            if self.provider == "gemini":
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
                headers = {"Content-Type": "application/json"}
                body = {
                    "contents": [{"parts": [{"text": f"{system_instruction}\n\n{prompt}"}]}],
                    "generationConfig": {"temperature": 0.2}
                }
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await self._post_with_retry(client, url, headers, body, "Gemini")
                    if resp and resp.status_code == 200:
                        data = resp.json()
                        refined = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                        return refined
                    else:
                        err_text = resp.text if resp else "Connection Failed"
                        logger.error(f"Gemini API returned error: {err_text}")
            
            elif self.provider == "openai":
                url = "https://api.openai.com/v1/chat/completions"
                headers = {
                    "Authorization": f"Bearer {self.openai_key}",
                    "Content-Type": "application/json"
                }
                body = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": 0.2
                }
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await self._post_with_retry(client, url, headers, body, "OpenAI")
                    if resp and resp.status_code == 200:
                        data = resp.json()
                        refined = data["choices"][0]["message"]["content"].strip()
                        return refined
                    else:
                        err_text = resp.text if resp else "Connection Failed"
                        logger.error(f"OpenAI API returned error: {err_text}")

            elif self.provider == "ollama":
                body = {
                    "model": self.model,
                    "prompt": f"{system_instruction}\n\n{prompt}",
                    "stream": False,
                    "options": {"temperature": 0.2}
                }
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await self._post_with_retry(client, self.ollama_url, {}, body, "Ollama")
                    if resp and resp.status_code == 200:
                        data = resp.json()
                        refined = data["response"].strip()
                        return refined
                    else:
                        err_text = resp.text if resp else "Connection Failed"
                        logger.error(f"Ollama API returned error: {err_text}")

        except Exception as e:
            logger.error(f"Error during LLM refinement: {e}")
            
        return text

    async def refine_segments_batch(self, segments: list) -> list:
        """
        Tinh chỉnh một loạt các phân đoạn để tối ưu hóa hiệu suất và cuộc gọi API.
        Gộp 15 phân đoạn thành 1 cuộc gọi duy nhất.
        """
        if not segments:
            return segments
            
        if not self.is_configured():
            return segments

        batch_size = 15
        refined_segments = [dict(seg) for seg in segments]
        
        for i in range(0, len(refined_segments), batch_size):
            chunk = refined_segments[i:i+batch_size]
            
            system_instruction = (
                "Bạn là một trợ lý AI biên tập và tinh chỉnh phụ đề tiếng Việt chuyên nghiệp, chuyên sửa lỗi nhận dạng Speech-to-Text (STT) theo lô (batch).\n"
                "Nhiệm vụ của bạn là nhận vào một danh sách các câu phụ đề dịch thô được đánh số thứ tự dạng [1], [2]... từ hệ thống STT (có lỗi chính tả, thiếu dấu, từ tiếng Anh bị viết sai hoặc phiên âm méo mó) và trả về danh sách các câu đã được tinh chỉnh.\n\n"
                "Quy tắc tinh chỉnh:\n"
                "1. TỰ ĐỘNG CHUẨN HÓA THUẬT NGỮ (Không cần bảng thuật ngữ bên ngoài):\n"
                "   Dựa vào ngữ cảnh để sửa các lỗi phiên âm, phát âm thô sang tiếng Anh chuyên ngành hoặc từ mượn phổ biến đúng chính tả:\n"
                "   - Nhóm công việc/họp hành: 'đét lai' -> 'deadline', 'tát'/'task'/'tác' -> 'task', 'kpi' -> 'KPI', 'mít tinh'/'mit tin' -> 'meeting', 'ri pọt'/'rì pọt' -> 'report', 'phít bách'/'phít bét' -> 'feedback', 'lai'/'xờ lai' -> 'slide', 'pre sen tấy sơn' -> 'presentation', 'team' -> 'team', 'ma na giơ' -> 'manager', 'ô tê' -> 'OT', 'sếp' -> 'sếp'...\n"
                "   - Nhóm công nghệ/lập trình: 'bắc'/'bấc' -> 'bug', 'đi bắc'/'đi bấc' -> 'debug', 'đi ploi'/'đờ ploi' -> 'deploy', 'sơ vơ'/'sẹc vơ' -> 'server', 'đa ta bây'/'đây ta bây' -> 'database', 'ây bi ai'/'a bi ai' -> 'API', 'cốt'/'code' -> 'code', 'phờ ron en' -> 'frontend', 'bách en' -> 'backend', 'tét'/'tét tơ' -> 'test'/'tester', 'xì tay giang'/'stếch giang'/'stây ginh' -> 'staging', 'pờ rồ dắc sơn'/'prô dắc' -> 'production', 'ghít' -> 'git', 'cơm mít'/'cơ mít' -> 'commit', 'pút' -> 'push', 'pun' -> 'pull', 'cờ lon' -> 'clone'...\n"
                "   - Nhóm từ mượn/giao tiếp: 'áp'/'app' -> 'app', 'chát' -> 'chat', 'con'/'call' -> 'call', 'vi de o' -> 'video', 'linh' -> 'link', 'goép sài'/'oép sai' -> 'website', 'i meo' -> 'email', 'chát bốc' -> 'chatbot', 'phai' -> 'file', 'pho đơ' -> 'folder', 'đao loát' -> 'download', 'úp loát' -> 'upload'...\n"
                "2. SỬA LỖI CHÍNH TẢ TIẾNG VIỆT & NGỮ CẢNH: Sửa các từ nói ngọng, thiếu dấu, viết sai chính tả tiếng Việt để phù hợp với ngữ cảnh hội thoại.\n"
                "3. LÀM SẠCH VĂN BẢN: Loại bỏ các từ đệm vô nghĩa lặp lại nhiều lần (à, ừm, thì, là, mà, kiểu như).\n"
                "4. DẤU CÂU & VIẾT HOA: Thêm dấu câu hợp lý và viết hoa đúng tên riêng, đầu câu.\n"
                "5. GIỮ NGUYÊN ĐỊNH DẠNG ĐÁNH SỐ: Bắt buộc giữ nguyên tiền tố số thứ tự dạng [1], [2]... cho mỗi câu tương ứng ở đầu ra. Không tự ý gộp câu, chia câu hay bớt câu.\n"
                "6. KHÔNG tự ý sáng tạo nội dung mới, không thêm lời giải thích nào khác."
            )
            
            prompt = "Danh sách câu thô cần sửa:\n"
            for idx, seg in enumerate(chunk):
                prompt += f"[{idx + 1}] {seg['text']}\n"
                
            prompt += "\nDanh sách câu sau khi đã sửa:\n"
            
            try:
                refined_texts = []
                if self.provider == "gemini":
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
                    headers = {"Content-Type": "application/json"}
                    body = {
                        "contents": [{"parts": [{"text": f"{system_instruction}\n\n{prompt}"}]}],
                        "generationConfig": {"temperature": 0.1}
                    }
                    async with httpx.AsyncClient(timeout=20.0) as client:
                        resp = await self._post_with_retry(client, url, headers, body, "Gemini Batch")
                        if resp and resp.status_code == 200:
                            data = resp.json()
                            raw_resp = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                            refined_texts = self._parse_batch_response(raw_resp, len(chunk))
                        else:
                            err_text = resp.text if resp else "Connection Failed"
                            logger.error(f"Gemini API batch returned error: {err_text}")
                            
                elif self.provider == "openai":
                    url = "https://api.openai.com/v1/chat/completions"
                    headers = {
                        "Authorization": f"Bearer {self.openai_key}",
                        "Content-Type": "application/json"
                    }
                    body = {
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": system_instruction},
                            {"role": "user", "content": prompt}
                        ],
                        "temperature": 0.1
                    }
                    async with httpx.AsyncClient(timeout=20.0) as client:
                        resp = await self._post_with_retry(client, url, headers, body, "OpenAI Batch")
                        if resp and resp.status_code == 200:
                            data = resp.json()
                            raw_resp = data["choices"][0]["message"]["content"].strip()
                            refined_texts = self._parse_batch_response(raw_resp, len(chunk))
                        else:
                            err_text = resp.text if resp else "Connection Failed"
                            logger.error(f"OpenAI API batch returned error: {err_text}")
                            
                elif self.provider == "ollama":
                    body = {
                        "model": self.model,
                        "prompt": f"{system_instruction}\n\n{prompt}",
                        "stream": False,
                        "options": {"temperature": 0.1}
                    }
                    async with httpx.AsyncClient(timeout=30.0) as client:
                        resp = await self._post_with_retry(client, self.ollama_url, {}, body, "Ollama Batch")
                        if resp and resp.status_code == 200:
                            data = resp.json()
                            raw_resp = data["response"].strip()
                            refined_texts = self._parse_batch_response(raw_resp, len(chunk))
                        else:
                            err_text = resp.text if resp else "Connection Failed"
                            logger.error(f"Ollama batch returned error: {err_text}")

                # Cập nhật kết quả đã tinh chỉnh
                if len(refined_texts) == len(chunk):
                    for idx, refined_text in enumerate(refined_texts):
                        refined_segments[i + idx]["text"] = refined_text
                else:
                    logger.warning(f"Batch response length mismatch: got {len(refined_texts)}, expected {len(chunk)}. Keeping raw texts.")
                    
            except Exception as e:
                logger.error(f"Error during batch LLM refinement: {e}")
                
        return refined_segments

    def _parse_batch_response(self, response_text: str, expected_count: int) -> list:
        lines = response_text.split("\n")
        results = []
        
        pattern = re.compile(r"^\[(\d+)\]\s*(.*)$")
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            match = pattern.match(line)
            if match:
                results.append(match.group(2).strip())
                
        if len(results) == expected_count:
            return results
            
        raw_lines = [l.strip() for l in lines if l.strip()]
        if len(raw_lines) == expected_count:
            cleaned = []
            for rl in raw_lines:
                cleaned.append(re.sub(r"^\d+[\.\-/]\s*", "", rl).strip())
            return cleaned
            
        return []

# Singleton instance của bộ lọc LLM
llm_refiner = LLMRefiner()
