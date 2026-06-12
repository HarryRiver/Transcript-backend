import os
import re
import tempfile
import urllib.parse
import httpx
import yt_dlp

def parse_google_drive_url(url: str) -> str:
    """
    Chuyển đổi link chia sẻ Google Drive thành link tải trực tiếp (Direct Download Link).
    """
    # Trích xuất File ID từ link /file/d/FILE_ID/...
    match_d = re.search(r'/file/d/([a-zA-Z0-9_-]+)', url)
    if match_d:
        file_id = match_d.group(1)
        return f"https://docs.google.com/uc?export=download&confirm=t&id={file_id}"
    
    # Trích xuất File ID từ link ?id=FILE_ID
    match_id = re.search(r'id=([a-zA-Z0-9_-]+)', url)
    if match_id:
        file_id = match_id.group(1)
        return f"https://docs.google.com/uc?export=download&confirm=t&id={file_id}"
        
    return url

def download_direct_url(url: str) -> str:
    """
    Tải file media trực tiếp từ một đường dẫn tĩnh.
    """
    temp_dir = tempfile.gettempdir()
    parsed = urllib.parse.urlparse(url)
    filename = os.path.basename(parsed.path)
    _, ext = os.path.splitext(filename)
    if not ext:
        ext = ".mp4"  # Mặc định là mp4 nếu URL không chứa phần mở rộng rõ ràng
        
    output_fd, output_path = tempfile.mkstemp(suffix=ext, dir=temp_dir)
    os.close(output_fd)
    
    print(f"Downloading direct URL: {url} -> {output_path}")
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    
    with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=60.0) as r:
        r.raise_for_status()
        with open(output_path, "wb") as f:
            for chunk in r.iter_bytes(chunk_size=8192):
                f.write(chunk)
                
    return output_path

def download_social_url(url: str) -> str:
    """
    Sử dụng yt-dlp để tải về luồng âm thanh tốt nhất (bestaudio) từ YouTube, TikTok, Facebook, v.v.
    """
    temp_dir = tempfile.gettempdir()
    # Đường dẫn output mẫu cho file tải về
    outtmpl = os.path.join(temp_dir, 'transcribe_dl_%(id)s.%(ext)s')
    
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': outtmpl,
        'quiet': True,
        'no_warnings': True,
        'http_headers': {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'en-us,en;q=0.5',
            'Sec-Fetch-Mode': 'navigate',
        },
    }
    
    print(f"Downloading social URL using yt-dlp: {url}")
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        # Tải metadata và file
        info = ydl.extract_info(url, download=True)
        filepath = ydl.prepare_filename(info)
        
        # Trường hợp file tải về tồn tại chính xác theo đường dẫn mẫu
        if os.path.exists(filepath):
            return filepath
            
        # Trường hợp yt-dlp tự động đổi phần mở rộng của file sau khi tải
        base, _ = os.path.splitext(filepath)
        for f in os.listdir(temp_dir):
            full_path = os.path.join(temp_dir, f)
            if full_path.startswith(base) and os.path.isfile(full_path):
                return full_path
                
        raise FileNotFoundError(f"Không tìm thấy file audio tải về cho URL: {url}")

def download_audio(url: str) -> str:
    """
    Hàm điều phối: Phân tích đường dẫn URL và tải file âm thanh thích hợp về.
    """
    url = url.strip()
    
    # 1. Xử lý link Google Drive
    if "drive.google.com" in url:
        drive_direct_url = parse_google_drive_url(url)
        return download_direct_url(drive_direct_url)
        
    # 2. Xử lý Link file trực tiếp (Direct URL)
    url_lower = url.lower()
    # Kiểm tra xem link có kết thúc bằng định dạng media phổ biến
    media_extensions = ['.mp3', '.wav', '.m4a', '.flac', '.ogg', '.aac', '.mp4', '.mkv', '.mov', '.avi', '.webm']
    is_direct_link = any(url_lower.split('?')[0].endswith(ext) for ext in media_extensions)
    
    if is_direct_link:
        return download_direct_url(url)
        
    # 3. Mặc định dùng yt-dlp cho các nền tảng mạng xã hội và dịch vụ video khác
    return download_social_url(url)
