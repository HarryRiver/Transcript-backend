import re
import logging
from youtube_transcript_api import YouTubeTranscriptApi

logger = logging.getLogger("uvicorn")

def extract_youtube_video_id(url: str) -> str:
    """
    Trích xuất Video ID từ các định dạng URL YouTube khác nhau.
    Trả về ID 11 ký tự nếu thành công, ngược lại trả về None.
    """
    if not url:
        return None
        
    # Các mẫu regex phổ biến cho YouTube URLs (bao gồm cả di động, Shorts, Embed và URL có tham số thời gian)
    patterns = [
        r'(?:https?://)?(?:www\.)?(?:m\.)?(?:youtube\.com/watch\?v=|youtu\.be/|youtube\.com/embed/|youtube\.com/shorts/)([a-zA-Z0-9_-]{11})',
        r'(?:https?://)?(?:www\.)?(?:m\.)?youtube\.com/watch\?.+&v=([a-zA-Z0-9_-]{11})'
    ]
    
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
            
    return None

def fetch_youtube_caption(video_id: str) -> list:
    """
    Sử dụng youtube-transcript-api để tải phụ đề tiếng Việt hoặc tiếng Anh,
    sau đó chuyển đổi sang định dạng segment chuẩn của ứng dụng.
    """
    if not video_id:
        return None
        
    try:
        logger.info(f"Checking available transcripts for YouTube video ID: {video_id}...")
        transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
        
        # Thử tìm phụ đề Tiếng Việt đầu tiên, sau đó đến Tiếng Anh
        try:
            transcript = transcript_list.find_transcript(['vi', 'en'])
        except Exception:
            # Fallback: Lấy bất kỳ phụ đề ngôn ngữ nào đầu tiên có sẵn
            logger.warning("No Vietnamese or English transcripts found. Attempting to get any available transcript...")
            available_transcripts = list(transcript_list)
            if not available_transcripts:
                raise Exception("No transcripts are available for this video.")
            transcript = available_transcripts[0]
            
        logger.info(f"Fetching transcript in language: {transcript.language} ({transcript.language_code}), generated={transcript.is_generated}")
        raw_data = transcript.fetch()
        
        # Chuyển đổi định dạng raw data [{text, start, duration}] sang segment chuẩn [{id, start, end, text}]
        segments = []
        for idx, item in enumerate(raw_data):
            start = round(item['start'], 2)
            duration = round(item['duration'], 2)
            end = round(start + duration, 2)
            
            segments.append({
                'id': idx + 1,
                'start': start,
                'end': end,
                'text': item['text'].strip()
            })
            
        return segments
        
    except Exception as e:
        logger.warning(f"Failed to fetch YouTube captions for video ID {video_id}: {e}")
        return None
