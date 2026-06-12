import os
import urllib.request
import zipfile
import shutil

FFMPEG_URL = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
ZIP_PATH = "ffmpeg.zip"
EXTRACT_DIR = "temp_ffmpeg"
TARGET_DIR = "ffmpeg"

def download_ffmpeg():
    print(f"Downloading FFmpeg from {FFMPEG_URL}...")
    try:
        # Download file with progress report
        def report(block_num, block_size, total_size):
            read_so_far = block_num * block_size
            if total_size > 0:
                percent = read_so_far * 100 / total_size
                print(f"Progress: {percent:.2f}% ({read_so_far/(1024*1024):.2f} MB / {total_size/(1024*1024):.2f} MB)", end="\r")
            else:
                print(f"Read: {read_so_far/(1024*1024):.2f} MB", end="\r")
        
        urllib.request.urlretrieve(FFMPEG_URL, ZIP_PATH, reporthook=report)
        print("\nDownload complete!")
    except Exception as e:
        print(f"\nError downloading FFmpeg: {e}")
        return False
    return True

def extract_ffmpeg():
    print("Extracting FFmpeg zip...")
    if not os.path.exists(ZIP_PATH):
        print("Zip file not found!")
        return False
        
    try:
        if os.path.exists(EXTRACT_DIR):
            shutil.rmtree(EXTRACT_DIR)
        os.makedirs(EXTRACT_DIR)
        
        with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
            zip_ref.extractall(EXTRACT_DIR)
        print("Extraction complete!")
    except Exception as e:
        print(f"Error extracting zip: {e}")
        return False
    return True

def setup_directory():
    print("Setting up ffmpeg folder structure...")
    try:
        if os.path.exists(TARGET_DIR):
            shutil.rmtree(TARGET_DIR)
            
        # Find the subfolder inside temp_ffmpeg (usually named ffmpeg-7.x-essentials_build)
        subdirs = [os.path.join(EXTRACT_DIR, d) for d in os.listdir(EXTRACT_DIR) if os.path.isdir(os.path.join(EXTRACT_DIR, d))]
        if not subdirs:
            print("Could not find extracted folder inside temp directory!")
            return False
            
        source_dir = subdirs[0]
        shutil.move(source_dir, TARGET_DIR)
        print(f"Successfully moved FFmpeg to {os.path.abspath(TARGET_DIR)}")
        
        # Clean up temp
        shutil.rmtree(EXTRACT_DIR)
        if os.path.exists(ZIP_PATH):
            os.remove(ZIP_PATH)
        print("Cleanup temporary files complete!")
    except Exception as e:
        print(f"Error during directory setup: {e}")
        return False
    return True

if __name__ == "__main__":
    if download_ffmpeg():
        if extract_ffmpeg():
            setup_directory()
            print("FFmpeg setup finished successfully!")
        else:
            print("FFmpeg extraction failed.")
    else:
        print("FFmpeg download failed.")
