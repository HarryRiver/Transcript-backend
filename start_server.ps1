# Kích hoạt môi trường ảo và khởi chạy FastAPI server
$currentDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $currentDir

Write-Host "==========================================================" -ForegroundColor Green
Write-Host "   Kích Hoạt Server Transcribe (FastAPI + Faster-Whisper)  " -ForegroundColor Green
Write-Host "==========================================================" -ForegroundColor Green

if (Test-Path ".\venv\Scripts\Activate.ps1") {
    # Kích hoạt venv
    . .\venv\Scripts\Activate.ps1
    Write-Host "Môi trường ảo (venv) đã được kích hoạt!" -ForegroundColor Cyan
    
    Write-Host "Đang khởi động Uvicorn server trên http://127.0.0.1:8000..." -ForegroundColor Yellow
    .\venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
} else {
    Write-Host "Lỗi: Không tìm thấy thư mục venv. Vui lòng kiểm tra lại hướng dẫn cài đặt." -ForegroundColor Red
}
