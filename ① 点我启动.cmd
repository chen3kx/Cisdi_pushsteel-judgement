@echo off
setlocal
cd /d "%~dp0"
title 中冶赛迪 ROI 渲染台
set PORT=8765

where python >nul 2>nul
if errorlevel 1 (
  echo [错误] 没有找到 python。
  echo 请先安装 Python 3.10 或更高版本，安装时勾选 "Add Python to PATH"，然后重新双击本文件。
  pause
  exit /b 1
)

python -c "import socket,sys;s=socket.socket();s.settimeout(0.4);sys.exit(0 if s.connect_ex(('127.0.0.1',%PORT%))==0 else 1)"
if not errorlevel 1 goto running

echo 正在启动本地渲染引擎（首次约 3-10 秒，浏览器会自动打开）...
echo 本窗口不要关闭；关闭本窗口即停止服务。
echo.
python server.py --port %PORT%
echo.
echo 服务已退出。
pause
exit /b 0

:running
echo 引擎已在运行，直接打开页面...
start "" "http://127.0.0.1:%PORT%/"
ping -n 3 127.0.0.1 >nul
exit /b 0