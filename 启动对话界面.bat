@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] 找不到 .venv，请先创建虚拟环境并安装依赖：
    echo   python -m venv .venv
    echo   .venv\Scripts\python -m pip install -r requirements.txt
    pause
    exit /b 1
)

echo 正在启动对话界面……
echo 打开浏览器访问： http://127.0.0.1:8010
echo 关闭本窗口即可停止服务。
echo.
.venv\Scripts\python.exe main.py web --port 8010
pause
