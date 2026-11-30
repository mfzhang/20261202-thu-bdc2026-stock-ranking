@echo off
title BDC2026-FullRun
echo ========================================
echo   BDC2026 Full Run: init ^> train ^> test
echo   Start: %date% %time%
echo ========================================
echo.
docker rm -f bdc2026-cmd-run 2>nul
docker run --name bdc2026-cmd-run -v "d:\竞赛资料\大数据\提交内容\data:/app/data" -v "d:\竞赛资料\大数据\提交内容\test\output:/app/output" -v "d:\竞赛资料\大数据\提交内容\temp:/app/temp" bdc2026:latest /bin/bash -c "/app/init.sh && echo === TRAIN START === && /app/train.sh && echo === TEST START === && /app/test.sh && echo === ALL DONE ==="
echo.
echo ========================================
echo   End: %date% %time%
echo ========================================
pause
