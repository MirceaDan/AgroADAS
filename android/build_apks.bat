@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

echo ==^> Running Android unit tests and building Debug and Release APKs...
call gradlew.bat testDebugUnitTest testReleaseUnitTest assembleDebug assembleRelease --no-daemon
if errorlevel 1 exit /b 1

if not exist "apk" mkdir "apk"
copy /Y "app\build\outputs\apk\debug\app-debug.apk" "apk\AgroADAS-debug.apk" >nul
copy /Y "app\build\outputs\apk\release\app-release.apk" "apk\AgroADAS-release.apk" >nul

echo ==^> Deliverables refreshed in %~dp0apk\:
dir "apk\AgroADAS-debug.apk" "apk\AgroADAS-release.apk"
endlocal
