@echo off
setlocal

set "ROOT=%~dp0"
set "APPDIR=%ROOT%evolutionary-locomotion-lab"
set "EXE=%APPDIR%\build-win\Release\ellab_race.exe"

if exist "%EXE%" goto run

echo Building NEAT Cat 100m track Simulation...
cmake -S "%APPDIR%" -B "%APPDIR%\build-win" -DCMAKE_BUILD_TYPE=Release -DELLAB_FETCH_GLFW=ON
if errorlevel 1 goto fail

cmake --build "%APPDIR%\build-win" --config Release -j
if errorlevel 1 goto fail

:run
cd /d "%APPDIR%"
start "" "%EXE%" --population 1000
exit /b 0

:fail
echo.
echo Build failed. Install Visual Studio C++ build tools and CMake, then try again.
pause
exit /b 1
