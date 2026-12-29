@echo off
setlocal
cd /d "%~dp0..\.local" || exit /b 1
call "%~1\Common7\Tools\VsDevCmd.bat" -arch=amd64 -host_arch=amd64 || exit /b 1
set "CUDA_PATH=%CD%\cuda128"
set "PATH=%CUDA_PATH%\bin;%PATH%"
cmake -S rocketgpu-src -B rgbuild -G Ninja -DROCKETGPU_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=%2 -DCMAKE_BUILD_TYPE=Release || exit /b 1
cmake --build rgbuild --target rocketgpu --parallel 3 || exit /b 1
nvcc -std=c++17 -arch=sm_%2 -O2 -DNDEBUG -Xcompiler=/MD,/EHsc --fmad=false -DROCKETGPU_USE_CUDA=1 -Irocketgpu-src\include --cudart shared -shared ..\gpu_native\bridge.cu rgbuild\rocketgpu.lib -o rgbuild\norm_gpu_v3.dll
exit /b %ERRORLEVEL%
