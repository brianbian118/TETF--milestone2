@echo off
set PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\x64;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin;%PATH%
build\Release\virtual_goniometer.exe --config configs\goniometer_config.json --optix-include "C:\ProgramData\NVIDIA Corporation\OptiX SDK 9.1.0\include" --cuda-include "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\include"
echo Exit code: %ERRORLEVEL%
