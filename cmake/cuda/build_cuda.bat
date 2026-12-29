@echo off
setlocal
rem Compiles only the CUDA DLL and its import library, using NVCC + MSVC.
set "SRC=%~dp0..\..\src"
set "OUT=%~dp0bin"
if not "%~1"=="" set "OUT=%~f1"
if not defined COMPLEX_PRECISION set "COMPLEX_PRECISION=64"
if not "%COMPLEX_PRECISION%"=="32" if not "%COMPLEX_PRECISION%"=="64" (
    echo ERROR: COMPLEX_PRECISION must be 32 or 64.
    exit /b 1
)
set "DLL_NAME=cuda_kernels_fp%COMPLEX_PRECISION%"
if not exist "%OUT%" mkdir "%OUT%"
if errorlevel 1 exit /b 1

if not defined CUDA_PATH (
    echo ERROR: CUDA_PATH is not defined.
    exit /b 1
)
if not exist "%CUDA_PATH%\bin\nvcc.exe" (
    echo ERROR: nvcc.exe not found in CUDA_PATH.
    exit /b 1
)

rem An ordinary MinGW/CMake shell need not have the MSVC environment loaded.
if defined VSCMD_VER goto compile
if defined INCLUDE if defined LIB (
    where cl.exe >nul 2>nul
    if not errorlevel 1 goto compile
)
rem Prefer the MSVC installation already on PATH (e.g. VS2019 for CUDA 11.8).
for /f "delims=" %%C in ('where cl.exe 2^>nul') do if not defined VCVARS if exist "%%~dpC..\..\..\..\..\..\Auxiliary\Build\vcvars64.bat" set "VCVARS=%%~dpC..\..\..\..\..\..\Auxiliary\Build\vcvars64.bat"
if defined VCVARS goto load_msvc
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto no_msvc
for /f "usebackq delims=" %%V in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%V"
if not defined VSROOT goto no_msvc
set "VCVARS=%VSROOT%\VC\Auxiliary\Build\vcvars64.bat"

:load_msvc
call "%VCVARS%"
if errorlevel 1 exit /b 1

:compile
set "ARCH_FLAG="
if defined CUDA_ARCH set "ARCH_FLAG=-arch=%CUDA_ARCH%"
pushd "%OUT%"
	"%CUDA_PATH%\bin\nvcc.exe" --shared --cudart shared -std=c++17 -O2 %ARCH_FLAG% -I"%~dp0..\..\third_party\VkFFT" -I"%~dp0..\..\third_party\VkFFT\vkFFT" -L"%CUDA_PATH%\lib\x64" -lnvrtc -lcuda -lcublas -DCUDA_KERNELS_EXPORTS -DCOMPLEX_PRECISION=%COMPLEX_PRECISION% -DVKFFT_BACKEND=1 -x cu "%SRC%\wrapper_cuda.cu" "%SRC%\vkfft_utils.cpp" "%SRC%\Blas_utils.cpp" -o %DLL_NAME%.dll
if errorlevel 1 (
    popd
    exit /b 1
)
if not exist %DLL_NAME%.lib (
    echo ERROR: CUDA import library was not produced.
    popd
    exit /b 1
)
rem Deploy the same shared CUDA runtime used by the DLL and the executable.
copy /y "%CUDA_PATH%\bin\cudart64*.dll" "." >nul
if errorlevel 1 (
    popd
    exit /b 1
)
popd
echo CUDA DLL built in "%OUT%"
exit /b 0

:no_msvc
echo ERROR: MSVC x64 build tools not found.
exit /b 1
