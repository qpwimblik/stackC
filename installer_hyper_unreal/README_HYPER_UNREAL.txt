HyperUnreal v3.1.0 — UE5 Compatibility Edition (AMD & NVIDIA, x64)
===================================================================

New in v3.1.0
-------------
- Discrete/hybrid GPU auto-selection via DXGI EnumAdapters1 (VRAM-ranked)
- Accurate VS 2022 MSVC cl.exe, lld-link.exe & clang-cl.exe detection
- Full C:\..Z:\ + %LOCALAPPDATA%\Programs\Epic Games UE5 discovery & key-order-safe
  LauncherInstalled.dat parser
- Dynamic BuildConfiguration.xml sibling preservation (ALL custom studio/platform blocks)
- UTF-8 BOM + case-insensitive section-aware INI merging (zero duplicate [Section] headers)
- UE5-safe HyperUnrealBoost v3.1 Plugin (13 files):
  * ARM64-safe <immintrin.h> guard, <=0/NaN-safe FastRsqrt8x, MSVC AVX2 BMI2 Morton
  * UE5 AllowWindowsPlatformTypes.h/WindowsHWrapper.h guard (no windows.h macro collision)
  * Hot-reload-safe AddShaderSourceDirectoryMapping guard
- Synchronous installer CustomAction, resizable COM-initialized GUI, --pause shortcuts

Install Modes
-------------
  Per-machine (default, Admin): msiexec /i hyper_unreal.msi
  Per-user (no Admin required): msiexec /i hyper_unreal.msi ALLUSERS=2 MSIINSTALLPERUSER=1

License: MIT (part of the stackC project)
