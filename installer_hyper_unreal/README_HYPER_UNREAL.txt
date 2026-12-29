HyperUnreal v3.2.0 — UE 5.0-5.7+ Compatibility Edition (AMD & NVIDIA, x64)
===========================================================================

New in v3.2.0
-------------
- Schema-valid UE 5.0-5.7+ BuildConfiguration.xml merger:
  * Preserves user <WindowsPlatform> (Compiler/CompilerVersion/WindowsSdkVersion) & unmanaged <BuildConfiguration> children
  * Fixes <bUseAdaptiveUnityBuild>, removes invalid <bUseLLD> & global <bAllowLTCG>
  * Optional UnrealBuildAccelerator (--uba) support for UE 5.5+
  * RAM-adaptive MemoryPerActionBytes (1.0/1.25/1.5 GiB)
- Modern UE 5.4-5.7+ ZenLocal + FileSystem DDC relocation ([Zen.AutoLaunch] + [DerivedDataBackendGraph])
- Accurate Oodle IoStore packaging INI keys (PackageCompressionFormat, PackageAdditionalCompressionOptions, PackageCompressionLevel_Distribution)
- UE 5.3-5.7+ TSR CVars (r.ViewTextureMipBias.Offset, r.TSR.History.UpdateQuality, r.ViewTextureMipBias.Quantization)
- UE 5.3-5.7+ PSO Precaching CVars (Components, ProxyCreationWhenPSOReady, GlobalShaders, SkipDrawOnPSOPrecaching=0)
- HyperUnrealBoost v3.2 Plugin (13 files, C++17 & C++20/AVX2+FMA MSVC /W4 /WX + live HLSL verified):
  * Inherits project C++ standard, fixes FastModU32(d<=1) wraparound & MSVC FastRsqrt8x AVX2+FMA macro
  * Updated Shipping Target.cs snippet (BuildSettingsVersion.V5)
- Read-only/Perforce-checked writes, vswhere -prerelease & MSVC toolset detection, UE_ROOT/UE_6. discovery
- Live Governor keeps zenserver.exe responsive & handles UBA workers; block-comment-safe C++ & Target.cs audit
- Priority-ordered CsvProfiler column matching + RHIThread classification; Per-Monitor DPI v2 GUI

Install Modes
-------------
  Per-machine (default, Admin): msiexec /i hyper_unreal.msi
  Per-user (no Admin required): msiexec /i hyper_unreal.msi ALLUSERS=2 MSIINSTALLPERUSER=1

License: MIT (part of the stackC project)
